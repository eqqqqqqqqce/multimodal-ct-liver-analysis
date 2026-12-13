import os
import csv
import pydicom
import numpy as np
import cv2

source_dir = r'C:\Users\eqqce\Desktop\NIR\HCC\hcc_tace_seg'
output_dir = r'C:\Users\eqqce\Desktop\NIR_2\HCC_dataset'

folders = [
    'liver_with_tumor',
    'liver_without_tumor',
    'masks_of_liver_with_tumor',
    'masks_of_liver_without_tumor',
    'masks_of_tumor'
]

for folder in folders:
    os.makedirs(os.path.join(output_dir, folder), exist_ok=True)


def get_segment_ids(ds_mask):
    liver_ids = set()
    tumor_ids = set()
    if hasattr(ds_mask, 'SegmentSequence'):
        for seg in ds_mask.SegmentSequence:
            label = str(getattr(seg, 'SegmentLabel', '')).lower()
            desc = str(getattr(seg, 'SegmentDescription', '')).lower()
            text = f"{label} {desc}"
            seg_num = int(seg.SegmentNumber)
            if 'liver' in text:
                liver_ids.add(seg_num)
            elif any(k in text for k in ('mass', 'tumor', 'lesion', 'hcc')):
                tumor_ids.add(seg_num)

    if not liver_ids and not tumor_ids:
        liver_ids.add(1)
        tumor_ids.add(2)
    return liver_ids, tumor_ids


def get_referenced_sop_uid(frame_meta):
    try:
        return str(frame_meta.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID)
    except (AttributeError, IndexError):
        return None


def dicom_to_hu(ds):
    img = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, 'RescaleSlope', 1.0))
    intercept = float(getattr(ds, 'RescaleIntercept', 0.0))
    return img * slope + intercept


def process_dataset():
    patients = sorted([d for d in os.listdir(source_dir) if d.startswith('HCC_')])
    index_rows = []

    for patient in patients:
        patient_path = os.path.join(source_dir, patient)
        if not os.path.isdir(patient_path):
            continue

         ct_paths_by_uid = {}
        mask_files = []

        for root, _, files in os.walk(patient_path):
            for f in files:
                if not f.endswith('.dcm'):
                    continue
                full_path = os.path.join(root, f)
                try:
                    ds_hdr = pydicom.dcmread(full_path, stop_before_pixels=True)
                    sop_class = str(getattr(ds_hdr, 'SOPClassUID', ''))
                    if sop_class == '1.2.840.10008.5.1.4.1.1.66.4':
                        mask_files.append(full_path)
                    elif sop_class == '1.2.840.10008.5.1.4.1.1.2':
                        ct_paths_by_uid[str(ds_hdr.SOPInstanceUID)] = full_path
                except Exception:
                    continue

        if not mask_files or not ct_paths_by_uid:
            print(f"[Пропуск] {patient}: не найдены маска или КТ.")
            continue

        mask_file = mask_files[0]
        ds_mask = pydicom.dcmread(mask_file)
        liver_ids, tumor_ids = get_segment_ids(ds_mask)

        mask_frames = ds_mask.pixel_array
        if mask_frames.ndim == 2:
            mask_frames = mask_frames[np.newaxis, ...]

        liver_masks = {}  
        tumor_masks = {}  
        missing_refs = 0

        for i, frame_meta in enumerate(ds_mask.PerFrameFunctionalGroupsSequence):
            frame_data = mask_frames[i] > 0
            if not np.any(frame_data):
                continue

            seg_id = int(frame_meta.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
            if seg_id not in liver_ids and seg_id not in tumor_ids:
                continue

            ref_uid = get_referenced_sop_uid(frame_meta)
            if not ref_uid or ref_uid not in ct_paths_by_uid:
                missing_refs += 1
                continue

            if seg_id in liver_ids:
                if ref_uid in liver_masks:
                    liver_masks[ref_uid] |= frame_data
                else:
                    liver_masks[ref_uid] = frame_data.copy()
            elif seg_id in tumor_ids:
                if ref_uid in tumor_masks:
                    tumor_masks[ref_uid] |= frame_data
                else:
                    tumor_masks[ref_uid] = frame_data.copy()

        target_uids = set(liver_masks.keys()) | set(tumor_masks.keys())
        saved_with = 0
        saved_without = 0

        for uid in target_uids:
            ct_path = ct_paths_by_uid[uid]
            ds_ct = pydicom.dcmread(ct_path)
            z_pos = round(float(ds_ct.ImagePositionPatient[2]), 2)

            ct_hu = dicom_to_hu(ds_ct)
            ct_norm = np.clip(ct_hu, -100, 300)
            ct_norm = ((ct_norm + 100.0) / 400.0 * 255.0).astype(np.uint8)

            has_tumor = uid in tumor_masks
            has_liver = uid in liver_masks

            sample_mask = tumor_masks[uid] if has_tumor else liver_masks[uid]
            if ct_norm.shape != sample_mask.shape:
                print(f"[Предупреждение] {patient} z={z_pos}: разные размеры {ct_norm.shape} vs {sample_mask.shape}")
                continue

            fname = f"{patient}_z{z_pos}.png"

            if has_tumor:
                t_mask = tumor_masks[uid]
                l_mask = (liver_masks[uid] | t_mask) if has_liver else t_mask

                cv2.imwrite(os.path.join(output_dir, 'liver_with_tumor', fname), ct_norm)
                cv2.imwrite(os.path.join(output_dir, 'masks_of_tumor', fname), (t_mask.astype(np.uint8) * 255))
                cv2.imwrite(os.path.join(output_dir, 'masks_of_liver_with_tumor', fname), (l_mask.astype(np.uint8) * 255))
                saved_with += 1
            else:
                l_mask = liver_masks[uid]
                cv2.imwrite(os.path.join(output_dir, 'liver_without_tumor', fname), ct_norm)
                cv2.imwrite(os.path.join(output_dir, 'masks_of_liver_without_tumor', fname), (l_mask.astype(np.uint8) * 255))
                saved_without += 1

            index_rows.append({
                'patient_id': patient,
                'filename': fname,
                'z_pos': z_pos,
                'has_tumor': int(has_tumor),
                'sop_uid': uid,
                'ct_dcm_path': ct_path,
                'seg_dcm_path': mask_file
            })

        warn = f" | не найдено ссылок: {missing_refs}" if missing_refs else ""
        print(f"{patient}: с опухолью={saved_with}, без опухоли={saved_without}{warn}")

    csv_path = os.path.join(output_dir, 'dataset_index.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['patient_id', 'filename', 'z_pos', 'has_tumor', 'sop_uid', 'ct_dcm_path', 'seg_dcm_path']
        )
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"\n Всего срезов: {len(index_rows)}. Индекс сохранён в {csv_path}")


if __name__ == "__main__":
    process_dataset()
