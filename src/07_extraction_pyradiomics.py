import os
import logging
import cv2
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from radiomics import featureextractor, logger as radiomics_logger
from tqdm import tqdm

BASE_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset"
INDEX_CSV = os.path.join(BASE_DIR, "dataset_index.csv")
OUT_CSV = os.path.join(BASE_DIR, "radiomics_features.csv")

EXCLUDE_PATIENTS = {"HCC_003"}
MIN_MASK_PIXELS = 25  

radiomics_logger.setLevel(logging.ERROR)

settings = {
    "binWidth": 10,                   
    "resegmentRange": [-100, 300],    
    "resegmentMode": "absolute",
    "resampledPixelSpacing": [1.0, 1.0, 0],  
    "interpolator": "sitkLinear",
    "force2D": True,
    "force2Ddimension": 0,      
    "label": 1,
}

extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
extractor.disableAllImageTypes()
extractor.enableImageTypeByName("Original")

extractor.disableAllFeatures()
for feature_class in ["firstorder", "shape2D", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]:
    extractor.enableFeatureClassByName(feature_class)


def safe_positive_float(val, default=1.0):
    try:
        v = float(val)
        return v if v > 0 else default
    except (TypeError, ValueError):
        return default


def load_ct_as_sitk(dcm_path):
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = arr * slope + intercept

    sitk_img = sitk.GetImageFromArray(hu[np.newaxis, :, :])

    row_sp, col_sp = 1.0, 1.0
    if hasattr(ds, "PixelSpacing") and len(ds.PixelSpacing) >= 2:
        row_sp = safe_positive_float(ds.PixelSpacing[0], 1.0)
        col_sp = safe_positive_float(ds.PixelSpacing[1], 1.0)
    slice_th = safe_positive_float(getattr(ds, "SliceThickness", None), 1.0)

    sitk_img.SetSpacing((col_sp, row_sp, slice_th))
    return sitk_img, hu.shape


def main():
    df = pd.read_csv(INDEX_CSV)
    df = df[~df["patient_id"].isin(EXCLUDE_PATIENTS)]
    df = df.drop_duplicates(subset=["patient_id", "filename"]).reset_index(drop=True)
    print(f"Всего срезов для обработки: {len(df)}")

    results = []
    skipped_small_or_missing = 0
    exec_errors = 0
    printed_errors = 0

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="PyRadiomics"):
        mask_folder = "masks_of_liver_with_tumor" if int(row.has_tumor) == 1 else "masks_of_liver_without_tumor"
        mask_path = os.path.join(BASE_DIR, mask_folder, row.filename)

        if not os.path.exists(mask_path) or not os.path.exists(row.ct_dcm_path):
            skipped_small_or_missing += 1
            continue

        mask_arr = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_arr is None:
            skipped_small_or_missing += 1
            continue

        mask_bin = (mask_arr > 0).astype(np.uint8)
        mask_pixels = int(mask_bin.sum())
        if mask_pixels < MIN_MASK_PIXELS:
            skipped_small_or_missing += 1
            continue

        try:
            sitk_img, ct_shape = load_ct_as_sitk(row.ct_dcm_path)
            if mask_bin.shape != ct_shape:
                raise ValueError(f"Несовпадение размеров: КТ {ct_shape} vs маска {mask_bin.shape}")

            sitk_mask = sitk.GetImageFromArray(mask_bin[np.newaxis, :, :])
            sitk_mask.CopyInformation(sitk_img)

            feats = extractor.execute(sitk_img, sitk_mask)

            record = {
                "patient_id": row.patient_id,
                "filename": row.filename,
                "sop_uid": row.sop_uid,
                "z_pos": row.z_pos,
                "has_tumor": int(row.has_tumor),
                "mask_pixels": mask_pixels,
            }
            for k, v in feats.items():
                if not k.startswith("diagnostics_"):
                    record[k] = float(np.asarray(v).item())

            results.append(record)
        except Exception as e:
            exec_errors += 1
            if printed_errors < 5:
                print(f"\n[Ошибка PyRadiomics] {row.filename}: {type(e).__name__}: {e}")
                printed_errors += 1
            if len(results) == 0 and exec_errors >= 5:
                print("\nОстановка: первые 5 срезов завершились с ошибкой")
                return

    if not results:
        print("\nНе удалось извлечь признаки ни для одного среза.")
        return

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_CSV, index=False)

    meta_cols = {"patient_id", "filename", "sop_uid", "z_pos", "has_tumor", "mask_pixels"}
    n_features = len([c for c in out_df.columns if c not in meta_cols])
    print(f"\n Обработано срезов: {len(out_df)}")
    print(f"Пропущено (мелкая маска / нет файла): {skipped_small_or_missing} | Ошибок расчёта: {exec_errors}")
    print(f"Извлечено радиомических признаков: {n_features}")
    print(f"Таблица сохранена: {OUT_CSV}")


if __name__ == "__main__":
    main()
