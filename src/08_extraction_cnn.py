import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import GlobalAveragePooling2D, GlobalMaxPooling2D, Concatenate
from tqdm import tqdm


BASE_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset"
OUT_CSV = os.path.join(BASE_DIR, "cnn_features.csv")

IMG_SIZE = 256
BATCH_SIZE = 32  


def find_radiomics_file(base_dir):
    candidates = [
        os.path.join(base_dir, "radiomics_features.xlsx"),
        os.path.join(base_dir, "radiomics_features.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path

    )


def load_radiomics_meta(path):
    cols = ["patient_id", "filename", "sop_uid", "z_pos", "has_tumor"]
    if path.lower().endswith((".xlsx")):
        try:
            df = pd.read_excel(path, usecols=cols, dtype={"patient_id": str, "filename": str, "sop_uid": str})
    else:
        df = pd.read_csv(path, usecols=cols, dtype={"patient_id": str, "filename": str, "sop_uid": str})

    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["filename"] = df["filename"].astype(str).str.strip()
    df["sop_uid"] = df["sop_uid"].astype(str).str.strip()
    df["has_tumor"] = pd.to_numeric(df["has_tumor"], errors="raise").astype(int)
    return df


def find_model_file(base_dir):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    candidates = [
        "hcc_unet_model.h5",
        os.path.join(script_dir, "hcc_unet_model.h5"),
        os.path.join(parent_dir, "hcc_unet_model.h5"),
        os.path.join(base_dir, "hcc_unet_model.h5"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    )


def imread_gray_unicode(path):
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def build_encoder_extractor(unet_model):
    bottleneck_layer = None
    for idx, layer in enumerate(unet_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2DTranspose):
            bottleneck_layer = unet_model.layers[idx - 1]
            break

    gap_out = GlobalAveragePooling2D(name="cnn_gap")(bottleneck_layer.output)
    gmp_out = GlobalMaxPooling2D(name="cnn_gmp")(bottleneck_layer.output)
    concat_out = Concatenate(name="cnn_gap_gmp")([gap_out, gmp_out])

    extractor = Model(inputs=unet_model.input, outputs=concat_out)
    n_ch = int(bottleneck_layer.output.shape[-1])
    print(
        f"Энкодер готов: слой '{bottleneck_layer.name}' ({bottleneck_layer.output.shape}) "
        f"-> GAP({n_ch}) + GMP({n_ch}) = {n_ch * 2} признаков"
    )
    return extractor, n_ch


def main():
    rad_path = find_radiomics_file(BASE_DIR)
    model_path = find_model_file(BASE_DIR)
    print(f"Таблица радиомики: {rad_path}")
    print(f"Модель U-Net:      {model_path}")

    unet = load_model(model_path, compile=False)
    encoder, n_ch = build_encoder_extractor(unet)

    df = load_radiomics_meta(rad_path)
    print(f"Срезов для извлечения признаков СНС: {len(df)}")

    all_features = []
    valid_meta = []
    missing_imgs = 0

    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="CNN Encoder"):
        batch_df = df.iloc[start:start + BATCH_SIZE]
        imgs = []
        batch_meta = []

        for row in batch_df.itertuples(index=False):
            folder = "liver_with_tumor" if row.has_tumor == 1 else "liver_without_tumor"
            img_path = os.path.join(BASE_DIR, folder, row.filename)
            img = imread_gray_unicode(img_path)
            if img is None:
                missing_imgs += 1
                continue

            img_res = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            imgs.append((img_res.astype(np.float32) / 255.0)[..., np.newaxis])
            batch_meta.append({
                "patient_id": row.patient_id,
                "filename": row.filename,
                "sop_uid": row.sop_uid,
                "z_pos": row.z_pos,
                "has_tumor": row.has_tumor,
            })

        if not imgs:
            continue

        X_batch = np.stack(imgs, axis=0)
        feats = encoder(X_batch, training=False).numpy()
        all_features.append(feats)
        valid_meta.extend(batch_meta)


    feat_matrix = np.vstack(all_features)
    cnn_cols = (
        [f"cnn_gap_{i:03d}" for i in range(n_ch)]
        + [f"cnn_gmp_{i:03d}" for i in range(n_ch)]
    )

    out_df = pd.concat(
        [pd.DataFrame(valid_meta), pd.DataFrame(feat_matrix, columns=cnn_cols)],
        axis=1,
    )
    out_df.to_csv(OUT_CSV, index=False)

    print(f"\nОбработано срезов: {len(out_df)} (не найдено картинок: {missing_imgs})")
    print(f"Извлечено признаков СНС: {feat_matrix.shape[1]}")
    print(f"Файл сохранён: {OUT_CSV}")


if __name__ == "__main__":
    main()
