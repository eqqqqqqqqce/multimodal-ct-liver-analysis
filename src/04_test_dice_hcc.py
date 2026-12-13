import os
import cv2
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import load_model

IMG_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset\liver_with_tumor"
L_MASK_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset\masks_of_liver_with_tumor"
T_MASK_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset\masks_of_tumor"
MODEL_PATH = 'hcc_unet_model.h5'
IMG_SIZE = 256

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(K.cast(y_pred, 'float32'))
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def bce_dice_loss(y_true, y_pred):
    return K.binary_crossentropy(y_true, y_pred) + (1 - dice_coef(y_true, y_pred))

def calculate_dice_numpy(y_true, y_pred, smooth=1e-6):
    y_true_f = y_true.flatten()
    y_pred_f = y_pred.flatten()
    intersection = np.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (np.sum(y_true_f) + np.sum(y_pred_f) + smooth)

print("Загрузка модели")
model = load_model(MODEL_PATH, custom_objects={'bce_dice_loss': bce_dice_loss, 'dice_coef': dice_coef})

import json
import random

BASE_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset"
EXCLUDE_PATIENTS = {'HCC_003'}

all_files = sorted([
    f for f in os.listdir(IMG_DIR)
    if f.endswith(('.png', '.jpg')) and f.split('_z')[0] not in EXCLUDE_PATIENTS
])

split_path = os.path.join(BASE_DIR, "patient_split.json")
if os.path.exists(split_path):
    with open(split_path, "r", encoding="utf-8") as f:
        test_ids = set(json.load(f)["test"])
else:
    patient_ids = sorted(list(set(f.split('_z')[0] for f in all_files)))
    rng = random.Random(42)
    rng.shuffle(patient_ids)
    test_ids = set(patient_ids[int(len(patient_ids) * 0.85):])

test_files = [f for f in all_files if f.split('_z')[0] in test_ids]
print(f"Пациентов в тесте: {len(test_ids)}, файлов: {len(test_files)}")

liver_scores = []
tumor_scores = []

for f in test_files:
    img = cv2.imread(os.path.join(IMG_DIR, f), cv2.IMREAD_GRAYSCALE)
    img_res = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_input = img_res[np.newaxis, ..., np.newaxis] / 255.0
    
    preds = model.predict(img_input, verbose=0)[0]
    l_pred = (preds[..., 0] > 0.5).astype(np.float32)
    t_pred = (preds[..., 1] > 0.5).astype(np.float32) 
    
    l_path = os.path.join(L_MASK_DIR, f)
    if os.path.exists(l_path):
        l_mask_real = cv2.imread(l_path, cv2.IMREAD_GRAYSCALE)
        l_mask_real = (cv2.resize(l_mask_real, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    else:
        l_mask_real = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    
    t_path = os.path.join(T_MASK_DIR, f)
    if os.path.exists(t_path):
        t_mask_real = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE)
        t_mask_real = (cv2.resize(t_mask_real, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
    else:
        t_mask_real = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

    liver_scores.append(calculate_dice_numpy(l_mask_real, l_pred))
    tumor_scores.append(calculate_dice_numpy(t_mask_real, t_pred))

print(f"\nИТОГОВЫЙ СРЕДНИЙ ДАЙС НА ТЕСТЕ:")
print(f"Средний Dice ПЕЧЕНИ: {np.mean(liver_scores):.4f}")
print(f"Средний Dice ОПУХОЛИ: {np.mean(tumor_scores):.4f}")
