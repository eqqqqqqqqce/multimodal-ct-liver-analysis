import os
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import tensorflow.keras.backend as K

IMG_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset\liver_with_tumor"
L_MASK_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset\masks_of_liver_with_tumor"
T_MASK_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset\masks_of_tumor"
MODEL_PATH = 'hcc_unet_model.h5'
IMG_SIZE = 256
NUM_SAMPLES = 4

def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(K.cast(y_pred, 'float32'))
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def bce_dice_loss(y_true, y_pred):
    return K.binary_crossentropy(y_true, y_pred) + (1 - dice_coef(y_true, y_pred))

def apply_mask_overlay(image, mask, color, alpha=0.5):
    colored_mask = np.zeros_like(image)
    if color == 'liver':
        colored_mask[mask > 0] = [255, 0, 0] # кр
    elif color == 'tumor':
        colored_mask[mask > 0] = [0, 255, 0] # зел
    
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    return overlay

print("Загрузка модели для визуализации")
model = load_model(MODEL_PATH, custom_objects={'bce_dice_loss': bce_dice_loss, 'dice_coef': dice_coef})

all_files = [f for f in os.listdir(IMG_DIR) if f.endswith(('.png', '.jpg'))]
patient_ids = sorted(list(set([f.split('_z')[0] for f in all_files])))

random.seed(42) 
random.shuffle(patient_ids)

n = len(patient_ids)
test_ids = patient_ids[int(n * 0.85):] 
test_files = [f for f in all_files if any(pid in f for pid in test_ids)]

random.seed() 
test_samples = random.sample(test_files, NUM_SAMPLES)

fig, axes = plt.subplots(NUM_SAMPLES, 4, figsize=(20, 5 * NUM_SAMPLES))
plt.subplots_adjust(wspace=0.1, hspace=0.3)

cols = ['Оригинал КТ', 'Маски врача (Эталон)', 'Предсказание (Печень)', 'Предсказание (Опухоль)']
for ax, col in zip(axes[0], cols):
    ax.set_title(col, fontsize=16, fontweight='bold')

for i, filename in enumerate(test_samples):
    img_gray = cv2.imread(os.path.join(IMG_DIR, filename), cv2.IMREAD_GRAYSCALE)
    img_gray = cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    img_input = img_gray[np.newaxis, ..., np.newaxis] / 255.0
    
    l_path = os.path.join(L_MASK_DIR, filename)
    l_mask_real = cv2.imread(l_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(l_path) else np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    l_mask_real = (cv2.resize(l_mask_real, (IMG_SIZE, IMG_SIZE)) > 0).astype(np.uint8)
    
    t_path = os.path.join(T_MASK_DIR, filename)
    t_mask_real = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(t_path) else np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    t_mask_real = (cv2.resize(t_mask_real, (IMG_SIZE, IMG_SIZE)) > 0).astype(np.uint8)

    preds = model.predict(img_input, verbose=0)[0]
    l_pred = (preds[..., 0] > 0.5).astype(np.uint8)
    t_pred = (preds[..., 1] > 0.5).astype(np.uint8) 

    axes[i, 0].imshow(img_rgb)
    axes[i, 0].axis('off')
    axes[i, 0].text(5, 15, filename, color='white', backgroundcolor='black', fontsize=10)

    gt_overlay = apply_mask_overlay(img_rgb.copy(), l_mask_real, 'liver', alpha=0.4)
    gt_overlay = apply_mask_overlay(gt_overlay, t_mask_real, 'tumor', alpha=0.6)
    axes[i, 1].imshow(gt_overlay)
    axes[i, 1].axis('off')

    liver_pred_overlay = apply_mask_overlay(img_rgb.copy(), l_pred, 'liver', alpha=0.4)
    axes[i, 2].imshow(liver_pred_overlay)
    axes[i, 2].axis('off')

    tumor_pred_overlay = apply_mask_overlay(img_rgb.copy(), t_pred, 'tumor', alpha=0.6)
    axes[i, 3].imshow(tumor_pred_overlay)
    axes[i, 3].axis('off')

plt.tight_layout()
plt.show()
