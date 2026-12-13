import os
import cv2
import numpy as np
import random
import tensorflow as tf
import albumentations as A
import json
from tensorflow.keras.utils import Sequence
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
import tensorflow.keras.backend as K
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Dropout, Conv2DTranspose, concatenate
from tensorflow.keras.models import Model

BASE_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset"
IMG_DIR = os.path.join(BASE_DIR, "liver_with_tumor")
L_MASK_DIR = os.path.join(BASE_DIR, "masks_of_liver_with_tumor")
T_MASK_DIR = os.path.join(BASE_DIR, "masks_of_tumor")

MODEL_SAVE_NAME = 'hcc_unet_model.h5'
LOG_FILE_NAME = 'training_log.csv'

# пациент с перевёрнутой ориентацией маски
EXCLUDE_PATIENTS = {'HCC_003'}

IMG_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 80

# метрики и функции потерь
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(K.cast(y_pred, 'float32'))
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def bce_dice_loss(y_true, y_pred):
    return K.binary_crossentropy(y_true, y_pred) + (1 - dice_coef(y_true, y_pred))

# архитектура
def build_unet():
    inputs = Input((IMG_SIZE, IMG_SIZE, 1))

    c1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = Conv2D(32, (3, 3), activation='relu', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = Conv2D(64, (3, 3), activation='relu', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    c3 = Conv2D(128, (3, 3), activation='relu', padding='same')(c3)
    p3 = MaxPooling2D((2, 2))(c3)

    c4 = Conv2D(256, (3, 3), activation='relu', padding='same')(p3)
    c4 = Dropout(0.3)(c4)
    c4 = Conv2D(256, (3, 3), activation='relu', padding='same')(c4)

    u5 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(c4)
    u5 = concatenate([u5, c3])
    c5 = Conv2D(128, (3, 3), activation='relu', padding='same')(u5)

    u6 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = concatenate([u6, c2])
    c6 = Conv2D(64, (3, 3), activation='relu', padding='same')(u6)

    u7 = Conv2DTranspose(32, (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c1])
    c7 = Conv2D(32, (3, 3), activation='relu', padding='same')(u7)

    outputs = Conv2D(2, (1, 1), activation='sigmoid')(c7)

    model = Model(inputs=[inputs], outputs=[outputs])
    model.compile(optimizer='adam', loss=bce_dice_loss, metrics=[dice_coef, 'accuracy'])
    return model

# cutmix
def apply_cutmix_roi(img1, mask1, img2, mask2, alpha=1.0):
    lam = np.random.beta(alpha, alpha)

    liver_mask = mask2[..., 0]
    y_indices, x_indices = np.where(liver_mask > 0)

    if len(y_indices) > 0:
        idx = np.random.randint(0, len(y_indices))
        cx = x_indices[idx]
        cy = y_indices[idx]
    else:
        cx = np.random.uniform(0, IMG_SIZE)
        cy = np.random.uniform(0, IMG_SIZE)

    w_cut = IMG_SIZE * np.sqrt(1 - lam)
    h_cut = IMG_SIZE * np.sqrt(1 - lam)

    x0 = int(np.clip(cx - w_cut / 2, 0, IMG_SIZE))
    y0 = int(np.clip(cy - h_cut / 2, 0, IMG_SIZE))
    x1 = int(np.clip(cx + w_cut / 2, 0, IMG_SIZE))
    y1 = int(np.clip(cy + h_cut / 2, 0, IMG_SIZE))

    img_cutmix = img1.copy()
    mask_cutmix = mask1.copy()

    img_cutmix[y0:y1, x0:x1] = img2[y0:y1, x0:x1]
    mask_cutmix[y0:y1, x0:x1] = mask2[y0:y1, x0:x1]

    return img_cutmix, mask_cutmix

# аугментации
transform = A.Compose([
    A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.8, 1.0), p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=180, p=0.5),
    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.5),
    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0, p=0.5)
])

# генератор данных
class MedicalDataGenerator(Sequence):
    def __init__(self, filenames, batch_size=16, augment=False, shuffle=False, **kwargs):
        super().__init__(**kwargs)
        self.filenames = list(filenames)
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.filenames) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            random.shuffle(self.filenames)

    def __getitem__(self, index):
        batch_files = self.filenames[index * self.batch_size:(index + 1) * self.batch_size]
        X, y = self.__data_generation(batch_files)

        if self.augment:
            for i in range(self.batch_size):
                augmented = transform(image=X[i], mask=y[i])
                X[i], y[i] = augmented['image'], augmented['mask']

            if random.random() > 0.5:
                mix_idx = random.sample(range(self.batch_size), self.batch_size)
                X_orig, y_orig = X.copy(), y.copy()
                for i in range(self.batch_size):
                    X[i], y[i] = apply_cutmix_roi(X_orig[i], y_orig[i], X_orig[mix_idx[i]], y_orig[mix_idx[i]])

        return X, y

    def __data_generation(self, batch_files):
        X = np.empty((self.batch_size, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
        y = np.empty((self.batch_size, IMG_SIZE, IMG_SIZE, 2), dtype=np.float32)

        for i, f in enumerate(batch_files):
            img = cv2.imread(os.path.join(IMG_DIR, f), cv2.IMREAD_GRAYSCALE)
            X[i] = (cv2.resize(img, (IMG_SIZE, IMG_SIZE))[..., np.newaxis]) / 255.0

            l_path = os.path.join(L_MASK_DIR, f)
            l_mask = cv2.imread(l_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(l_path) else np.zeros((IMG_SIZE, IMG_SIZE))
            y[i, ..., 0] = (cv2.resize(l_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

            t_path = os.path.join(T_MASK_DIR, f)
            t_mask = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(t_path) else np.zeros((IMG_SIZE, IMG_SIZE))
            y[i, ..., 1] = (cv2.resize(t_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)

        return X, y

# разделение пациентов
all_files = sorted([
    f for f in os.listdir(IMG_DIR)
    if f.endswith(('.png', '.jpg')) and f.split('_z')[0] not in EXCLUDE_PATIENTS
])

patient_ids = sorted(list(set(f.split('_z')[0] for f in all_files)))

rng = random.Random(42)
rng.shuffle(patient_ids)

n = len(patient_ids)
train_ids = set(patient_ids[:int(n * 0.7)])
val_ids = set(patient_ids[int(n * 0.7):int(n * 0.85)])
test_ids = set(patient_ids[int(n * 0.85):])

with open(os.path.join(BASE_DIR, "patient_split.json"), "w", encoding="utf-8") as f:
    json.dump({
        "train": sorted(train_ids),
        "val": sorted(val_ids),
        "test": sorted(test_ids),
        "excluded": sorted(EXCLUDE_PATIENTS)
    }, f, indent=2)

train_files = [f for f in all_files if f.split('_z')[0] in train_ids]
val_files = [f for f in all_files if f.split('_z')[0] in val_ids]
test_files = [f for f in all_files if f.split('_z')[0] in test_ids]

print(f"Пациентов: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")
print(f"Срезов:    Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")

train_gen = MedicalDataGenerator(train_files, batch_size=BATCH_SIZE, augment=True, shuffle=True)
val_gen = MedicalDataGenerator(val_files, batch_size=BATCH_SIZE, augment=False, shuffle=False)

model = build_unet()

checkpoint = ModelCheckpoint(MODEL_SAVE_NAME, monitor='val_dice_coef', mode='max', save_best_only=True, verbose=1)
early_stop = EarlyStopping(monitor='val_dice_coef', patience=15, mode='max', verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6, verbose=1)
csv_logger = CSVLogger(LOG_FILE_NAME, append=False, separator=';')

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop, reduce_lr, csv_logger],
    verbose=2
)
