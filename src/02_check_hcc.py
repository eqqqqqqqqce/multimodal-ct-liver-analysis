import os
import cv2
import numpy as np
from collections import defaultdict

BASE_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset"
IMG_DIR = os.path.join(BASE_DIR, "liver_with_tumor")
L_MASK_DIR = os.path.join(BASE_DIR, "masks_of_liver_with_tumor")
T_MASK_DIR = os.path.join(BASE_DIR, "masks_of_tumor")
QA_DIR = os.path.join(BASE_DIR, "qa_check")
os.makedirs(QA_DIR, exist_ok=True)

files = sorted([f for f in os.listdir(IMG_DIR) if f.endswith(".png")])

suspicious = []
best_slice_per_patient = {}  # patient_id -> (tumor_area, filename, air_ratio)

for f in files:
    pid = f.split("_z")[0]
    img_path = os.path.join(IMG_DIR, f)
    l_path = os.path.join(L_MASK_DIR, f)
    t_path = os.path.join(T_MASK_DIR, f)

    if not os.path.exists(l_path) or not os.path.exists(t_path):
        suspicious.append((f, "нет файла маски"))
        continue

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    l_mask = cv2.imread(l_path, cv2.IMREAD_GRAYSCALE)
    t_mask = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE)

    if img.shape != l_mask.shape or img.shape != t_mask.shape:
        suspicious.append((f, f"разные размеры: {img.shape} vs {l_mask.shape}"))
        continue

    liver_pixels = img[l_mask > 0]
    if len(liver_pixels) == 0:
        suspicious.append((f, "пустая маска печени"))
        continue

    # доля пикселей печени, попавших на чистый чёрный фон (воздух <= -100 HU)
    air_ratio = float(np.mean(liver_pixels == 0))
    # доля пикселей печени, упёршихся в белый потолок (>= 300 HU)
    white_ratio = float(np.mean(liver_pixels == 255))

    if air_ratio > 0.15:
        suspicious.append((f, f"маска печени в воздухе ({air_ratio:.0%})"))
    elif white_ratio > 0.30:
        suspicious.append((f, f"пересвет / ошибка HU ({white_ratio:.0%})"))

    tumor_area = int(np.sum(t_mask > 0))
    if pid not in best_slice_per_patient or tumor_area > best_slice_per_patient[pid][0]:
        best_slice_per_patient[pid] = (tumor_area, f, air_ratio)

print(f"\nПодозрительных срезов найдено: {len(suspicious)}")
for fname, reason in suspicious[:25]:
    print(f"  [!] {fname}: {reason}")
if len(suspicious) > 25:
    print(f"  ... и ещё {len(suspicious) - 25}")

TILE_SIZE = 256
GRID = 5
patients = sorted(best_slice_per_patient.keys())

def make_overlay_tile(fname, pid, air_ratio):
    img = cv2.imread(os.path.join(IMG_DIR, fname), cv2.IMREAD_GRAYSCALE)
    l_mask = cv2.imread(os.path.join(L_MASK_DIR, fname), cv2.IMREAD_GRAYSCALE)
    t_mask = cv2.imread(os.path.join(T_MASK_DIR, fname), cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (TILE_SIZE, TILE_SIZE))
    l_mask = cv2.resize(l_mask, (TILE_SIZE, TILE_SIZE), interpolation=cv2.INTER_NEAREST) > 0
    t_mask = cv2.resize(t_mask, (TILE_SIZE, TILE_SIZE), interpolation=cv2.INTER_NEAREST) > 0

    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR).astype(np.float32)

    liver_only = l_mask & (~t_mask)
    rgb[liver_only] = rgb[liver_only] * 0.65 + np.array([0, 0, 220]) * 0.35
    rgb[t_mask] = rgb[t_mask] * 0.55 + np.array([0, 230, 0]) * 0.45

    tile = np.clip(rgb, 0, 255).astype(np.uint8)
    color = (0, 255, 255) if air_ratio <= 0.15 else (0, 0, 255)
    cv2.putText(tile, f"{pid} air:{air_ratio:.0%}", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return tile

per_page = GRID * GRID
for page_idx in range(0, len(patients), per_page):
    chunk = patients[page_idx:page_idx + per_page]
    tiles = [make_overlay_tile(best_slice_per_patient[p][1], p, best_slice_per_patient[p][2]) for p in chunk]

    while len(tiles) < per_page:
        tiles.append(np.zeros((TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8))

    rows = [np.hstack(tiles[r * GRID:(r + 1) * GRID]) for r in range(GRID)]
    grid_img = np.vstack(rows)
    out_path = os.path.join(QA_DIR, f"qa_grid_{page_idx // per_page + 1}.png")
    cv2.imwrite(out_path, grid_img)

print(f"\nМозаики сохранены в папку: {QA_DIR}")
