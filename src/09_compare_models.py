import os
import json
import random
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    recall_score,
    confusion_matrix,
    roc_curve,
)

BASE_DIR = r"C:\Users\eqqce\Desktop\NIR_2\HCC_dataset"
CNN_CSV = os.path.join(BASE_DIR, "cnn_features.csv")

OUT_RESULTS_CSV = os.path.join(BASE_DIR, "comparison_results.csv")
OUT_RESULTS_XLSX = os.path.join(BASE_DIR, "comparison_results.xlsx")
OUT_SEL_RAD_CSV = os.path.join(BASE_DIR, "selected_radiomics_features.csv")
OUT_ROC_PNG = os.path.join(BASE_DIR, "roc_comparison.png")
OUT_IMP_PNG = os.path.join(BASE_DIR, "feature_importance_radiomics.png")

EXCLUDE_PATIENTS = {"HCC_003"}


def find_radiomics_file(base_dir):
    candidates = [
        os.path.join(base_dir, "radiomics_features.csv"),
        os.path.join(base_dir, "radiomics_features.xlsx"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    )


def load_radiomics_table(path):
    if path.lower().endswith((".xlsx", ".xslx")):
        try:
            df = pd.read_excel(path, dtype={"patient_id": str, "filename": str, "sop_uid": str})
    else:
        df = pd.read_csv(path, dtype={"patient_id": str, "filename": str, "sop_uid": str})

    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["filename"] = df["filename"].astype(str).str.strip()
    df["has_tumor"] = pd.to_numeric(df["has_tumor"], errors="raise").astype(int)
    df["mask_pixels"] = pd.to_numeric(df["mask_pixels"], errors="coerce")

    rad_cols = [c for c in df.columns if c.startswith("original_")]
    bad_cells = 0
    for c in rad_cols:
        if not np.issubdtype(df[c].dtype, np.number):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
        bad_cells += int(df[c].isna().sum())

    if bad_cells > 0:
        print(
            f"После чтения {os.path.basename(path)} обнаружено {bad_cells} "
            f"нечисловых/пустых ячеек. Они будут заполнены медианой по train."
        )
    return df, rad_cols


def get_patient_split(df):
    split_path = os.path.join(BASE_DIR, "patient_split.json")
    if os.path.exists(split_path):
        with open(split_path, "r", encoding="utf-8") as f:
            sp = json.load(f)
        train_ids, val_ids, test_ids = set(sp["train"]), set(sp["val"]), set(sp["test"])
    else:
        pids = sorted(df["patient_id"].unique())
        rng = random.Random(42)
        rng.shuffle(pids)
        n = len(pids)
        train_ids = set(pids[:int(n * 0.7)])
        val_ids = set(pids[int(n * 0.7):int(n * 0.85)])
        test_ids = set(pids[int(n * 0.85):])

    assert not (train_ids & val_ids), "Утечка пациентов между train и val!"
    assert not (train_ids & test_ids), "Утечка пациентов между train и test!"
    assert not (val_ids & test_ids), "Утечка пациентов между val и test!"
    return train_ids, val_ids, test_ids


def select_radiomics_features(train_df, val_df, rad_cols):
    no_shape = [c for c in rad_cols if not c.startswith("original_shape2D_")]
    valid_cols = [c for c in no_shape if train_df[c].nunique(dropna=True) > 1]

    corr_area = train_df[valid_cols].apply(lambda x: x.corr(train_df["mask_pixels"])).abs()
    cand = [c for c in valid_cols if pd.notna(corr_area[c]) and corr_area[c] < 0.5]

    corr_y = train_df[cand].apply(lambda x: x.corr(train_df["has_tumor"])).abs().fillna(0.0)
    corr_mat = train_df[cand].corr().abs().fillna(0.0)
    kept = []
    for c in corr_y.sort_values(ascending=False).index:
        if all(corr_mat.loc[c, k] <= 0.90 for k in kept):
            kept.append(c)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(train_df[kept]))
    y_tr = train_df["has_tumor"].values
    y_va = val_df["has_tumor"].values

    best_auc = -1.0
    best_sel = kept
    best_weights = pd.Series(np.ones(len(kept)), index=kept)
    best_C = None

    for C in [0.03, 0.05, 0.10, 0.20]:
        l1 = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=3000, random_state=42)
        l1.fit(X_tr, y_tr)
        weights = pd.Series(l1.coef_[0], index=kept)
        sel = weights[weights.abs() > 1e-4].index.tolist()
        if len(sel) < 5:
            continue

        eval_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=42)),
        ])
        eval_pipe.fit(train_df[sel], y_tr)
        val_auc = roc_auc_score(y_va, eval_pipe.predict_proba(val_df[sel])[:, 1])
        if val_auc > best_auc:
            best_auc = val_auc
            best_sel = sel
            best_weights = weights.loc[sel]
            best_C = C

    print(
        f"Отбор радиомики: {len(rad_cols)} -> без геометрии/площади: {len(cand)} "
        f"-> после декорреляции: {len(kept)} -> после L1 (C={best_C}): {len(best_sel)}"
    )
    return best_sel, best_weights


def select_cnn_features(train_df, cnn_cols):
    """Удаление мёртвых ReLU-каналов и сильной коллинеарности (|r| > 0.95) строго по train."""
    stds = train_df[cnn_cols].std()
    active = stds[stds > 1e-6].index.tolist()

    corr_y = train_df[active].apply(lambda x: x.corr(train_df["has_tumor"])).abs().fillna(0.0)
    corr_mat = train_df[active].corr().abs().fillna(0.0)
    kept = []
    for c in corr_y.sort_values(ascending=False).index:
        if all(corr_mat.loc[c, k] <= 0.95 for k in kept):
            kept.append(c)

    print(f"Отбор СНС:       {len(cnn_cols)} -> активных: {len(active)} -> после декорреляции: {len(kept)}")
    return kept


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    sens = recall_score(y_true, y_pred, zero_division=0)
    return {
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "F1-score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Sensitivity": round(float(sens), 4),
        "Specificity": round(float(spec), 4),
    }


def make_classifiers(preprocessor=None):
    def wrap(clf, need_scaler=True):
        steps = []
        if preprocessor is not None:
            steps.append(("pre", preprocessor))
        else:
            steps.append(("imp", SimpleImputer(strategy="median")))
            if need_scaler:
                steps.append(("sc", StandardScaler()))
        steps.append(("clf", clf))
        return Pipeline(steps)

    return {
        "LogisticRegression": wrap(
            LogisticRegression(C=0.05, max_iter=3000, random_state=42), need_scaler=True
        ),
        "RandomForest": wrap(
            RandomForestClassifier(
                n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
            ),
            need_scaler=False,
        ),
        "GradientBoosting": wrap(
            HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=5, l2_regularization=1.0, random_state=42
            ),
            need_scaler=False,
        ),
    }


def save_feature_importance_plot(weights_series, out_path):
    s = weights_series.reindex(weights_series.abs().sort_values(ascending=True).index)
    labels = [name.replace("original_", "") for name in s.index]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in s.values]

    plt.figure(figsize=(9, max(4.5, len(s) * 0.35)), dpi=150)
    plt.barh(labels, s.values, color=colors, alpha=0.85)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Вес признака в L1-модели (зелёный: выше при опухоли, красный: ниже)")
    plt.title("Отобранные радиомические признаки (PyRadiomics + LASSO)")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    rad_path = find_radiomics_file(BASE_DIR)
    if not os.path.exists(CNN_CSV):
        raise FileNotFoundError(f"Сначала запустите extract_cnn_features.py — не найден {CNN_CSV}")

    print(f"Загрузка радиомики: {rad_path}")
    rad_df, rad_cols = load_radiomics_table(rad_path)

    print(f"Загрузка СНС:       {CNN_CSV}")
    cnn_df = pd.read_csv(
        CNN_CSV,
        dtype={"patient_id": str, "filename": str, "sop_uid": str},
        low_memory=False,
    )
    cnn_df["patient_id"] = cnn_df["patient_id"].str.strip()
    cnn_df["filename"] = cnn_df["filename"].str.strip()
    cnn_cols = [c for c in cnn_df.columns if c.startswith("cnn_")]

    # Объединяем строго по (patient_id, filename), без дробного z_pos
    df = pd.merge(
        rad_df,
        cnn_df[["patient_id", "filename"] + cnn_cols],
        on=["patient_id", "filename"],
        how="inner",
    )
    df = df[~df["patient_id"].isin(EXCLUDE_PATIENTS)].reset_index(drop=True)

    expected_rows = len(rad_df[~rad_df["patient_id"].isin(EXCLUDE_PATIENTS)])
    if len(df) != expected_rows:
        print(f"[Предупреждение] При объединении таблиц совпало {len(df)} из {expected_rows} строк.")
    print(f"Объединённая таблица: {len(df)} срезов, {df['patient_id'].nunique()} пациентов")

    train_ids, val_ids, test_ids = get_patient_split(df)
    train_df = df[df["patient_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_ids)].reset_index(drop=True)
    print(
        f"Пациенты -> Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}\n"
        f"Срезы    -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)} "
        f"(с опухолью в тесте: {int(test_df['has_tumor'].sum())})"
    )

    sel_rad, rad_weights = select_radiomics_features(train_df, val_df, rad_cols)
    sel_cnn = select_cnn_features(train_df, cnn_cols)

    sel_rad_df = pd.DataFrame({
        "feature": rad_weights.index,
        "l1_weight": rad_weights.values,
        "abs_weight": rad_weights.abs().values,
    }).sort_values("abs_weight", ascending=False)
    sel_rad_df.to_csv(OUT_SEL_RAD_CSV, index=False, sep=";")
    save_feature_importance_plot(rad_weights, OUT_IMP_PNG)

    n_pca = min(32, len(sel_cnn), len(train_df) - 1)
    early_preproc = ColumnTransformer([
        (
            "rad",
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
            sel_rad,
        ),
        (
            "cnn",
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("pca", PCA(n_components=n_pca, random_state=42)),
            ]),
            sel_cnn,
        ),
    ])

    experiments = [
        (f"1. Радиомика ({len(sel_rad)} призн.)", sel_rad, None),
        (f"2. СНС U-Net ({len(sel_cnn)} призн.)", sel_cnn, None),
        (f"3. Early Fusion ({len(sel_rad)} рад. + {n_pca} PCA СНС)", sel_rad + sel_cnn, early_preproc),
    ]

    y_tr = train_df["has_tumor"].values
    y_va = val_df["has_tumor"].values
    y_te = test_df["has_tumor"].values

    rows = []
    best_by_mod = {}  # mod_name -> (clf_name, val_prob, test_prob, val_auc, test_auc)
    all_preds = {}    # (mod_name, clf_name) -> (val_prob, test_prob, val_auc, test_auc)

    for mod_name, cols, preproc in experiments:
        best_val_auc = -1.0
        for clf_name, model in make_classifiers(preproc).items():
            model.fit(train_df[cols], y_tr)
            val_prob = model.predict_proba(val_df[cols])[:, 1]
            test_prob = model.predict_proba(test_df[cols])[:, 1]

            val_m = compute_metrics(y_va, val_prob)
            test_m = compute_metrics(y_te, test_prob)
            all_preds[(mod_name, clf_name)] = (val_prob, test_prob, val_m["ROC-AUC"], test_m["ROC-AUC"])

            rows.append({
                "Модальность": mod_name,
                "Классификатор": clf_name,
                "Val_AUC": val_m["ROC-AUC"],
                "Test_AUC": test_m["ROC-AUC"],
                "Test_F1": test_m["F1-score"],
                "Test_Acc": test_m["Accuracy"],
                "Test_Sens": test_m["Sensitivity"],
                "Test_Spec": test_m["Specificity"],
            })

            if val_m["ROC-AUC"] > best_val_auc:
                best_val_auc = val_m["ROC-AUC"]
                best_by_mod[mod_name] = (clf_name, val_prob, test_prob, val_m["ROC-AUC"], test_m["ROC-AUC"])

    # LATE FUSION
    rad_key = experiments[0][0]
    cnn_key = experiments[1][0]
    clf_names = ["LogisticRegression", "RandomForest", "GradientBoosting"]
    weights_grid = np.linspace(0.0, 1.0, 101)

    best_lf = None
    for r_clf in clf_names:
        r_va, r_te, _, _ = all_preds[(rad_key, r_clf)]
        for c_clf in clf_names:
            c_va, c_te, _, _ = all_preds[(cnn_key, c_clf)]
            w = float(max(weights_grid, key=lambda w_: roc_auc_score(y_va, w_ * r_va + (1.0 - w_) * c_va)))
            va_p = w * r_va + (1.0 - w) * c_va
            va_auc = float(roc_auc_score(y_va, va_p))
            if best_lf is None or va_auc > best_lf["val_auc"]:
                te_p = w * r_te + (1.0 - w) * c_te
                best_lf = {
                    "r_clf": r_clf,
                    "c_clf": c_clf,
                    "w": w,
                    "val_p": va_p,
                    "test_p": te_p,
                    "val_auc": va_auc,
                }

    late_val_m = compute_metrics(y_va, best_lf["val_p"])
    late_test_m = compute_metrics(y_te, best_lf["test_p"])
    late_name = f"4. Late Fusion (w_рад={best_lf['w']:.2f}, w_СНС={1 - best_lf['w']:.2f})"
    pair_label = f"{best_lf['r_clf']} + {best_lf['c_clf']}"

    rows.append({
        "Модальность": late_name,
        "Классификатор": pair_label,
        "Val_AUC": late_val_m["ROC-AUC"],
        "Test_AUC": late_test_m["ROC-AUC"],
        "Test_F1": late_test_m["F1-score"],
        "Test_Acc": late_test_m["Accuracy"],
        "Test_Sens": late_test_m["Sensitivity"],
        "Test_Spec": late_test_m["Specificity"],
    })

    r_va, r_te, r_vauc, r_tauc = all_preds[(rad_key, best_lf["r_clf"])]
    c_va, c_te, c_vauc, c_tauc = all_preds[(cnn_key, best_lf["c_clf"])]
    best_by_mod[rad_key] = (best_lf["r_clf"], r_va, r_te, r_vauc, r_tauc)
    best_by_mod[cnn_key] = (best_lf["c_clf"], c_va, c_te, c_vauc, c_tauc)
    best_by_mod[late_name] = (
        pair_label,
        best_lf["val_p"],
        best_lf["test_p"],
        late_val_m["ROC-AUC"],
        late_test_m["ROC-AUC"],
    )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_RESULTS_CSV, index=False, sep=";")
    try:
        res_df.to_excel(OUT_RESULTS_XLSX, index=False)
    except ImportError:
        pass

    print("\n" + "=" * 98)
    print(f"ИТОГОВОЕ СРАВНЕНИЕ КАЧЕСТВА КЛАССИФИКАЦИИ (ТЕСТ: {len(test_ids)} ПАЦИЕНТОВ, {len(test_df)} СРЕЗОВ)")
    print("=" * 98)
    print(res_df.to_string(index=False))


    plt.figure(figsize=(8.5, 6.2), dpi=150)
    palette = ["#1f77b4", "#ff7f0e", "#9467bd", "#2ca02c"]
    for (mod_name, (clf_name, _, test_p, _, test_auc)), col in zip(best_by_mod.items(), palette):
        fpr, tpr, _ = roc_curve(y_te, test_p)
        plt.plot(fpr, tpr, lw=2.2, color=col, label=f"{mod_name} [{clf_name}] — AUC = {test_auc:.4f}")

    plt.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Случайный классификатор (AUC = 0.50)")
    plt.xlabel("False Positive Rate (1 - Специфичность)", fontsize=11)
    plt.ylabel("True Positive Rate (Чувствительность)", fontsize=11)
    plt.title("Сравнение ROC-кривых: Радиомика, СНС и Объединённые признаки", fontsize=12)
    plt.legend(loc="lower right", fontsize=8.8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_ROC_PNG)
    plt.close()

    print("\nСохранены файлы:")
    print(f"  - Таблица метрик:          {OUT_RESULTS_CSV} (и .xlsx)")
    print(f"  - Отобранная радиомика:    {OUT_SEL_RAD_CSV}")
    print(f"  - ROC-кривые:              {OUT_ROC_PNG}")
    print(f"  - Важность признаков:      {OUT_IMP_PNG}")


if __name__ == "__main__":
    main()
