import os
import pandas as pd
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "src" else SCRIPT_DIR

LOG_PATH = os.path.join(PROJECT_DIR, "results", "training_log.csv")
OUT_PATH = os.path.join(PROJECT_DIR, "figures", "training_metrics.png")


def read_training_log(path):
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
    sep = ";" if ";" in header else ","
    return pd.read_csv(path, sep=sep)


def main():
    if not os.path.exists(LOG_PATH):
        raise FileNotFoundError(f"Не найден файл лога: {LOG_PATH}")

    df = read_training_log(LOG_PATH)

    if "epoch" in df.columns:
        epochs = df["epoch"] + (1 if df["epoch"].min() == 0 else 0)
    else:
        epochs = pd.Series(range(1, len(df) + 1))

    best_idx = df["val_dice_coef"].idxmax()
    best_epoch = int(epochs.iloc[best_idx])
    best_val_dice = float(df.loc[best_idx, "val_dice_coef"])

    lr_col = next((c for c in ("learning_rate", "lr") if c in df.columns), None)
    n_plots = 3 if lr_col else 2

    fig, axes = plt.subplots(1, n_plots, figsize=(5.4 * n_plots, 4.8), dpi=150)

    axes[0].plot(epochs, df["loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(epochs, df["val_loss"], label="Val Loss", linewidth=1.8)
    axes[0].axvline(best_epoch, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].set_title("Loss (BCE + Dice)")
    axes[0].set_xlabel("Эпоха")
    axes[0].grid(True, alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, df["dice_coef"], label="Train Dice", linewidth=1.8)
    axes[1].plot(epochs, df["val_dice_coef"], label="Val Dice", linewidth=1.8)
    axes[1].axvline(best_epoch, color="gray", linestyle="--", linewidth=1, alpha=0.6)
    axes[1].scatter(
        [best_epoch],
        [best_val_dice],
        color="#d62728",
        zorder=5,
        label=f"Best Val ({best_epoch} эп.: {best_val_dice:.4f})",
    )
    axes[1].set_title("Dice Coefficient")
    axes[1].set_xlabel("Эпоха")
    axes[1].grid(True, alpha=0.4)
    axes[1].legend(loc="lower right")

    if lr_col:
        axes[2].step(epochs, df[lr_col], where="post", color="#2ca02c", linewidth=2.0, label="Learning Rate")
        axes[2].axvline(best_epoch, color="gray", linestyle="--", linewidth=1, alpha=0.6)
        axes[2].set_yscale("log")
        axes[2].set_title("Learning Rate (ReduceLROnPlateau)")
        axes[2].set_xlabel("Эпоха")
        axes[2].grid(True, which="both", alpha=0.35)
        axes[2].legend(loc="lower left")

    plt.tight_layout(w_pad=2.2)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"График сохранён: {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
