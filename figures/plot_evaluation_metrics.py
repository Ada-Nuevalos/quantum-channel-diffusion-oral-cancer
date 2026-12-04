"""Plot evaluation metrics (FID, KID, CMMD) from the aggregated CSV (agg.csv)
produced by the evaluation scripts.

Compatible con formato:
    epoch
    fid_v_mean, fid_v_std
    fid_t_mean, fid_t_std
    ...

Example:
-----
python plot_evaluation_metrics.py \
  --csv-file ./quantum_inspired_model/pretraining/results/agg.csv \
  --output-dir ./quantum_inspired_model/pretraining/figures \
  --model-name "Quantum-Inspired Pretraining"

"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# Plot style configuration.
plt.rcParams.update({
    "font.family":       "serif",
    "font.serif":        ["Times New Roman", "DejaVu Serif"],
    "font.size":         11,
    "axes.titlesize":    12,
    "axes.labelsize":    11,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linewidth":    0.5,
    "lines.linewidth":   1.6,
    "lines.markersize":  4,
})

COLORS = {
    "Training": "#0072B2",
    "Validation": "#D55E00"
}

METRICS_CONFIG = {
    "fid": {"ylabel": "FID ↓", "format": "%.0f"},
    "kid": {"ylabel": "KID ↓", "format": "%.3f"},
    "cmmd": {"ylabel": "CMMD ↓", "format": "%.4f"},
}



def load_metrics(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if "epoch" not in df.columns:
        raise ValueError("The CSV must contain an 'epoch' column.")

    return df.sort_values("epoch").reset_index(drop=True)


def mark_best(ax, epochs, values, color):
    idx = int(np.argmin(values))
    ax.axvline(epochs[idx], color=color, linestyle=":", alpha=0.6)
    ax.plot(
        epochs[idx],
        values[idx],
        "*",
        color=color,
        markersize=10,
        zorder=5,
        markeredgecolor="white"
    )


def plot_metric(df, metric, output_path, model_name=""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

    # Full range and zoomed view.
    df_full = df.copy()
    df_zoom = df[df["epoch"] >= max(df["epoch"]) - 100] # Controls the zoom range.

    for ax, df_sub, title in [
        (ax1, df_full, "All epochs"),
        (ax2, df_zoom, "Most recent epochs"),
    ]:
        epochs = df_sub["epoch"].values

        for label, suffix in [("Training", "t"), ("Validation", "v")]:
            mean_col = f"{metric}_{suffix}_mean"
            std_col = f"{metric}_{suffix}_std"

            if mean_col not in df_sub.columns:
                continue

            mean = df_sub[mean_col].values
            std = df_sub[std_col].values
            color = COLORS[label]

            ax.fill_between(epochs, mean - std, mean + std, alpha=0.25, color=color)
            ax.plot(epochs, mean, label=label, color=color)

            mark_best(ax, epochs, mean, color)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(METRICS_CONFIG[metric]["ylabel"])
        ax.yaxis.set_major_formatter(
            ticker.FormatStrFormatter(METRICS_CONFIG[metric]["format"])
        )
        ax.set_title(title)

    ax1.legend(title="Mean ± SD")

    fig.suptitle(f"{model_name}: {metric.upper()} over epochs", fontsize=12)
    fig.tight_layout()

    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot metrics from agg.csv.")

    parser.add_argument("--csv-file", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./figures")
    parser.add_argument("--model-name", type=str, default="Model")

    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["fid", "kid", "cmmd"]
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_metrics(args.csv_file)

    print("Available epochs:")
    print(sorted(df["epoch"].unique()))
    print()

    for metric in args.metrics:
        output_path = os.path.join(
            args.output_dir,
            f"{metric}.png"
        )

        plot_metric(
            df,
            metric,
            output_path,
            model_name=args.model_name
        )


if __name__ == "__main__":
    main()