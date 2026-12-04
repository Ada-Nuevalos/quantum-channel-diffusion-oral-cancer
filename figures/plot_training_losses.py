"""
Plot training and validation loss curves from .npy files.
Specify the model type to select the corresponding y-axis label.

Example:
-----
python plot_training_losses.py \
    --train-file train_losses.npy \
    --val-file val_losses.npy \
    --output-dir ./figures \
    --model-name "Classical Pretraining" \
    --model-type classical
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker



plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})

COLOR_TRAIN = "#0072B2"
COLOR_VAL = "#D55E00"

YLABELS = {
    "classical": r"$\mathrm{MSE}(\epsilon, \epsilon_\theta(x_t,t))$",
    "quantum_inspired": r"$\mathrm{MSE}(x_0, f_\theta(x_t, t))$",
}



def load_losses(train_path, val_path):
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"File not found: {train_path}")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"File not found: {val_path}")

    train = np.load(train_path)
    val = np.load(val_path)

    n = min(len(train), len(val))
    if n == 0:
        raise ValueError("The loss files are empty.")

    epochs = np.arange(1, n + 1)

    return train[:n], val[:n], epochs

def plot_losses(train, val, epochs, output_path, title, model_type):
    fig, ax = plt.subplots(figsize=(7.2, 4.5))

    ax.plot(
        epochs,
        train,
        color=COLOR_TRAIN,
        linewidth=1.6,
        label="Training",
    )

    ax.plot(
        epochs,
        val,
        color=COLOR_VAL,
        linewidth=1.4,
        label="Validation",
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel(YLABELS[model_type])
    ax.set_title(title, fontsize=12, pad=6)

    ax.set_xlim(left=-3)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(20))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))

    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot training and validation loss.")

    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--val-file", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./figures")

    parser.add_argument(
        "--filename",
        type=str,
        default="losses",
        help="Output filename."
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="Model",
        help="Model name for the plot title."
    )

    parser.add_argument(
        "--model-type",
        type=str,
        choices=["classical", "quantum_inspired"],
        default="classical",
        help="Model type, used to select the y-axis label."
    )

    parser.add_argument(
        "--format",
        type=str,
        default="pdf",
        choices=["pdf", "png", "svg"],
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train, val, epochs = load_losses(args.train_file, args.val_file)

    print(f"Epochs used:   {len(epochs)}")
    print(f"Train final:   {train[-1]:.5f}")
    print(f"Val final:     {val[-1]:.5f}")
    print(f"Minimum val:   {val.min():.5f} (epoch {val.argmin() + 1})")

    title = f"{args.model_name}: Loss over epochs"

    output_path = os.path.join(
        args.output_dir,
        f"{args.filename}.{args.format}"
    )

    plot_losses(train, val, epochs, output_path, title, args.model_type)


if __name__ == "__main__":
    main()