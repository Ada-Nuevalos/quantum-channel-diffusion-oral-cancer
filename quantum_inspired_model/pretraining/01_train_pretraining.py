"""Pretrain the quantum-inspired diffusion model on general intraoral images.

The U-Net predicts the clean image from x_t corrupted by the depolarizing
channel. The loss is the MSE between the predicted and real clean images.
Save checkpoints every five epochs and loss curves as .npy files for later
visualization.

Example with n_shots = 16:
    python 01_train_pretraining.py \
        --image-folder ../../data/intraoral_general_dataset \
        --checkpoint-dir ./quantum_checkpoints_pretrain \
        --lr 1e-4 \
        --T 1000 \
        --img-size 256 \
        --epochs 200 \
        --batch-size 32 \
        --n-shots 16
"""

import os
import gc
import argparse
from glob import glob
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from diffusers import UNet2DModel
from tqdm import tqdm

# Resolve the repository root to import local modules.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.depolarizing_diffusion import DepolarizingDiffusion
from src.diffusion_utils import build_unet, ImageDataset, find_images


# --- Training loop ---
def train_model(dataloader, valid_dataloader, model, diff,
                optimizer, scaler, loss_fn, epochs,
                checkpoint_dir, device):
    """
    Train the U-Net with the quantum depolarizing channel.

    Objective: min_θ E[||x̂₀ - x₀||²], where
    x_t ~ Binomial(n_shots, P(|1⟩|x₀,t)) under the channel, and the network
    predicts x₀ directly rather than the noise ε.
    """
    tl_path = os.path.join(checkpoint_dir, 'train_losses_quantum.npy')
    vl_path = os.path.join(checkpoint_dir, 'val_losses_quantum.npy')

    # ── Load loss histories when available ────────────────────────────
    try:
        train_losses = np.load(tl_path).tolist()
    except Exception:
        train_losses = []
    try:
        val_losses = np.load(vl_path).tolist()
    except Exception:
        val_losses = []

    os.makedirs(checkpoint_dir, exist_ok=True)

    start_epoch = 0
    best_val_loss = float('inf')

    # ── Load the latest checkpoint to resume training, if available ────
    latest = glob(os.path.join(checkpoint_dir, 'unet_quantum_checkpoint-*.pth'))
    if latest:
        latest.sort(key=os.path.getmtime, reverse=True)
        ck = torch.load(latest[0], map_location='cpu')
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scaler.load_state_dict(ck['scaler_state_dict'])
        model.to(device)
        # Move optimizer state tensors to the current device.
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        start_epoch = ck['epoch'] + 1
        best_val_loss = ck.get('best_val_loss', float('inf'))
        print(f"Checkpoint loaded. Resuming from epoch {start_epoch}.")
    else:
        model.to(device)
        print("Starting training from epoch 0.")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")
    print(f"n_shots={diff.n_shots}  T={diff.T}")

    for epoch in range(start_epoch, epochs):
        # ── Training epoch ─────────────────────────────────────────────
        model.train()
        total_loss = 0.0

        with tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
            for images in pbar:
                images = images.to(device)
                # Quantum forward process: generate corrupted x_t and clean target x_0.
                x_t, t_batch, x0_clean = diff.get_training_batch_torch(images)

                optimizer.zero_grad()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16,
                                        enabled=(device.type == 'cuda')):
                    # Predict the clean image x₀ from corrupted x_t.
                    # Unlike the classical model, this network predicts the image.
                    x0_hat = model(x_t, t_batch).sample
                    loss = loss_fn(x0_hat, x0_clean.to(x0_hat.dtype))

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.5f}")

        avg_train = total_loss / len(dataloader)
        train_losses.append(avg_train)
        print(f"Epoch {epoch+1} — Train Loss: {avg_train:.5f}")

        # ── Validation at the end of the epoch ──────────────────────────
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for val_images in valid_dataloader:
                val_images = val_images.to(device, non_blocking=True)
                x_t_v, t_v, x0_v = diff.get_training_batch_torch(val_images)
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16,
                                        enabled=(device.type == 'cuda')):
                    x0_hat_v = model(x_t_v, t_v).sample
                    val_loss = loss_fn(x0_hat_v, x0_v.to(x0_hat_v.dtype))
                val_total += val_loss.item()

        avg_val = val_total / len(valid_dataloader)
        val_losses.append(avg_val)
        print(f"Epoch {epoch+1} — Val Loss:   {avg_val:.5f}")

        # ── Save a checkpoint every five epochs and at the final epoch ─
        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            ck_path = os.path.join(checkpoint_dir, f"unet_quantum_checkpoint-{epoch+1}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'loss': avg_train,
                'best_val_loss': best_val_loss,
                'n_shots': diff.n_shots,
                'T': diff.T,
            }, ck_path)
            np.save(tl_path, np.array(train_losses))
            np.save(vl_path, np.array(val_losses))
            print(f"Checkpoint: {ck_path}")

        # ── Save the best model according to validation loss ───────────
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_path = os.path.join(checkpoint_dir, "unet_quantum_best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'loss': avg_train,
                'best_val_loss': best_val_loss,
                'n_shots': diff.n_shots,
                'T': diff.T,
            }, best_path)
            print(f"New best model — val_loss={best_val_loss:.5f}")

        torch.cuda.empty_cache()

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.5f}")



def main():
    # ── Command-line arguments for training configuration ──────────────
    parser = argparse.ArgumentParser(
        description="Train a U-Net with the quantum depolarizing channel."
    )
    parser.add_argument("--image-folder", type=str, 
                        default="../../data/intraoral_general_dataset",
                        help="Dataset root containing train/images and valid/images.")
    parser.add_argument("--checkpoint-dir", type=str,
                        default="./quantum_checkpoints_pretraining",
                        help="Directory for checkpoints and loss curves.")
    parser.add_argument("--epochs", type=int, default=200,
                        help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--n-shots", type=int, required=True,
                        help="Number of measurement shots.")
    parser.add_argument("--T", type=int, default=1000,
                        help="Number of diffusion steps.")
    parser.add_argument("--img-size", type=int, default=256,
                        help="Image size (e.g. 256x256).")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Number of DataLoader workers (defaults to half the CPU cores).")
    args = parser.parse_args()

    # ── Select the available device ───────────────────────────────────
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {DEVICE}")
    gc.collect()
    torch.cuda.empty_cache()

    # ── Resolve image paths ───────────────────────────────────────────
    train_paths = find_images(os.path.join(args.image_folder, 'train/images'))
    valid_paths = find_images(os.path.join(args.image_folder, 'valid/images'))
    print(f"Train: {len(train_paths)}  |  Valid: {len(valid_paths)}")

    if not train_paths:
        raise FileNotFoundError(f"No images found in {args.image_folder}/train/images/")

    if not valid_paths:
        raise FileNotFoundError(f"No images found in {args.image_folder}/valid/images/")

    n_workers = args.num_workers or max(1, os.cpu_count() // 2)

    # ── Create data loaders ───────────────────────────────────────────
    train_loader = DataLoader(
        ImageDataset(train_paths, args.img_size),
        batch_size=args.batch_size, shuffle=True,
        pin_memory=True, num_workers=n_workers
    )
    valid_loader = DataLoader(
        ImageDataset(valid_paths, args.img_size),
        batch_size=args.batch_size, shuffle=False,
        pin_memory=True, num_workers=n_workers
    )

    # ── Initialize the quantum depolarizing channel ───────────────────
    diff = DepolarizingDiffusion(T=args.T, n_shots=args.n_shots)
    print(f"\nDepolarizing channel: T={args.T}, n_shots={args.n_shots}")
    print(f"  γ̄_0={diff.gamma_bar(0):.4f}  γ̄_T={diff.gamma_bar(args.T):.4f}")
    print(f"  std prior = 1/√{args.n_shots} = {1/args.n_shots**0.5:.4f}")

    # ── Build the U-Net ───────────────────────────────────────────────
    model = build_unet(img_size=args.img_size, timesteps=args.T)
    model.enable_gradient_checkpointing()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # ── Configure optimization ────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    scaler = torch.amp.GradScaler(device='cuda')

    # ── Training ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Pretraining: U-Net with quantum depolarizing channel")
    print(f"  n_shots : {args.n_shots}")
    print(f"  LR      : {args.lr:.1e}")
    print(f"  Epochs  : {args.epochs}")
    print(f"  Batch   : {args.batch_size}")
    print(f"{'='*60}\n")

    train_model(
        train_loader, valid_loader, model, diff,
        optimizer, scaler, loss_fn,
        args.epochs, args.checkpoint_dir, DEVICE
    )


if __name__ == "__main__":
    main()
