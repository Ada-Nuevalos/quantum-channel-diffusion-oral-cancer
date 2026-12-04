"""Fine-tune the quantum-inspired model on the oral cancer lesion dataset.

Save checkpoints every five epochs and loss curves as .npy files for later
visualization.

Example with n_shots=16 pretraining and fine-tuning on oral cancer:
    python 01_train_finetuning.py \
        --image-folder ../../data/oral_cancer_splits \
        --pretrained-checkpoint ../pretraining/quantum_pretraining.pth \
        --n-shots 16 \
        --checkpoint-dir ./checkpoints-quantum-finetuning \
        --lr 1e-5 \
        --T 1000 \
        --img-size 256 \
        --epochs 200 \
        --batch-size 32 \
        --grad-accum-steps 6  \
        --lr-min 1e-7 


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
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from diffusers import UNet2DModel
from tqdm import tqdm
import cv2
import math

# Resolve the repository root to import local modules.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.depolarizing_diffusion import DepolarizingDiffusion
from src.diffusion_utils import build_unet, ImageDataset, find_images

# --- Load the pretrained model ---
def load_pretrained(checkpoint_path, device, img_size=256, timesteps=1000):
    """
    Load the quantum-inspired model checkpoint pretrained on general intraoral images.
    """
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model = build_unet(img_size=img_size, timesteps=timesteps)

    if isinstance(ck, dict) and "model_state_dict" in ck:
        state_dict  = ck["model_state_dict"]
        epoch_saved = ck.get("epoch", "?")
        n_shots_ck  = ck.get("n_shots", "?")
        val_loss_ck = ck.get("best_val_loss", float("nan"))
        print("  Pretrained checkpoint:")
        print(f"    saved epoch    : {epoch_saved}")
        print(f"    n_shots        : {n_shots_ck}")
        print(f"    val_loss_train : {val_loss_ck:.5f}")
    else:
        state_dict = ck
        print("  Checkpoint contains a state dictionary directly.")

    model.load_state_dict(state_dict)
    model.enable_gradient_checkpointing()
    return model.to(device)

# --- Fine-tune the quantum-inspired model on oral cancer images ---
def finetune_model(
    train_loader,
    valid_loader,
    model,
    diff,
    optimizer,
    scaler,
    loss_fn,
    scheduler_lr,
    epochs,
    checkpoint_dir,
    device,
    grad_accum_steps=6,
    resume=False,
):
    """
    Fine-tune the quantum-inspired model on the oral cancer dataset.

    The objective is the same as during pretraining:
        min_θ E[||x̂₀ - x₀||²]
    where x_t ~ Binomial(n_shots, P(|1⟩|x₀,t)).
    """
    tl_path = os.path.join(checkpoint_dir, "train_losses_finetune.npy")
    vl_path = os.path.join(checkpoint_dir, "val_losses_finetune.npy")

    # ── Load loss histories when available ────────────────────────────
    try:    
        train_losses = np.load(tl_path).tolist()
    except: 
        train_losses = []
    try:    
        val_losses   = np.load(vl_path).tolist()
    except: 
        val_losses   = []

    os.makedirs(checkpoint_dir, exist_ok=True)

    start_epoch   = 0
    best_val_loss = float("inf")

    # ── Resume from a fine-tuning checkpoint when requested ────────────
    latest_ft = glob(os.path.join(checkpoint_dir, "unet_quantum_ft_checkpoint-*.pth"))
    if resume and latest_ft:
        latest_ft.sort(key=os.path.getmtime, reverse=True)
        ck = torch.load(latest_ft[0], map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        if scheduler_lr and "scheduler_lr_state_dict" in ck:
            scheduler_lr.load_state_dict(ck["scheduler_lr_state_dict"])
        model.to(device)
        # Move optimizer state tensors to the current device.
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        start_epoch   = ck["epoch"] + 1
        best_val_loss = ck.get("best_val_loss", float("inf"))
        print(f"  Fine-tuning resumed from epoch {start_epoch}.")
    else:
        model.to(device)
        if latest_ft and not resume:
            print("  [WARNING] Fine-tuning checkpoints exist, but --resume was not set.")
            print("            Starting from pretrained weights.")
        else:
            print("  Starting fine-tuning from pretrained weights (epoch 0).")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {n_params:,}")
    print(f"  n_shots={diff.n_shots}  T={diff.T}")
    print(f"  grad_accum_steps={grad_accum_steps}")
    print(f"  LR inicial: {optimizer.param_groups[0]['lr']:.2e}")
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    print(f"  Approx. updates/epoch: {updates_per_epoch}")
    if updates_per_epoch <= 2:
        print("  [WARNING] Very few updates per epoch; the model may be undertrained.")

    optimizer.zero_grad()

    # ── Epoch loop ─────────────────────────────────────────────────────
    for epoch in range(start_epoch, epochs):
        # ── Training epoch with gradient accumulation ──────────────────
        model.train()
        total_loss = 0.0
        accum_counter = 0

        with tqdm(train_loader, desc=f"FT Epoch {epoch+1}/{epochs}") as pbar:
            for batch_idx, images in enumerate(pbar):
                images = images.to(device)

                # Quantum forward process: x_t ~ Binomial(n_shots, P(|1⟩|x₀,t)).
                x_t, t_batch, x0_clean = diff.get_training_batch_torch(images)

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda"),
                ):
                    x0_hat = model(x_t, t_batch).sample
                    # MSE loss on x0_hat, as in pretraining.
                    raw_loss = loss_fn(x0_hat, x0_clean.to(x0_hat.dtype))
                    loss = raw_loss / grad_accum_steps

                scaler.scale(loss).backward()
                accum_counter += 1

                # Update every grad_accum_steps batches.
                is_last_batch = (batch_idx == len(train_loader) - 1)
                if accum_counter == grad_accum_steps or is_last_batch:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    accum_counter = 0

                total_loss += raw_loss.item()
                pbar.set_postfix(loss=f"{raw_loss.item():.5f}")

        avg_train = total_loss / len(train_loader)
        train_losses.append(avg_train)
        print(f"FT Epoch {epoch+1} — Train Loss: {avg_train:.5f}  "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")

        # ── Validation at the end of the epoch ──────────────────────────
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for val_images in valid_loader:
                val_images = val_images.to(device, non_blocking=True)
                x_t_v, t_v, x0_v = diff.get_training_batch_torch(val_images)
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=(device.type == "cuda"),
                ):
                    x0_hat_v = model(x_t_v, t_v).sample
                    val_loss = loss_fn(x0_hat_v, x0_v.to(x0_hat_v.dtype))
                val_total += val_loss.item()
                torch.cuda.empty_cache()

        avg_val = val_total / len(valid_loader)
        val_losses.append(avg_val)
        print(f"FT Epoch {epoch+1} — Val Loss:   {avg_val:.5f}")

        # ── Learning-rate scheduler: cosine annealing ──────────────────
        if scheduler_lr:
            scheduler_lr.step()

        # ── Save a checkpoint every five epochs and at the final epoch ─
        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            ck_path = os.path.join(
                checkpoint_dir,
                f"unet_quantum_ft_checkpoint-{epoch+1}.pth"
            )
            state = {
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict":    scaler.state_dict(),
                "loss":                 avg_train,
                "best_val_loss":        best_val_loss,
                "n_shots":              diff.n_shots,
                "T":                    diff.T,
            }
            if scheduler_lr:
                state["scheduler_lr_state_dict"] = scheduler_lr.state_dict()
            torch.save(state, ck_path)
            np.save(tl_path, np.array(train_losses))
            np.save(vl_path, np.array(val_losses))
            print(f"  Checkpoint FT: {ck_path}")

        # ── Save the best model according to validation loss ───────────
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_path = os.path.join(checkpoint_dir, "unet_quantum_ft_best_model.pth")
            state = {
                "epoch":                epoch,
                "model_state_dict":     model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict":    scaler.state_dict(),
                "loss":                 avg_train,
                "best_val_loss":        best_val_loss,
                "n_shots":              diff.n_shots,
                "T":                    diff.T,
            }
            if scheduler_lr:
                state["scheduler_lr_state_dict"] = scheduler_lr.state_dict()
            torch.save(state, best_path)
            print(f"  New best fine-tuned model — val_loss={best_val_loss:.5f}")

        torch.cuda.empty_cache()

    print(f"\nFine-tuning complete. Best val_loss: {best_val_loss:.5f}")
    return train_losses, val_losses



def main():
    # ── Command-line arguments for fine-tuning ─────────────────────────
    parser = argparse.ArgumentParser(
        description="Fine-tune the quantum-inspired model on the oral cancer dataset."
    )
    
    # ── Paths ──────────────────────────────────────────────────────────
    parser.add_argument("--pretrained-checkpoint", type=str, required=True,
                        help="Pretrained quantum-inspired model checkpoint. "
                             "Example: ./checkpoints-n16/"
                             "unet_quantum_checkpoint-135.pth")
    parser.add_argument("--image-folder",   type=str, 
                        default="../../data/oral_cancer_splits",
                        help="Oral cancer dataset root containing train_augmented/ and val/. "
                             "Alternatively, use --train-folder and --val-folder.")
    parser.add_argument("--train-folder",   type=str, default=None,
                        help="Training image directory (when not using --image-folder).")
    parser.add_argument("--val-folder",     type=str, default=None,
                        help="Validation image directory.")
    parser.add_argument("--checkpoint-dir", type=str,
                        default="./checkpoints-quantum-finetuning",
                        help="Directory for fine-tuning checkpoints.")

    # ── Quantum-inspired channel ───────────────────────────────────────
    parser.add_argument("--n-shots", type=int, required=True,
                        help="n_shots used for pretraining (must match the checkpoint). "
                             "For example: 16, 32, or 64.")
    parser.add_argument("--T",       type=int, default=1000,
                        help="Number of diffusion steps (default: 1000).")

    # ── Training ────────────────────────────────────────────────────────
    parser.add_argument("--epochs",           type=int,   default=200,
                        help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size",       type=int,   default=32,
                        help="Batch size per step. With grad_accum=6, "
                             "the effective batch size is batch_size × 6.")
    parser.add_argument("--lr",               type=float, default=1e-5,
                        help="Initial learning rate (default: 1e-5).")
    parser.add_argument("--lr-min",           type=float, default=1e-7,
                        help="Minimum learning rate for CosineAnnealingLR (default: 1e-7).")
    parser.add_argument("--grad-accum-steps", type=int,   default=6,
                        help="Number of gradient-accumulation steps (default: 6).")
    parser.add_argument("--img-size",         type=int,   default=256,
                        help="Image size (e.g. 256x256).")
    parser.add_argument("--num-workers",      type=int,   default=None,
                        help="Number of DataLoader workers.")

    # ── Run control ────────────────────────────────────────────────────
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest fine-tuning checkpoint in --checkpoint-dir.")

    args = parser.parse_args()

    # ── Select the available device ────────────────────────────────────
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {DEVICE}")
    gc.collect()
    torch.cuda.empty_cache()

    # ── Resolve image paths ────────────────────────────────────────────
    if args.image_folder:
        train_paths = find_images(os.path.join(args.image_folder, "train_augmented"))
        val_paths   = find_images(os.path.join(args.image_folder, "val"))
    elif args.train_folder and args.val_folder:
        train_paths = find_images(args.train_folder)
        val_paths   = find_images(args.val_folder)
    else:
        raise ValueError(
            "Provide either --image-folder or both --train-folder and --val-folder."
        )

    if not train_paths:
        raise FileNotFoundError("No training images found.")
    if not val_paths:
        raise FileNotFoundError("No validation images found.")

    print(f"Train: {len(train_paths)} images")
    print(f"Val  : {len(val_paths)} images")
    print(f"Batch size per step: {args.batch_size}  "
          f"| Effective batch size: {args.batch_size * args.grad_accum_steps}")

    n_workers = args.num_workers or max(1, os.cpu_count() // 2)

    # ── Create data loaders ────────────────────────────────────────────
    train_loader = DataLoader(
            ImageDataset(train_paths, args.img_size, allow_corrupt=True),
        batch_size=args.batch_size, shuffle=True,
        pin_memory=True, num_workers=n_workers,
        drop_last=True,   # Avoid singleton batches with BN/GN.
    )
    val_loader = DataLoader(
        ImageDataset(val_paths, args.img_size),
        batch_size=15, shuffle=False,
        pin_memory=True, num_workers=n_workers,
    )

    # ── Initialize the depolarizing channel ────────────────────────────
    # IMPORTANT: n_shots must match the pretrained model.
    diff = DepolarizingDiffusion(T=args.T, n_shots=args.n_shots)
    print(f"\nDepolarizing channel: T={args.T}, n_shots={args.n_shots}")
    print(f"  std prior = 1/√{args.n_shots} = {1/args.n_shots**0.5:.4f}")

    # ── Load pretrained model weights ───────────────────────────────────
    print(f"\nLoading pretrained model: {args.pretrained_checkpoint}")
    model = load_pretrained(
        args.pretrained_checkpoint, DEVICE,
        img_size=args.img_size, timesteps=args.T
    )

    # ── Initialize a fresh optimizer, loss function, and scaler ─────────
    optimizer  = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn    = nn.MSELoss()
    scaler     = torch.amp.GradScaler(device="cuda")

    # ── Learning-rate scheduler: cosine annealing ───────────────────────
    scheduler_lr = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr_min,
    )

    # ── Configuration summary ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  Fine-tuning the quantum-inspired model on the oral cancer dataset")
    print(f"  n_shots        : {args.n_shots}")
    print(f"  LR             : {args.lr:.1e} → {args.lr_min:.1e} (cosine)")
    print(f"  Epochs         : {args.epochs}")
    print(f"  Batch efectivo : {args.batch_size * args.grad_accum_steps}")
    print(f"  Grad accum     : {args.grad_accum_steps}")
    print(f"  Checkpoint dir : {args.checkpoint_dir}")
    print(f"{'='*60}\n")

    # ── Run fine-tuning ────────────────────────────────────────────────
    finetune_model(
        train_loader=train_loader,
        valid_loader=val_loader,
        model=model,
        diff=diff,
        optimizer=optimizer,
        scaler=scaler,
        loss_fn=loss_fn,
        scheduler_lr=scheduler_lr,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        device=DEVICE,
        grad_accum_steps=args.grad_accum_steps,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
