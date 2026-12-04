"""Fine-tune the classical model on the oral cancer lesion dataset.

Start from the classical pretrained model. Save checkpoints every five epochs
and loss curves as .npy files for later visualization.

Example:
python 01_train_finetuning.py \
    --image-folder-train ../../data/oral_cancer_splits/train_augmented \
    --image-folder-val ../../data/oral_cancer_splits/val \
    --checkpoint-dir ./checkpoints_classical_finetuning \
    --pretrained-path ../pretraining/classical_pretraining.pth \
    --img-size 256 \
    --batch-size 32 \
    --timesteps 1000 \
    --lr 1e-5 \
    --epochs 200 \
    --grad-accum-steps 6 
"""

import argparse
import gc
import os
from glob import glob
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Resolve the repository root to import local modules.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.diffusion_utils import (  
    build_loader,
    build_noise_scheduler,
    build_unet,
    forward_noise_diffusers,
    resolve_path,
)

# --- Load checkpoints and resume training when available ---
def maybe_load_checkpoint(
    checkpoint_dir: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler_lr,
    device: torch.device,
):
    # Default values when no checkpoint is available.
    start_epoch = 0

    latest_checkpoint = glob(os.path.join(checkpoint_dir, "unet_checkpoint-*.pth"))
    if not latest_checkpoint:
        print("Starting training from epoch 0.")
        return start_epoch, [], []

    # Resume from the latest checkpoint.
    latest_checkpoint.sort(key=os.path.getmtime, reverse=True)
    ckpt_path = latest_checkpoint[0]
    ck = torch.load(ckpt_path, map_location="cpu")

    # Restore the main network.
    model.load_state_dict(ck["model_state_dict"])

    # Restore optimizer state to resume training.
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

    start_epoch = ck["epoch"] + 1
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Resuming from epoch {start_epoch}.")

    # Restore loss histories when available.
    tl_path = os.path.join(checkpoint_dir, "train_losses.npy")
    vl_path = os.path.join(checkpoint_dir, "val_losses.npy")
    try:
        train_losses = np.load(tl_path).tolist()
    except Exception:
        train_losses = []
    try:
        val_losses = np.load(vl_path).tolist()
    except Exception:
        val_losses = []

    return start_epoch, train_losses, val_losses


# --- Training loop ---
def train_model(
    dataloader,
    valid_dataloader,
    model,
    noise_train_scheduler,
    optimizer,
    scaler,
    loss_fn,
    epochs,
    checkpoint_dir,
    device,
    timesteps,
    grad_accum_steps=6,
    scheduler_lr=None,
):
    # Ensure the checkpoint and loss-curve directory exists.
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_epoch, train_losses, val_losses = maybe_load_checkpoint(
        checkpoint_dir,
        model,
        optimizer,
        scaler,
        scheduler_lr,
        device,
    )

    # Enable automatic mixed precision only on GPUs.
    amp_enabled = device.type == "cuda"

    for epoch in range(start_epoch, epochs):
        # ── Training epoch ──────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        with tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}") as pbar:
            for batch_idx, images in enumerate(pbar):
                images = images.to(device, non_blocking=True)
                batch_size = images.shape[0]

                # Sample a random timestep for each image in the batch.
                t_batch = torch.randint(
                    0,
                    timesteps,
                    (batch_size,),
                    dtype=torch.long,
                    device=device,
                )

                # Diffusion forward pass: x_0 -> noisy x_t and target noise.
                noisy_images, noise = forward_noise_diffusers(
                    images,
                    t_batch,
                    noise_train_scheduler,
                )

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    # Predict the added noise and compare it with the sampled noise (MSE).
                    predicted_noise = model(noisy_images, t_batch).sample
                    loss = loss_fn(noise, predicted_noise)

                    # Normalize for gradient accumulation.
                    loss = loss / grad_accum_steps 

                # Backpropagate with GradScaler.
                scaler.scale(loss).backward()

                # Update the optimizer and gradients every grad_accum_steps batches.
                if (batch_idx + 1) % grad_accum_steps == 0:
                    scaler.step(optimizer)
                    scaler.update() 
                    optimizer.zero_grad() 

                total_loss += loss.item() * grad_accum_steps
                pbar.set_postfix(loss=f"{loss.item() * grad_accum_steps:.5f}")

        # Handle a final partial accumulation window.
        if (len(dataloader) % grad_accum_steps) != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        avg_loss = total_loss / len(dataloader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch + 1} - Train Loss: {avg_loss:.5f}")

        # ── Validation at the end of the epoch ──────────────────────────────
        model.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for val_images in valid_dataloader:
                val_images = val_images.to(device, non_blocking=True)
                batch_size = val_images.shape[0]

                # Apply the same noise-corruption process during validation.
                t_batch = torch.randint(
                    0,
                    timesteps,
                    (batch_size,),
                    dtype=torch.long,
                    device=device,
                )
                noisy_val, val_noise = forward_noise_diffusers(
                    val_images,
                    t_batch,
                    noise_train_scheduler,
                )
                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    pred_val_noise = model(noisy_val, t_batch).sample
                    val_loss = loss_fn(val_noise, pred_val_noise)

                val_loss_total += val_loss.item()

        avg_val_loss = val_loss_total / len(valid_dataloader)
        val_losses.append(avg_val_loss)
        print(f"Epoch {epoch + 1} - Val Loss:   {avg_val_loss:.5f}")

        # Update the learning-rate scheduler at the end of the epoch.
        if scheduler_lr:
            scheduler_lr.step()

        # Save a checkpoint every five epochs and at the final epoch.
        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            ckpt_path = os.path.join(checkpoint_dir, f"unet_checkpoint-{epoch + 1}.pth")
            state_to_save = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "loss": avg_loss,
                "val_loss": avg_val_loss,
            }
            if scheduler_lr:
                state_to_save["scheduler_lr_state_dict"] = scheduler_lr.state_dict()

            torch.save(state_to_save, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")
            np.save(
                os.path.join(checkpoint_dir, "train_losses.npy"),
                np.array(train_losses),
            )
            np.save(
                os.path.join(checkpoint_dir, "val_losses.npy"),
                np.array(val_losses),
            )

        torch.cuda.empty_cache()



def main():
    # Command-line arguments for training configuration.
    parser = argparse.ArgumentParser(
        description="Fine-tune the classical model on the oral cancer domain."
    )
    parser.add_argument(
        "--image-folder-train",
        type=str,
        default="../../data/oral_cancer_splits/train_augmented",
    )
    parser.add_argument(
        "--image-folder-val",
        type=str,
        default="../../data/oral_cancer_splits/valid",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints_classical_finetuning",
    )
    parser.add_argument(
        "--pretrained-path",
        type=str,
        default="../pretraining/classical_pretraining.pth",
    )
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--grad-accum-steps", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--train-pattern", type=str, default="*.*")
    parser.add_argument("--val-pattern", type=str, default="*.*")
    args = parser.parse_args()

    # Select the available device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    gc.collect()
    torch.cuda.empty_cache()

    script_dir = Path(__file__).resolve().parent
    image_folder_train = resolve_path(script_dir, args.image_folder_train)
    image_folder_val = resolve_path(script_dir, args.image_folder_val)
    checkpoint_dir = resolve_path(script_dir, args.checkpoint_dir)
    pretrained_path = resolve_path(script_dir, args.pretrained_path)

    # Use half of the available CPU cores for data loading by default.
    n_workers = args.num_workers or max(1, (os.cpu_count() or 2) // 2)

    train_loader, _ = build_loader(
        image_folder_train,
        args.img_size,
        args.batch_size,
        n_workers,
        pattern=args.train_pattern,
        shuffle=True,
        required=True,
    )
    valid_loader, _ = build_loader(
        image_folder_val,
        args.img_size,
        args.batch_size,
        n_workers,
        pattern=args.val_pattern,
        shuffle=False,
        required=True,
    )

    # Build the main network.
    model = build_unet(args.img_size, args.channels, args.timesteps)
    model.enable_gradient_checkpointing()
    model.to(device)

    # Load pretrained weights.
    print(f"Loading pretrained weights from: {pretrained_path}")
    if os.path.exists(pretrained_path):
        checkpoint_pretrained = torch.load(pretrained_path, map_location="cpu")
        model.load_state_dict(checkpoint_pretrained["model_state_dict"])
        print("Pretrained weights loaded successfully.")
    else:
        raise FileNotFoundError(
            f"Pretrained model not found: {pretrained_path}"
        )

    # Scheduler for the forward noise process.
    noise_train_scheduler = build_noise_scheduler(args.timesteps)

    # Configure optimization.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    scaler = torch.amp.GradScaler(device="cuda", enabled=(device.type == "cuda"))

    # Learning-rate scheduler.
    scheduler_lr = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-7,
    )

    # Fine-tune the model with checkpoints and validation.
    train_model(
        dataloader=train_loader,
        valid_dataloader=valid_loader,
        model=model,
        noise_train_scheduler=noise_train_scheduler,
        optimizer=optimizer,
        scaler=scaler,
        loss_fn=loss_fn,
        epochs=args.epochs,
        checkpoint_dir=checkpoint_dir,
        device=device,
        timesteps=args.timesteps,
        grad_accum_steps=args.grad_accum_steps,
        scheduler_lr=scheduler_lr,
    )


if __name__ == "__main__":
    main()
