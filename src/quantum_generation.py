"""
Module for generating images with the project's quantum-inspired model.

Provides two generation algorithms:
- Algorithm 1: noise reintroduction.
- Algorithm 2: corrected sampling (improved sampling).

Example command for generating images from a saved checkpoint. Select
algorithm 1 or 2 and specify delta_t and t_stop:
  python quantum_generation.py \
      --checkpoint-path ./checkpoint.pth \
      --save-dir ./samples \
      --algorithm 1 \ 
      --delta-t 20 \
      --t-stop 800 \
      --num-samples 16
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.depolarizing_diffusion import DepolarizingDiffusion
from src.diffusion_utils import build_unet, resolve_path


def load_model(checkpoint_path, device, img_size=256, timesteps=1000):
    """Load the U-Net from a quantum-inspired checkpoint and prepare it for inference.
    """
    ck = torch.load(checkpoint_path, map_location=device)
    model = build_unet(img_size=img_size, timesteps=timesteps)

    ck_meta = {}
    if isinstance(ck, dict) and "model_state_dict" in ck:
        state_dict = ck["model_state_dict"]
        epoch = ck.get("epoch", -1) + 1
        val_loss = ck.get("best_val_loss", float("nan"))
        n_shots_ck = ck.get("n_shots", "?")
        T_ck = ck.get("T", "?")
        print(
            f"Checkpoint — epoch {epoch} | n_shots: {n_shots_ck}"
        )
        ck_meta = {
            "n_shots": n_shots_ck,
            "T": T_ck,
        }
    else:
        state_dict = ck

    model.load_state_dict(state_dict)

    if hasattr(model, "disable_gradient_checkpointing"):
        model.disable_gradient_checkpointing()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model.to(device), ck_meta



# --- Algorithm 1: noise reintroduction ---
def generate_samples(model, diff, num_samples, delta_t, t_stop,
                     batch_size=4, device="cpu", img_size=256, channels=3,
                     seed=None):
    """Algorithm 1: noise reintroduction (generate.py).

    Generate images from the prior distribution and reintroduce noise at each
    step while moving backward from t=T to t=0. Stop at t_stop and return
    x0_hat directly without further degradation.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    model.eval()

    if delta_t < 1:
        raise ValueError("delta_t must be >= 1.")

    # Build the decreasing timestep sequence: T, T-delta_t, ..., 0.
    t_seq = list(range(diff.T, 0, -delta_t))
    if not t_seq or t_seq[-1] != 0:
        t_seq.append(0)

    # print(f"\nGenerating {num_samples} images (noise reintroduction / pure forward process)")
    # print(f"  delta_t: {delta_t} | t_stop: {t_stop} | n_shots: {diff.n_shots}")
    # print(f"  Range: t={t_seq[0]} -> t={t_seq[-1]}")
    # print(f"  Actual delta_t: {t_seq[0] - t_seq[1] if len(t_seq) > 1 else delta_t}")
    if seed is not None:
        print(f"  Seed    : {seed}")

    all_images = []
    num_batches = (num_samples + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="Batches"):
        current_bs = min(batch_size, num_samples - batch_idx * batch_size)
        x_t = diff.sample_prior_torch(
            (current_bs, channels, img_size, img_size),
            device=device
        )

        with torch.no_grad():
            for i, t in enumerate(t_seq):
                t_tensor = torch.full(
                    (current_bs,), t, dtype=torch.long, device=device
                )

                if device.type == "cuda":
                    # Predict x0_hat.
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        x0_hat = model(x_t, t_tensor).sample.float()
                else:
                    x0_hat = model(x_t, t_tensor).sample

                # U-Net prediction: x_t → x̂₀.
                # x0_hat estimates the clean image at the current timestep.

                # Return x0_hat without further degradation once the stopping
                # timestep is reached.
                if t <= t_stop or i + 1 >= len(t_seq):
                    x_t = x0_hat.clone()
                    break

                # Reintroduce noise at the next timestep in the sequence.
                t_next = t_seq[i + 1]
                x_t = diff.forward_torch(x0_hat, t_next)

        images_np = x_t.cpu().numpy()
        images_np = ((images_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        images_np = np.transpose(images_np, (0, 2, 3, 1))

        all_images.extend(images_np)

        del x_t, x0_hat
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return all_images

# --- Algorithm 2 helper: compute expected degradation ---
def degrade_mean_torch(x0, t, diff):
    """Compute the deterministic expected degradation E[D(x0, t)] for algorithm 2."""
    if isinstance(t, torch.Tensor):
        t_vec = t
    else:
        t_vec = torch.full(
            (x0.shape[0],),
            int(t),
            dtype=torch.long,
            device=x0.device,
        )

    pixels = torch.round((x0 + 1.0) * 127.5).clamp(0.0, 255.0)
    theta = np.pi * pixels / 255.0

    gamma_np = diff.gamma_bar(t_vec.detach().cpu().numpy())
    gamma = torch.from_numpy(np.asarray(gamma_np, dtype=np.float32)).to(x0.device)
    gamma = gamma.view(-1, 1, 1, 1)
    # Deterministic expected degradation: E[D(x0, t)] = -gamma * cos(theta).
    return (-gamma * torch.cos(theta)).clamp(-1.0, 1.0)

# --- Algorithm 2: corrected sampling / improved sampling ---
def generate_samples_improved(model, diff, num_samples, delta_t, t_stop,
                              batch_size=4, device="cpu", img_size=256,
                              channels=3, seed=None,
                              degrade_mode="mean"):
    """Algorithm 2: corrected sampling / improved sampling.

    At each step, degrade x0_hat and adjust the current image to follow the
    diffusion trajectory instead of simply reintroducing noise.
    """
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    model.eval()

    if delta_t < 1:
        raise ValueError("delta_t must be >= 1.")

    # Build the decreasing timestep sequence: T, T-delta_t, ..., 0.
    t_seq = list(range(diff.T, 0, -delta_t))
    if not t_seq or t_seq[-1] != 0:
        t_seq.append(0)

    # print(f"\nGenerating {num_samples} images (improved sampling / cold diffusion)")
    # print(f"  delta_t: {delta_t} | t_stop: {t_stop} | n_shots: {diff.n_shots}")
    # print(f"  Range: t={t_seq[0]} -> t={t_seq[-1]}")
    # print(f"  Actual delta_t: {t_seq[0] - t_seq[1] if len(t_seq) > 1 else delta_t}")
    # print(f"  Degradation mode: {degrade_mode}")
    if seed is not None:
        print(f"  Seed    : {seed}")

    all_images = []
    num_batches = (num_samples + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="Batches"):
        current_bs = min(batch_size, num_samples - batch_idx * batch_size)
        x_t = diff.sample_prior_torch(
            (current_bs, channels, img_size, img_size),
            device=device,
        )

        with torch.no_grad():
            for i, t in enumerate(t_seq):
                t_tensor = torch.full((current_bs,), t, dtype=torch.long, device=device)

                if device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        x0_hat = model(x_t, t_tensor).sample.float()
                else:
                    x0_hat = model(x_t, t_tensor).sample

                # U-Net prediction: x_t → x̂₀.
                x0_hat = x0_hat.clamp(-1.0, 1.0)

                # Return the clean prediction once the stopping timestep is reached.
                if t <= t_stop or i + 1 >= len(t_seq):
                    x_t = x0_hat.clone()
                    break

                t_next = t_seq[i + 1]
                # Compute degradation at t and t_next to correct the sampling step.
                if degrade_mode == "stochastic":
                    d_t = diff.forward_torch(x0_hat, t)
                    d_t_next = diff.forward_torch(x0_hat, t_next)
                else:
                    d_t = degrade_mean_torch(x0_hat, t, diff)
                    d_t_next = degrade_mean_torch(x0_hat, t_next, diff)

                # Improved sampling:
                # x_{t_next} = x_t - D(x0_hat, t) + D(x0_hat, t_next)
                x_t = (x_t - d_t + d_t_next).clamp(-1.0, 1.0)

        images_np = x_t.cpu().numpy()
        images_np = ((images_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        images_np = np.transpose(images_np, (0, 2, 3, 1))

        all_images.extend(images_np)

        del x_t, x0_hat
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return all_images


def save_images(images, save_dir, prefix="sample"):
    """Save generated images as PNG files."""
    os.makedirs(save_dir, exist_ok=True)
    # print(f"\nSaving {len(images)} images to {save_dir}...")
    for idx, img_array in enumerate(images):
        filepath = os.path.join(save_dir, f"{prefix}_{idx:05d}.png")
        Image.fromarray(img_array, mode="RGB").save(filepath)
    print(f"Images saved to: {save_dir}")


def generate_images(
    checkpoint_path: str,
    save_dir: str,
    algorithm: int = 1,
    delta_t: int = 100,
    t_stop: int = 800,
    num_samples: int = 16,
    batch_size: int = 4,
    n_shots: int = 16,
    img_size: int = 256,
    timesteps: int = 1000,
    prefix: str = 'sample',
    seed: int | None = None,
    device: str | torch.device | None = None,
) -> list:
    """Run the selected algorithm and save the generated images."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    working_dir = Path.cwd()
    checkpoint_path = resolve_path(working_dir, checkpoint_path)
    save_dir = resolve_path(working_dir, save_dir)

    model, metadata = load_model(checkpoint_path, device, img_size=img_size, timesteps=timesteps)
    diff = DepolarizingDiffusion(T=timesteps, n_shots=n_shots)

    if algorithm == 1:
        images = generate_samples(
            model=model,
            diff=diff,
            num_samples=num_samples,
            delta_t=delta_t,
            t_stop=t_stop,
            batch_size=batch_size,
            device=device,
            img_size=img_size,
            channels=3,
            seed=seed,
        )
    elif algorithm == 2:
        images = generate_samples_improved(
            model=model,
            diff=diff,
            num_samples=num_samples,
            delta_t=delta_t,
            t_stop=t_stop,
            batch_size=batch_size,
            device=device,
            img_size=img_size,
            channels=3,
            seed=seed,
            degrade_mode='mean',
        )
    else:
        raise ValueError("algorithm must be 1 or 2.")

    save_images(images, save_dir, prefix=prefix)
    return images


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate images with the quantum-inspired model using algorithm 1 or 2."
    )
    parser.add_argument("--checkpoint-path", required=True, help="Path to the model .pth checkpoint.")
    parser.add_argument("--save-dir", required=True, help="Directory for generated images.")
    parser.add_argument("--algorithm", type=int, choices=[1, 2], default=1, help="1: noise reintroduction; 2: corrected sampling.")
    parser.add_argument("--delta-t", type=int, default=100, help="Timestep interval.")
    parser.add_argument("--t-stop", type=int, default=800, help="Stopping timestep for direct x0_hat output.")
    parser.add_argument("--num-samples", type=int, default=16, help="Number of images to generate.")
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size.")
    parser.add_argument("--n-shots", type=int, default=16, help="Number of measurement shots.")
    parser.add_argument("--img-size", type=int, default=256, help="Image size.")
    parser.add_argument("--timesteps", type=int, default=1000, help="Number of model timesteps.")
    parser.add_argument("--prefix", type=str, default="sample", help="Prefix for output filenames.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible generation.")
    parser.add_argument("--device", type=str, default=None, help="Device: cuda or cpu.")
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    images = generate_images(
        checkpoint_path=args.checkpoint_path,
        save_dir=args.save_dir,
        algorithm=args.algorithm,
        delta_t=args.delta_t,
        t_stop=args.t_stop,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        n_shots=args.n_shots,
        img_size=args.img_size,
        timesteps=args.timesteps,
        prefix=args.prefix,
        seed=args.seed,
        device=args.device,
    )
    print(f"Generated {len(images)} images in {args.save_dir}")
