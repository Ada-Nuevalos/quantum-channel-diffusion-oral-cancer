"""
Generate images using a trained classical diffusion model.

This module loads a saved U-Net checkpoint, builds a DDPM or DDIM inference
scheduler, and generates images from pure noise. The number of images, image
size, scheduler, and number of inference steps can be configured.

Main functions:
- load_unet_from_checkpoint: reconstruct the U-Net from a checkpoint.
- build_inference_scheduler: create a DDPM or DDIM inference scheduler.
- generate_from_checkpoint: generate images and optionally save them to disk.

Run this module as a command-line script by providing the required arguments.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler

from src.diffusion_utils import build_noise_scheduler, build_unet

# --- Load a U-Net from a checkpoint ---
def load_unet_from_checkpoint(
    checkpoint_path: str,
    img_size: int = 256,
    channels: int = 3,
    timesteps: int = 1000,
    device: torch.device | str | None = None,
) -> torch.nn.Module:
    """Build the U-Net architecture and restore its weights from a checkpoint.

    The checkpoint may be a dictionary containing the "model_state_dict" key
    or a state dictionary directly.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    unet_model = build_unet(img_size, channels, timesteps)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    unet_model.load_state_dict(state_dict, strict=False)
    unet_model.to(device)
    unet_model.eval()
    return unet_model

# --- Build the DDPM or DDIM inference scheduler ---
def build_inference_scheduler(
    scheduler_type: str,
    timesteps: int,
    device: torch.device,
) -> DDPMScheduler | DDIMScheduler:
    scheduler_type = scheduler_type.lower()
    noise_scheduler = build_noise_scheduler(timesteps)
    if scheduler_type == "ddpm":
        infer_scheduler = DDPMScheduler.from_config(noise_scheduler.config)
    elif scheduler_type == "ddim":
        infer_scheduler = DDIMScheduler.from_config(noise_scheduler.config)
    else:
        raise ValueError("scheduler_type must be 'ddpm' or 'ddim'")
    infer_scheduler.set_timesteps(timesteps, device=device)
    return infer_scheduler


def denormalize_images(images: torch.Tensor) -> np.ndarray:
    """Convert a batch of images from [-1, 1] tensors to uint8 RGB.

    Returns a NumPy array with shape (batch, height, width, channels).
    """
    images = images.clamp(-1.0, 1.0)
    images = ((images + 1.0) * 127.5).round().to(torch.uint8)
    images = images.permute(0, 2, 3, 1).cpu().numpy()
    return images

# --- Generate images from a checkpoint using the selected scheduler ---
def generate_from_checkpoint(
    checkpoint_path: str,
    num_samples: int = 8, 
    scheduler_type: str = "ddpm",
    num_steps: int = 50,
    save_dir: str | None = None,
    img_size: int = 256,
    channels: int = 3,
    timesteps: int = 1000,
    batch_size: int = 4,
    device: torch.device | str | None = None,
    seeds: list | None = None,
) -> np.ndarray:
    """Generate images from noise using a trained classical checkpoint.

    The reverse scheduler iterates over timesteps and applies the U-Net at each
    step to refine pure noise into a final sample.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    unet_model = load_unet_from_checkpoint(
        checkpoint_path,
        img_size=img_size,
        channels=channels,
        timesteps=timesteps,
        device=device,
    )
    # Build the requested DDPM or DDIM inference scheduler.
    scheduler = build_inference_scheduler(scheduler_type, timesteps, device)
    # Set the number of inference timesteps.
    scheduler.set_timesteps(num_steps, device=device)

    images = []
    samples_remaining = num_samples
    generated_count = 0

    while samples_remaining > 0:
        current_batch = min(batch_size, samples_remaining)
        # Generate deterministic noise per seed when seeds are provided.
        if seeds is not None:
            if len(seeds) < num_samples:
                raise ValueError("The 'seeds' list must contain at least 'num_samples' elements.")
            batch_seeds = seeds[generated_count:generated_count + current_batch]
            parts = []
            for s in batch_seeds:
                gen = torch.Generator(device=device).manual_seed(int(s))
                parts.append(torch.randn((1, channels, img_size, img_size), generator=gen, device=device))
            x = torch.cat(parts, dim=0)
        else:
            x = torch.randn(current_batch, channels, img_size, img_size, device=device)

        with torch.no_grad():
            # ── Iterate over scheduler timesteps to generate images ──
            # Start at t = 1000 and end at t = 0, refining the image at each step.
            for t in scheduler.timesteps:
                t_tensor = torch.full((current_batch,), t, device=device, dtype=torch.long)
                # Use mixed precision when a GPU is available.
                with torch.autocast(device_type=device.type, dtype=torch.float16 if device.type == "cuda" else torch.float32):
                    model_output = unet_model(x, t_tensor).sample # Get the model prediction for this step.
                x = scheduler.step(model_output, t, x).prev_sample # Get the refined, less noisy image for the next step.

        images.append(x.cpu())
        samples_remaining -= current_batch
        generated_count += current_batch

    final_images = torch.cat(images, dim=0)
    numpy_images = denormalize_images(final_images)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for idx, img in enumerate(numpy_images):
            output_path = os.path.join(save_dir, f"generated_{scheduler_type}_{num_steps}_step_{idx:03d}.png")
            from PIL import Image

            Image.fromarray(img).save(output_path)

    return numpy_images


def parse_args():
    parser = argparse.ArgumentParser(description="Generate images with a trained classical model.")
    parser.add_argument("--checkpoint-path", required=True, help="Path to the model .pth checkpoint.")
    parser.add_argument("--save-dir", required=True, help="Directory for generated images.")
    parser.add_argument("--num-samples", type=int, default=8, help="Number of images to generate.")
    parser.add_argument("--scheduler", choices=["ddpm", "ddim"], default="ddpm", help="Generation scheduler.")
    parser.add_argument("--steps", type=int, default=50, help="Number of inference steps.")
    parser.add_argument("--img-size", type=int, default=256, help="Output image size.")
    parser.add_argument("--timesteps", type=int, default=1000, help="Number of timesteps used to train the scheduler.")
    parser.add_argument("--batch-size", type=int, default=4, help="Generation batch size.")
    parser.add_argument("--device", default=None, help="Device to use (cuda or cpu).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generated = generate_from_checkpoint(
        args.checkpoint_path,
        num_samples=args.num_samples,
        scheduler_type=args.scheduler,
        num_steps=args.steps,
        save_dir=args.save_dir,
        img_size=args.img_size,
        channels=3,
        timesteps=args.timesteps,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"Generated {len(generated)} images in {args.save_dir}")
