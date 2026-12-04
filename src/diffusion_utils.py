"""
Shared utilities for classical and quantum-inspired diffusion models.

This module provides utilities for:
- Building the U-Net architecture
- Managing datasets and data loaders
- The classical diffusion forward pass
- Resolving paths and finding images
- Loading images from directories
"""

import os
from glob import glob
import cv2
import numpy as np
import torch
from diffusers import DDPMScheduler, UNet2DModel
from torch.utils.data import DataLoader, Dataset
from PIL import Image


# ================================================================
# NETWORK ARCHITECTURE
# ================================================================

def build_unet(img_size: int, channels: int = 3, timesteps: int = 1000) -> UNet2DModel:
    """
    Build the U-Net architecture for diffusion-based image generation.
    
    Architecture:
    - Input image and timestep embedding are processed by a U-Net.
    - Blocks: DownBlock2D, AttnDownBlock2D, UpBlock2D, AttnUpBlock2D.
    - Channels: (32, 64, 128, 256), with attention head dimension 8.
    """
    return UNet2DModel(
        sample_size=img_size,
        in_channels=channels,
        out_channels=channels,
        layers_per_block=2,
        act_fn="silu",
        attention_head_dim=8,
        block_out_channels=(32, 64, 128, 256),
        down_block_types=(
            "DownBlock2D",
            "DownBlock2D",
            "AttnDownBlock2D",
            "AttnDownBlock2D",
        ),
        up_block_types=(
            "AttnUpBlock2D",
            "AttnUpBlock2D",
            "UpBlock2D",
            "UpBlock2D",
        ),
        num_train_timesteps=timesteps,
        time_embedding_type="positional",
        norm_num_groups=8,
    )


def build_noise_scheduler(timesteps: int) -> DDPMScheduler:
    """
    Create the Gaussian noise scheduler for the classical model.
    
    Uses a linear variance schedule to add Gaussian noise during the forward pass.
    Configuration:
    - Prediction target: noise (epsilon)
    - Schedule: linear from β₀=0.0001 to β_T=0.02
    - Number of steps: timesteps (1000)
    """
    return DDPMScheduler(
        num_train_timesteps=timesteps,
        prediction_type="epsilon",
        beta_schedule="linear",
        beta_start=0.0001,
        beta_end=0.02,
    )


class ImageDataset(Dataset):
    """
    Dataset for loading and processing images.
    
    Processing:
    - Read images with OpenCV (BGR).
    - Convert to RGB.
    - Resize to the requested dimensions.
    - Normalize to [-1, 1].
    """

    def __init__(self, image_paths, size=256, allow_corrupt=False):
        self.image_paths = image_paths
        self.size = size
        self.allow_corrupt = allow_corrupt

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        if image is None:
            if self.allow_corrupt:
                return torch.zeros(3, self.size, self.size, dtype=torch.float32)
            raise FileNotFoundError(f"Could not read image: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.size, self.size))
        image = np.array(image).astype(np.float32)
        image = torch.tensor(image).permute(2, 0, 1)
        image = image / 127.5 - 1.0
        return image


def forward_noise_diffusers(x_0, t, noise_train_scheduler):
    """
    Classical (Gaussian) diffusion forward pass.
    
    Generate a corrupted image: x_t = √ᾱₜ·x₀ + √(1-ᾱₜ)·ε,
    where ε ~ N(0, I) and ᾱₜ = ∏(1-βᵢ) follows the schedule.
    """
    noise = torch.randn_like(x_0)
    noisy_image = noise_train_scheduler.add_noise(x_0, noise, t)
    return noisy_image, noise




def collect_image_paths(image_folder: str, pattern: str):
    """
    Collect image paths matching the glob pattern.
    """
    return sorted(glob(os.path.join(image_folder, pattern)))


def find_images(folder: str, exts=None):
    """
    Find image files with common extensions in a directory.
    """
    if exts is None:
        exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    paths = []
    for ext in exts:
        paths.extend(glob(os.path.join(folder, ext)))
    return sorted(set(paths))


def build_loader(
    image_folder: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
    pattern: str = "*.*",
    shuffle: bool = False,
    required: bool = True,
):
    """
    Build a data loader for diffusion images.
    """
    image_paths = collect_image_paths(image_folder, pattern)

    if required and not image_paths:
        raise FileNotFoundError(
            f"No images found in {os.path.join(image_folder, pattern)}"
        )
    # DataLoader efficiently loads data in batches.
    loader = DataLoader(
        ImageDataset(image_paths, img_size),
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=True,
        num_workers=num_workers,
    )
    return loader, image_paths


def build_split_loaders(
    image_folder: str,
    img_size: int,
    batch_size: int,
    num_workers: int,
    train_subdir: str = "train/images",
    valid_subdir: str = "valid/images",
    test_subdir: str = "test/images",
    pattern: str = "*.jpg",
):
    """
    Build data loaders for the training, validation, and test splits.
    """
    train_loader, train_images_path = build_loader(
        os.path.join(image_folder, train_subdir),
        img_size,
        batch_size,
        num_workers,
        pattern=pattern,
        shuffle=True,
        required=True,
    )
    valid_loader, valid_images_path = build_loader(
        os.path.join(image_folder, valid_subdir),
        img_size,
        batch_size,
        num_workers,
        pattern=pattern,
        shuffle=False,
        required=True,
    )
    test_images_path = collect_image_paths(
        os.path.join(image_folder, test_subdir),
        pattern,
    )

    print(f"Training images:   {len(train_images_path)}")
    print(f"Validation images: {len(valid_images_path)}")
    print(f"Test images:       {len(test_images_path)}")

    if not test_images_path:
        print(
            f"Warning: no test images found in "
            f"{os.path.join(image_folder, test_subdir, pattern)}"
        )

    return (
        train_loader,
        valid_loader,
        train_images_path,
        valid_images_path,
        test_images_path,
    )


def resolve_path(base_dir, path_value: str):
    """
    Resolve a relative path, or return it unchanged if it is absolute.
    """
    path_value = str(path_value)
    if os.path.isabs(path_value):
        return path_value
    return os.path.normpath(os.path.join(base_dir, path_value))


def load_images_from_dir(folder, size=256):
    """
    Load images from a directory, convert them to RGB, resize them,
    and return them as NumPy arrays.
    """

    paths = []
    for ext in ["*.png", "*.jpg", "*.jpeg", "*.JPG", "*.JPEG"]:
        paths.extend(glob(os.path.join(folder, ext)))

    paths = sorted(paths) 

    images = []
    for p in paths:
        img = Image.open(p).convert("RGB").resize((size, size))
        images.append(np.array(img))

    return images