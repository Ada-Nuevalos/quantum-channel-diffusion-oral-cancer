"""Metrics for evaluating image quality in diffusion models.
Includes FID and KID using Inception embeddings, and CMMD using CLIP embeddings.

References and implementation sources:

- FID (Fréchet Inception Distance):
  Implemented using the standard formulation based on Inception-v3 embedding
  means and covariances:
  - https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html
  - https://github.com/mseitzer/pytorch-fid

- KID (Kernel Inception Distance):
  Based on Maximum Mean Discrepancy (MMD) over Inception embeddings:
  - https://lightning.ai/docs/torchmetrics/stable/image/kernel_inception_distance.html
  - https://www.codegenes.net/blog/kernel-inception-distance-pytorch/

- CMMD (CLIP Maximum Mean Discrepancy):
  Inspired by:
  “Rethinking FID: Towards a Better Evaluation Metric for Image Generation”
  https://arxiv.org/abs/2401.09603
  and the implementation:
  https://github.com/arrrr2/clip-mmd

"""
import numpy as np
import torch
import torch.nn.functional as F
import os
import csv

from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

_CMMD_CLIP_MODEL = None
_CMMD_CLIP_DEVICE = None


def _to_inception_batch(images_batch, device):
    """Convert a list of HWC uint8 images to a torch tensor suitable for Inception."""
    arr = np.stack(images_batch, axis=0)
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    t = F.interpolate(t, size=(299, 299), mode="bilinear", align_corners=False)
    return (t * 255.0).clamp(0, 255).to(torch.uint8).to(device)


def get_inception_features(images, batch_size=64, device=None):
    """Extract Inception features (2048-d) for a list of HWC uint8 images."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    feats = []

    for i in range(0, len(images), batch_size):
        batch = _to_inception_batch(images[i:i + batch_size], device)
        with torch.no_grad():
            feats.append(model.inception(batch))

    return torch.cat(feats, dim=0)


def compute_fid_from_feats(real_feats, gen_feats):
    """Compute FID from Inception embeddings."""
    mu1 = real_feats.mean(0)
    mu2 = gen_feats.mean(0)

    sigma1 = torch.cov(real_feats.T)
    sigma2 = torch.cov(gen_feats.T)

    covmean = torch.linalg.sqrtm((sigma1 @ sigma2).cpu()).real.to(real_feats.device)
    diff = mu1 - mu2
    return float(diff.dot(diff) + torch.trace(sigma1 + sigma2 - 2 * covmean))


def compute_kid_from_feats(real_feats, gen_feats, device=None):
    """Compute KID from Inception embeddings."""
    if device is None:
        device = real_feats.device if hasattr(real_feats, 'device') else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kid_m = KernelInceptionDistance(subset_size=min(len(real_feats), len(gen_feats))).to(device)
    kid_m.update(real_feats.to(device), real=True)
    kid_m.update(gen_feats.to(device), real=False)
    mean, _ = kid_m.compute()
    return float(mean.item())


def compute_fid_kid(real_images, gen_images, kid_subset=100,
                    batch_size=64, device=None):
    """Compute FID and KID between lists/arrays of images (HWC uint8 / 0..255).

    real_images and gen_images should be lists of numpy arrays (H,W,C) uint8.
    Returns: fid, kid_mean, kid_std
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kid_ss = min(kid_subset, len(real_images), len(gen_images))
    fid_m = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid_m = KernelInceptionDistance(subset_size=kid_ss).to(device)

    for i in range(0, len(real_images), batch_size):
        batch = real_images[i:i + batch_size]
        t = _to_inception_batch(batch, device)
        fid_m.update(t, real=True)
        kid_m.update(t, real=True)

    for i in range(0, len(gen_images), batch_size):
        batch = gen_images[i:i + batch_size]
        t = _to_inception_batch(batch, device)
        fid_m.update(t, real=False)
        kid_m.update(t, real=False)

    fid_val = float(fid_m.compute().item())
    kid_mean, kid_std = kid_m.compute()
    return fid_val, float(kid_mean.item()), float(kid_std.item())


def compute_cmmd(real_images, gen_images, batch_size=64, device=None, sigma=10.0):
    """Compute CMMD using CLIP image embeddings. Returns MMD^2 estimate (float).

    If open_clip is not available, returns nan.
    """
    try:
        import open_clip
    except Exception:
        return float("nan")

    global _CMMD_CLIP_MODEL, _CMMD_CLIP_DEVICE
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _CMMD_CLIP_MODEL is None or _CMMD_CLIP_DEVICE != str(device):
        model_clip, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        _CMMD_CLIP_MODEL = model_clip.to(device).eval()
        _CMMD_CLIP_DEVICE = str(device)

    from torchvision import transforms
    transform_clip = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275,  0.40821073],
                             std= [0.26862954, 0.26130258, 0.27577711])
    ])

    def get_embeddings(images):
        feats = []
        for i in range(0, len(images), batch_size):
            imgs = images[i:i+batch_size]
            t = torch.stack([transform_clip(img) for img in imgs]).to(device)
            ctx = torch.amp.autocast(device_type="cuda") if device.type == "cuda" else torch.no_grad()
            with torch.no_grad(), ctx:
                f = torch.nn.functional.normalize(_CMMD_CLIP_MODEL.encode_image(t), dim=-1)
            feats.append(f.float())
        return torch.cat(feats, dim=0)

    emb_r = get_embeddings(real_images)
    emb_g = get_embeddings(gen_images)

    def rbf_chunked(X, Y, sigma=sigma, chunk=256):
        gamma = 1.0 / (2.0 * sigma ** 2)
        total = torch.tensor(0.0, device=X.device)
        for i in range(0, X.size(0), chunk):
            Xi  = X[i:i+chunk]
            Xi2 = (Xi * Xi).sum(dim=1, keepdim=True)
            for j in range(0, Y.size(0), chunk):
                Yj  = Y[j:j+chunk]
                Yj2 = (Yj * Yj).sum(dim=1).unsqueeze(0)
                dist2 = (Xi2 + Yj2 - 2.0 * (Xi @ Yj.T)).clamp_min_(0.0)
                total += torch.exp(-gamma * dist2).sum()
        return total

    n, m = len(emb_r), len(emb_g)
    if n < 2 or m < 2:
        return float("nan")

    k_rr = rbf_chunked(emb_r, emb_r)
    k_gg = rbf_chunked(emb_g, emb_g)
    k_rg = rbf_chunked(emb_r, emb_g)
    mmd2 = (k_rr - n) / (n * (n - 1)) + (k_gg - m) / (m * (m - 1)) - 2.0 * (k_rg / (n * m))

    del emb_r, emb_g
    torch.cuda.empty_cache()
    return float(mmd2.item())



def append_dicts_to_csv(path, rows, fields):
    """Append a list of dictionaries to a CSV file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)

    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def build_or_load_seeds(path, num_samples=1000, base_seed=59):
    """Create or load a list of seeds for image generation."""
    if os.path.exists(path):
        seeds = np.atleast_1d(np.loadtxt(path, dtype=np.int64))
        if len(seeds) == num_samples:
            return seeds

    rng = np.random.default_rng(base_seed)
    seeds = rng.integers(0, np.iinfo(np.int64).max, size=num_samples, dtype=np.int64)
    np.savetxt(path, seeds, fmt="%d")
    return seeds
