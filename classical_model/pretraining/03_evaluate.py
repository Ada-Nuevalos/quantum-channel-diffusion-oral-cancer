"""Evaluate each classical pretraining checkpoint using FID, KID, and CMMD.

For each checkpoint, generate three independent image sets and compare them
with the real validation and training splits. Save per-split and aggregated
results with fixed seeds for reproducibility. Generation uses a DDIM scheduler
with 50 steps.

Example:
---------------
python 03_evaluate.py \
  --checkpoints-dir ./checkpoints_general_pretraining \
  --dataset-root ../../data/intraoral_general_dataset \
  --output-dir ./results \
  --save-generated-images
"""

import os, csv, gc, re, argparse
from pathlib import Path
from glob import glob

import numpy as np
import torch
import pandas as pd
from PIL import Image
import sys
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.diffusion_utils import resolve_path, load_images_from_dir
from src.classical_generation import generate_from_checkpoint
from src.metrics import (
    compute_cmmd,
    _to_inception_batch,
    get_inception_features,
    compute_fid_from_feats,
    compute_kid_from_feats,
    build_or_load_seeds,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints-dir", default="./checkpoints_general_pretraining")
    parser.add_argument("--dataset-root", default="../../data/intraoral_general_dataset")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--save-generated-images", action="store_true")
    parser.add_argument("--generation-batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=256)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    script_dir = Path.cwd()
    checkpoints_dir = resolve_path(script_dir, args.checkpoints_dir)
    dataset_root = resolve_path(script_dir, args.dataset_root)

    # Load real validation and training images.
    imgs_v = load_images_from_dir(os.path.join(dataset_root, "valid/images"), size=args.img_size)
    imgs_t = load_images_from_dir(os.path.join(dataset_root, "train/images"), size=args.img_size)

    split_size = len(imgs_v)
    total_samples = split_size * 3

    # Create or load seeds for image generation.
    seeds = build_or_load_seeds(
        os.path.join(args.output_dir, "seeds.txt"),
        total_samples
    )

    # Compute real validation and training features once.
    print("Computing real image features...")
    feats_v = get_inception_features(imgs_v)
    feats_t = get_inception_features(imgs_t)

    raw_path = os.path.join(args.output_dir, "raw.csv")
    ckpts = sorted(glob(os.path.join(checkpoints_dir, "*.pth")))

    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ckp","epoch","split",
                         "fid_v","kid_v","cmmd_v",
                         "fid_t","kid_t","cmmd_t"])
        
        # Iterate over checkpoints, generate images, and compute metrics.
        for path in ckpts:
            name = os.path.basename(path)

            print(f"\n>>> {name}")

            ckpt = torch.load(path, map_location="cpu")
            epoch = ckpt.get("epoch")

            # Generate images from the checkpoint.
            imgs_gen = list(generate_from_checkpoint(
                path,
                num_samples=total_samples,
                scheduler_type="ddim",
                num_steps=50,
                batch_size=args.generation_batch_size,
                device=DEVICE,
                seeds=seeds.tolist(),
            ))
            # Compute features for the generated images.
            feats_g = get_inception_features(imgs_gen)

            for i in range(3):
                s,e = i*split_size,(i+1)*split_size # Indices for each generated-image split.
                gf = feats_g[s:e]
                sub_imgs = imgs_gen[s:e]
                # Compute metrics against the validation and training splits.
                fid_v = compute_fid_from_feats(feats_v, gf)
                kid_v = compute_kid_from_feats(feats_v, gf)
                cmmd_v = compute_cmmd(imgs_v, sub_imgs, 64, DEVICE)

                fid_t = compute_fid_from_feats(feats_t, gf)
                kid_t = compute_kid_from_feats(feats_t, gf)
                cmmd_t = compute_cmmd(imgs_t, sub_imgs, 64, DEVICE)

                writer.writerow([name,epoch,i,
                                 fid_v,kid_v,cmmd_v,
                                 fid_t,kid_t,cmmd_t])
                f.flush()

            del imgs_gen, feats_g
            gc.collect()

    df = pd.read_csv(raw_path)
    # Aggregate metric means and standard deviations by checkpoint and epoch.
    cols = ["fid_v","kid_v","cmmd_v","fid_t","kid_t","cmmd_t"]
    agg = df.groupby(["ckp","epoch"])[cols].agg(["mean","std"])
    agg.columns = ["_".join(c) for c in agg.columns]

    agg_path = os.path.join(args.output_dir,"agg.csv")
    agg.reset_index().to_csv(agg_path,index=False)

if __name__ == "__main__":
    main()