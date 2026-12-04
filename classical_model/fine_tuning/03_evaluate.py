"""Evaluate each classical fine-tuning checkpoint using FID, KID, and CMMD.

For each checkpoint, generate 1,000 images and estimate metrics using
bootstrap samples without replacement against the real validation and training
splits. Seeds are fixed for reproducibility. Generation uses a DDIM scheduler
with 200 steps.

Example:
---------------
python 03_evaluate.py \
  --ckp-dir ./checkpoints_classical_finetuning \
  --train-dir ../../data/oral_cancer_splits/train \
  --val-dir ../../data/oral_cancer_splits/valid \
  --output-dir ./finetuning_stability_results \
  --num-gen 1000 \
  --num-boot 50 \
  --gen-steps 200
"""

import os
import argparse
import time
import numpy as np
import torch
import pandas as pd
import csv
from glob import glob
from PIL import Image
from tqdm import tqdm
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.metrics import (
    _to_inception_batch,
    compute_cmmd,
    get_inception_features,
    compute_fid_from_feats,
    compute_kid_from_feats,
    append_dicts_to_csv,
    build_or_load_seeds,
)
from src.classical_generation import generate_from_checkpoint
from src.diffusion_utils import load_images_from_dir

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RAW_FIELDS = ["epoch","split","boot_idx","fid","kid","cmmd"]
SUMMARY_FIELDS = ["epoch","split","fid_mean","fid_std","kid_mean","kid_std","cmmd_mean","cmmd_std"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckp-dir", default="./checkpoints_classical_finetuning")
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--val-dir", required=True)
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--num-gen", type=int, default=1000)
    parser.add_argument("--num-boot", type=int, default=50)
    parser.add_argument("--gen-steps", type=int, default=200)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)


    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- REAL DATA ----
    real_train = load_images_from_dir(args.train_dir, args.img_size)
    real_val = load_images_from_dir(args.val_dir, args.img_size)
    real_all = real_train + real_val

    splits = {
        "train": real_train,
        "val": real_val,
        "train_val": real_all,
    }
    # Compute real features for each split once rather than for every checkpoint.
    print("Computing real image features...")
    real_feats = {k: get_inception_features(v) for k, v in splits.items()}

    rows = []

    raw_csv = os.path.join(args.output_dir, "raw.csv")
    summary_csv = os.path.join(args.output_dir, "summary.csv")

    ckps = sorted(glob(os.path.join(args.ckp_dir, "*.pth")))

    # Create or load seeds for image generation.
    seeds = build_or_load_seeds(
        os.path.join(args.output_dir, "seeds.txt"),
        args.num_gen
    )

    # Iterate over checkpoints, generate images, and compute metrics.
    for ckp in tqdm(ckps):
        epoch = int(os.path.basename(ckp).split("-")[-1].split(".")[0])

        generated = generate_from_checkpoint(
            ckp,
            num_samples=args.num_gen,
            num_steps=args.gen_steps,
            device=DEVICE,
            seeds=seeds.tolist()
        )

        gen_feats = get_inception_features(generated)

        raw_rows = []
        sum_rows = []

        # Compute metrics for each split and bootstrap sample.
        for split_name, rf in real_feats.items():
            rng = np.random.default_rng(42)

            fid_vals, kid_vals, cmmd_vals = [], [], []

            for b in range(args.num_boot):
                idx = rng.choice(len(gen_feats), size=len(rf), replace=False)
                gf = gen_feats[idx]

                fid = compute_fid_from_feats(rf, gf)
                kid = compute_kid_from_feats(rf, gf)

                fg_imgs = [generated[i] for i in idx]
                cmmd = compute_cmmd(splits[split_name], fg_imgs)

                fid_vals.append(fid)
                kid_vals.append(kid)
                cmmd_vals.append(cmmd)

                raw_rows.append({
                    "epoch": epoch,
                    "split": split_name,
                    "boot_idx": b,
                    "fid": fid,
                    "kid": kid,
                    "cmmd": cmmd,
                })

            sum_row = {
                "epoch": epoch,
                "split": split_name,
                "fid_mean": np.mean(fid_vals),
                "fid_std": np.std(fid_vals),
                "kid_mean": np.mean(kid_vals),
                "kid_std": np.std(kid_vals),
                "cmmd_mean": np.mean(cmmd_vals),
                "cmmd_std": np.std(cmmd_vals),
            }

            sum_rows.append(sum_row)
            rows.append(sum_row)

        # Save raw and summary results for this checkpoint.
        append_dicts_to_csv(raw_csv, raw_rows, RAW_FIELDS)
        append_dicts_to_csv(summary_csv, sum_rows, SUMMARY_FIELDS)

    df = pd.DataFrame(rows)

    df.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)


if __name__ == "__main__":
    main()