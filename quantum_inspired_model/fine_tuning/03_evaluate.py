"""Evaluate each quantum-inspired fine-tuning checkpoint using FID, KID, and CMMD.

For each checkpoint, generate 1,000 images and estimate metrics using
bootstrap samples without replacement against the real validation and training
splits. Seeds are fixed for reproducibility. Generation uses the depolarizing
diffusion scheduler with delta_t=5 and t_stop=500 (corrected sampling).

Example:
---------------
python 03_evaluate.py \
  --checkpoint-dir ./checkpoints-quantum-finetuning \
  --n-shots 16 \
  --image-folder ../../data/oral_cancer_splits \
  --output-dir ./metrics_quantum_finetuning \
  --num-gen 1000 \
  --num-boot 50
"""

import os
import gc
import csv
import argparse
from glob import glob
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.depolarizing_diffusion import DepolarizingDiffusion
from src.quantum_generation import generate_samples_improved
from src.metrics import (
    _to_inception_batch,
    compute_cmmd,
    get_inception_features,
    compute_fid_from_feats,
    compute_kid_from_feats,
    append_dicts_to_csv,
)
from src.diffusion_utils import build_unet, load_images_from_dir

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RAW_FIELDS = ["epoch","split","boot_idx","fid","kid","cmmd"]
SUMMARY_FIELDS = ["epoch","split","fid_mean","fid_std","kid_mean","kid_std","cmmd_mean","cmmd_std"]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--n-shots", type=int, required=True)
    parser.add_argument("--image-folder", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--num-gen", type=int, default=1000)
    parser.add_argument("--num-boot", type=int, default=50)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--delta-t", type=int, default=5)
    parser.add_argument("--t-stop", type=int, default=500)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- DATA ----
    train = load_images_from_dir(os.path.join(args.image_folder,"train"), args.img_size)
    val   = load_images_from_dir(os.path.join(args.image_folder,"valid"), args.img_size)
    test  = load_images_from_dir(os.path.join(args.image_folder,"test"), args.img_size)

    splits = {"train":train, "val":val, "test":test}

    # Compute real features for each split once rather than for every checkpoint.
    print("Computing real image features...")
    real_feats = {k: get_inception_features(v) for k, v in splits.items()}

    diff = DepolarizingDiffusion(T=1000, n_shots=args.n_shots)

    raw_csv = os.path.join(args.output_dir,"raw.csv")
    summary_csv = os.path.join(args.output_dir,"summary.csv")

    ckps = sorted(glob(os.path.join(args.checkpoint_dir,"*.pth")))

    # Iterate over checkpoints, generate images, and compute metrics.
    for ckp in tqdm(ckps):
        epoch = int(Path(ckp).stem.split("-")[-1])

        print(f"\nCheckpoint {epoch}")

        # Load the model.
        model = torch.load(ckp, map_location=DEVICE)
        if isinstance(model, dict) and "model_state_dict" in model:
            net = build_unet(args.img_size, 3, 1000)
            net.load_state_dict(model["model_state_dict"])
        else:
            net = model

        net.to(DEVICE).eval()

        # Generate images.
        gen = generate_samples_improved(
            net, diff,
            num_samples=args.num_gen,
            delta_t=args.delta_t,
            t_stop=args.t_stop,
            device=DEVICE,
            img_size=args.img_size,
            seed=args.seed
        )

        # Compute features for the generated images.
        gen_feats = get_inception_features(gen)

        raw_rows = []
        sum_rows = []

        # Compute metrics for each real-data split.
        for split, real_imgs in splits.items():
            rf = real_feats[split]
            rng = np.random.default_rng(args.seed)

            fid_v, kid_v, cmmd_v = [],[],[]

            for b in range(args.num_boot):
                idx = rng.choice(len(gen_feats), size=len(rf), replace=False)
                gf = gen_feats[idx]

                fid = compute_fid_from_feats(rf, gf)
                kid = compute_kid_from_feats(rf, gf)
                cmmd = compute_cmmd(real_imgs, [gen[i] for i in idx])

                raw_rows.append({
                    "epoch":epoch,
                    "split":split,
                    "boot_idx":b,
                    "fid":fid,
                    "kid":kid,
                    "cmmd":cmmd
                })

                fid_v.append(fid); kid_v.append(kid); cmmd_v.append(cmmd)

            sum_rows.append({
                "epoch":epoch,
                "split":split,
                "fid_mean":np.mean(fid_v),
                "fid_std":np.std(fid_v),
                "kid_mean":np.mean(kid_v),
                "kid_std":np.std(kid_v),
                "cmmd_mean":np.mean(cmmd_v),
                "cmmd_std":np.std(cmmd_v)
            })
        
        # Save results to CSV.
        append_dicts_to_csv(raw_csv, raw_rows, RAW_FIELDS)
        append_dicts_to_csv(summary_csv, sum_rows, SUMMARY_FIELDS)

        del net, gen, gen_feats
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()