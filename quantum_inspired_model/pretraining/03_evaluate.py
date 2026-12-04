"""Evaluate each quantum-inspired pretraining checkpoint using FID, KID, and CMMD.

For each checkpoint, generate three independent image sets and compare them
with the real validation and training splits. Save per-split and aggregated
results with fixed seeds for reproducibility. Generation uses the depolarizing
diffusion scheduler with delta_t=20 and t_stop=800 (noise reintroduction).

Example:
---------------
python 03_evaluate.py \
  --checkpoint-dir ./quantum_checkpoints_pretraining \
  --n-shots 16 \
  --image-folder ../../data/intraoral_general_dataset \
  --output-dir ./checkpoint_evaluation_results \
  --delta-t 20 \
  --t-stop 800 \
  --num-gen 627 \
"""

import os
import gc
import csv
import argparse
from glob import glob
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import pandas as pd
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.diffusion_utils import build_unet, resolve_path, load_images_from_dir
from src.quantum_generation import generate_samples
from src.metrics import (
    compute_cmmd,
    _to_inception_batch,
    get_inception_features,
    compute_fid_from_feats,
    compute_kid_from_feats,
    append_dicts_to_csv,
)

from src.depolarizing_diffusion import DepolarizingDiffusion

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


def main():
    parser = argparse.ArgumentParser(description="Multi-seed evaluation (quantum-inspired pretraining).")

    parser.add_argument("--checkpoint-dir", type=str, default="./quantum_checkpoints_pretraining")
    parser.add_argument("--n-shots", type=int, required=True)
    parser.add_argument("--image-folder", type=str, default="../../data/intraoral_general_dataset")
    parser.add_argument("--output-dir", type=str, default="./checkpoint_evaluation_results")

    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--delta-t", type=int, default=20)
    parser.add_argument("--t-stop", type=int, default=800)

    parser.add_argument("--num-gen", type=int, default=627)
    parser.add_argument("--batch-size", type=int, default=4)

    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 999])

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    checkpoint_dir = resolve_path(Path.cwd(), args.checkpoint_dir)
    image_folder = resolve_path(Path.cwd(), args.image_folder)

    ckpts = sorted(glob(os.path.join(checkpoint_dir, "*.pth")))

    if not ckpts:
        raise FileNotFoundError("No checkpoints found.")

    print(f"\nCheckpoints found: {len(ckpts)}")
    print(f"Seeds: {args.seeds}")

    # Load real images.
    print("\nLoading real images...")

    real_val = load_images_from_dir(
        os.path.join(image_folder, "valid/images"),
        size=args.img_size
    )

    real_train = load_images_from_dir(
        os.path.join(image_folder, "train/images"),
        size=args.img_size
    )

    print(f"Valid: {len(real_val)} | Train: {len(real_train)}")


    # Compute real features once.
    print("\nExtracting real Inception features...")
    feats_val = get_inception_features(real_val)
    feats_train = get_inception_features(real_train)

    diff = DepolarizingDiffusion(T=args.T, n_shots=args.n_shots)

    raw_rows = []

    # Generate images and compute metrics for each seed and checkpoint.
    for ck_path in ckpts:

        epoch = int(Path(ck_path).stem.split("-")[-1])
        print(f"\n{'='*60}\nCheckpoint epoch={epoch}\n{'='*60}")

        # Load the model.
        ck = torch.load(ck_path, map_location=DEVICE)
        model = build_unet(img_size=args.img_size, timesteps=args.T)
        state_dict = ck["model_state_dict"] if "model_state_dict" in ck else ck
        model.load_state_dict(state_dict)
        model.eval()
        # Disable gradients during evaluation.
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(DEVICE)

        # Generate images and compute metrics for each seed.
        for seed in args.seeds:
            print(f"\n  → Seed {seed}")

            images = generate_samples(
                model=model,
                diff=diff,
                num_samples=args.num_gen,
                delta_t=args.delta_t,
                t_stop=args.t_stop,
                batch_size=args.batch_size,
                device=DEVICE,
                img_size=args.img_size,
                seed=seed,
            )

            # Compute Inception features for the generated images.
            feats_gen = get_inception_features(images)
            gen_val = images[:len(real_val)]
            gf_val = feats_gen[:len(feats_val)]

            # Compute metrics for the validation split.
            fid_v = compute_fid_from_feats(feats_val, gf_val)
            kid_v = compute_kid_from_feats(feats_val, gf_val)
            cmmd_v = compute_cmmd(real_val, gen_val)

            print(f"    VALID → FID={fid_v:.3f} | KID={kid_v:.5f} | CMMD={cmmd_v:.6f}")

            # Compute metrics for the training split as well.
            gen_train = images[:len(real_train)]
            gf_train = feats_gen[:len(feats_train)]

            fid_t = compute_fid_from_feats(feats_train, gf_train)
            kid_t = compute_kid_from_feats(feats_train, gf_train)
            cmmd_t = compute_cmmd(real_train, gen_train)

            print(f"    TRAIN → FID={fid_t:.3f} | KID={kid_t:.5f} | CMMD={cmmd_t:.6f}")

            # Store the raw result row.
            raw_rows.append({
                "ckp": os.path.basename(ck_path),
                "epoch": epoch,
                "seed": seed,
                "fid_v": fid_v,
                "kid_v": kid_v,
                "cmmd_v": cmmd_v,
                "fid_t": fid_t,
                "kid_t": kid_t,
                "cmmd_t": cmmd_t,
            })

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nEvaluation completed.")

    # Save raw and aggregated results.
    raw_path = os.path.join(args.output_dir, "raw.csv")
    append_dicts_to_csv(
        raw_path,
        raw_rows,
        fields=[
            "ckp","epoch","seed",
            "fid_v","kid_v","cmmd_v",
            "fid_t","kid_t","cmmd_t"
        ]
    )

    # Aggregate results by checkpoint and epoch.
    df = pd.read_csv(raw_path)
    cols = ["fid_v","kid_v","cmmd_v","fid_t","kid_t","cmmd_t"]
    agg = df.groupby(["ckp","epoch"])[cols].agg(["mean","std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    # Save aggregated results.
    agg_path = os.path.join(args.output_dir, "agg.csv")
    agg.reset_index().to_csv(agg_path, index=False)

if __name__ == "__main__":
    main()