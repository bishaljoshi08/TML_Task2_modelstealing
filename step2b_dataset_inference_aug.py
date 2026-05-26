

import os
import re
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, Dataset
import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torchvision.models import resnet18
from safetensors.torch import load_file
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import logging
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

#

BIAS_X     =  0.5
BIAS_Y     = -0.25
JITTER     =  0.25
PADDING    =  4
IMAGE_SIZE =  32
CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD  = (0.2675, 0.2565, 0.2761)




def preload_images_to_gpu(
    dataset,                    # CIFAR-100 with ToTensor only (no normalize)
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
    num_workers: int = 16,
) -> torch.Tensor:
    """
    Load raw (unnormalized) images into a single GPU tensor [N, C, H, W].
    Done once before the suspect model loop — never repeated.
    """
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    chunks = []
    for imgs, _ in loader:
        chunks.append(imgs)
    return torch.cat(chunks, dim=0).to(device)    # [N, 3, 32, 32] on GPU


def gpu_augment_and_normalize(
    images: torch.Tensor,         # [N, 3, 32, 32] raw, on GPU
    n_passes: int,
) -> torch.Tensor:

    N, C, H, W  = images.shape
    PADDED      = H + 2 * PADDING    # 40
    mean        = torch.tensor(CIFAR_MEAN, device=images.device).view(1, 3, 1, 1)
    std         = torch.tensor(CIFAR_STD,  device=images.device).view(1, 3, 1, 1)

    total = torch.zeros_like(images, dtype=torch.float32)

    for _ in range(n_passes):
        x = images.clone().float()

        flip_mask = torch.rand(N, device=x.device) < 0.5   # [N] bool
        x[flip_mask] = x[flip_mask].flip(-1)               # flip last dim (W)

        x = F.pad(x, (PADDING, PADDING, PADDING, PADDING), mode="reflect")
        # x is now [N, C, 40, 40]

        # Sample one (dx, dy) per image
        rand_x = (torch.rand(N, device=x.device) * 2 - 1) * JITTER   # [-0.25, +0.25]
        rand_y = (torch.rand(N, device=x.device) * 2 - 1) * JITTER

        offset_x = (rand_x + BIAS_X * JITTER) * PADDED   # pixels
        offset_y = (rand_y + BIAS_Y * JITTER) * PADDED

        cx = PADDED / 2.0 + offset_x                      # [N]
        cy = PADDED / 2.0 + offset_y                      # [N]

        lefts = (cx - IMAGE_SIZE / 2).round().long().clamp(0, PADDED - IMAGE_SIZE)
        tops  = (cy - IMAGE_SIZE / 2).round().long().clamp(0, PADDED - IMAGE_SIZE)

        # Crop each image individually (still fast — vectorized index gather)
        cropped = torch.stack([
            x[i, :, tops[i]:tops[i] + IMAGE_SIZE, lefts[i]:lefts[i] + IMAGE_SIZE]
            for i in range(N)
        ])                                                 # [N, C, 32, 32]

        cropped = (cropped / 255.0 - mean) / std if images.max() > 1.0 \
                  else (cropped - mean) / std

        total += cropped

    return total / n_passes    # [N, C, 32, 32] averaged





def build_resnet18() -> nn.Module:
    model = resnet18(weights=None)
    model.conv1  = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc      = nn.Linear(model.fc.in_features, 100)
    return model


def load_model(path: str, device: torch.device) -> nn.Module:
    model = build_resnet18()
    state_dict = load_file(path, device='cpu')
    
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model



@torch.no_grad()
def extract_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Run forward pass and return logits [N, 100]."""
    all_logits = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        all_logits.append(model(images).cpu())
    return torch.cat(all_logits, dim=0).numpy()


@torch.no_grad()
def extract_augmented_logits(
    model: nn.Module,
    images_m: torch.Tensor,     # [N_member,    3, 32, 32] preloaded on GPU
    images_nm: torch.Tensor,    # [N_nonmember, 3, 32, 32] preloaded on GPU
    n_aug_passes: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Augment on GPU and run forward passes in batches.
    No DataLoader, no worker processes, no CPU bottleneck.
    """
    def run(images):
        # Augment all N images × n_passes on GPU — returns [N, 3, 32, 32]
        aug = gpu_augment_and_normalize(images, n_passes=n_aug_passes)
        # Run in batches to avoid OOM
        logits_list = []
        for i in range(0, len(aug), batch_size):
            logits_list.append(model(aug[i:i + batch_size]))
        return torch.cat(logits_list, dim=0).cpu().numpy()

    return run(images_m), run(images_nm)




def gmm_gap_score(
    member_feats: np.ndarray,
    nonmember_feats: np.ndarray,
    n_components: int,
    seed: int = 42,
) -> float:
    
    # ── Cast to float64 for numerical stability got an error
    member_feats = member_feats.astype(np.float64)
    nonmember_feats = nonmember_feats.astype(np.float64)

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        max_iter=300,
        random_state=seed,
    )
    gmm.fit(member_feats)

    log_p_member    = gmm.score(member_feats)       # mean log-likelihood
    log_p_nonmember = gmm.score(nonmember_feats)

    return float(log_p_member - log_p_nonmember)







def extract_model_id(filename: str) -> int:
    stem    = filename.rsplit(".", 1)[0]
    numbers = re.findall(r"\d+", stem)
    if not numbers:
        raise ValueError(f"No numeric ID in: {filename}")
    return int(numbers[-1])


def minmax_normalize(series: pd.Series) -> pd.Series:
    lo, hi = series.min(), series.max()
    if hi == lo:
        return pd.Series(0.5, index=series.index)
    return (series - lo) / (hi - lo)




def parse_args():
    p = argparse.ArgumentParser(description="Step 2b: Dataset Inference with Augmentation")
    p.add_argument("--suspect_dir",   required=True)
    p.add_argument("--indices_path",  required=True)
    p.add_argument("--output_csv",    default="results/step2b_scores.csv")
    p.add_argument("--n_aug_passes",  type=int, default=10,
                   help="Number of independent augmentation passes to average over")
    p.add_argument("--n_components",  type=int, default=5)
    p.add_argument("--n_member",      type=int, default=5000)
    p.add_argument("--n_nonmember",   type=int, default=5000)
    p.add_argument("--batch_size",    type=int, default=1024)
    p.add_argument("--num_workers",   type=int, default=16)
    p.add_argument("--num_classes",   type=int, default=100)
    p.add_argument("--seed",          type=int, default=42)
    p.add_argument("--victim_path",   default=None,
                   help="Unused — accepted for CLI compatibility with other steps")
    p.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()




def main():
    args   = parse_args()
    device = torch.device(args.device)
    log.info(f"Device       : {device}")
    log.info(f"Aug passes   : {args.n_aug_passes}  (features averaged over {args.n_aug_passes} independent crops+flips)")

    with open(args.indices_path, "r") as f:
        indices = json.load(f)
    member_indices = np.array(indices)
    rng               = np.random.default_rng(args.seed)
    m_idx             = rng.choice(member_indices, size=min(args.n_member, len(member_indices)), replace=False)

    log.info(f"Member indices    : {len(m_idx)} (sampled from {len(member_indices)})")

    raw_train_ds = torchvision.datasets.CIFAR100(
        root="./data", train=True, download=True,
        transform=transforms.ToTensor(),
    )
    raw_test_ds = torchvision.datasets.CIFAR100(
        root="./data", train=False, download=True,
        transform=transforms.ToTensor(),
    )
    nm_idx = rng.choice(len(raw_test_ds), size=min(args.n_nonmember, len(raw_test_ds)), replace=False)
    log.info(f"Non-member indices: {len(nm_idx)} (from CIFAR-100 test split)")

    log.info("Preloading images to GPU...")
    images_m  = preload_images_to_gpu(raw_train_ds, m_idx,  device, args.batch_size, args.num_workers)
    images_nm = preload_images_to_gpu(raw_test_ds,  nm_idx, device, args.batch_size, args.num_workers)
    log.info(f"Member images on GPU    : {tuple(images_m.shape)}  "
             f"({images_m.numel() * 4 / 1e6:.1f} MB)")
    log.info(f"Non-member images on GPU: {tuple(images_nm.shape)}  "
             f"({images_nm.numel() * 4 / 1e6:.1f} MB)")

    suspect_paths = sorted([
        os.path.join(args.suspect_dir, f)
        for f in os.listdir(args.suspect_dir)
        if f.endswith(".safetensors")
    ])
    log.info(f"Found {len(suspect_paths)} suspect models")

    results = []
    failed  = []

    for path in tqdm(suspect_paths, desc="Dataset Inference (augmented)"):
        filename = os.path.basename(path)
        try:
            model_id = extract_model_id(filename)
        except ValueError as e:
            log.warning(str(e))
            continue

        try:
            model = load_model(path, device)

            logits_m, logits_nm = extract_augmented_logits(
                model,
                images_m, images_nm,
                n_aug_passes=args.n_aug_passes,
                batch_size=args.batch_size,
            )
            del model

            gap = gmm_gap_score(
                logits_m, logits_nm,
                n_components=args.n_components,
                seed=args.seed,
            )

            results.append({
                "id":    model_id,
                "model": filename,
                "gap":   gap,
            })

            log.info(f"[id={model_id:>3d}] {filename:40s} | gap={gap:+.4f}")

        except Exception as e:
            log.warning(f"[id={model_id}] FAILED on {filename}: {e}")
            failed.append({"id": model_id, "model": filename, "gap": None})

    df = pd.DataFrame(results)
    df["score"] = minmax_normalize(df["gap"]).round(6)

    if failed:
        log.warning(f"{len(failed)} models failed — assigned score=0.0")
        failed_df = pd.DataFrame([
            {**f, "score": 0.0} for f in failed if f["id"] is not None
        ])
        df = pd.concat([df, failed_df], ignore_index=True)

    log.info(f"\nTotal rows: {len(df)}  (success={len(results)}, failed={len(failed)})")

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)

    debug_path = args.output_csv.replace(".csv", "_debug.csv")
    df.sort_values("score", ascending=False).to_csv(debug_path, index=False)

    submission = df[["id", "score"]].sort_values("id").reset_index(drop=True)
    submission.to_csv(args.output_csv, index=False)
    log.info(f"Submission saved to {args.output_csv}")

    log.info(
        f"\nTop 10 most suspicious:\n"
        f"{df.sort_values('score', ascending=False).head(10)[['id','model','gap','score']].to_string(index=False)}"
    )


if __name__ == "__main__":
    main()