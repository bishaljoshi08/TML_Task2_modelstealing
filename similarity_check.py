import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from tqdm import tqdm
import logging
from safetensors.torch import load_file
import json

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)




def build_resnet18() -> nn.Module:
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 100)
    return model


def load_model(path: str, device: torch.device) -> nn.Module:
    model = build_resnet18()
    state_dict = load_file(path, device='cpu')

    


    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model




def get_dataloader(indices: np.ndarray, batch_size: int, num_workers: int) -> DataLoader:
    """
    Returns a DataLoader over the victim's training indices from CIFAR-100.
    Uses the same normalization as the victim's training pipeline.
    No augmentation — we want deterministic outputs for comparison.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5071, 0.4867, 0.4408),
            std=(0.2675, 0.2565, 0.2761),
        ),
    ])

    full_dataset = torchvision.datasets.CIFAR100(
        root="./data", train=True, download=True, transform=transform
    )
    subset = Subset(full_dataset, indices.tolist())

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader



@torch.no_grad()
def get_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Run inference and return all logits as a [N, C] tensor."""
    all_logits = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.cpu())
    return torch.cat(all_logits, dim=0)   # [N, 100]



def top1_agreement(victim_logits: torch.Tensor, suspect_logits: torch.Tensor) -> float:
    """Fraction of samples where both models predict the same class."""
    victim_preds  = victim_logits.argmax(dim=1)
    suspect_preds = suspect_logits.argmax(dim=1)
    return (victim_preds == suspect_preds).float().mean().item()


def mean_kl_divergence(victim_logits: torch.Tensor, suspect_logits: torch.Tensor) -> float:
    """
    Mean KL(victim || suspect) over all samples.
    Lower → suspect's soft labels are closer to victim's.
    """
    victim_probs  = F.softmax(victim_logits,  dim=1)
    suspect_probs = F.softmax(suspect_logits, dim=1)
    # F.kl_div expects log-probabilities as input
    kl = F.kl_div(
        suspect_probs.log(),
        victim_probs,
        reduction="batchmean",
        log_target=False,
    )
    return kl.item()


def mean_cosine_similarity(victim_logits: torch.Tensor, suspect_logits: torch.Tensor) -> float:
    """Mean cosine similarity between logit vectors. Higher → more similar."""
    cos = F.cosine_similarity(victim_logits, suspect_logits, dim=1)
    return cos.mean().item()



def parse_args():
    parser = argparse.ArgumentParser(description="Step 1: Prediction Agreement Forensics")
    parser.add_argument("--victim_path",  required=True,  help="Path to victim model weights (.pt/.pth)")
    parser.add_argument("--suspect_dir",  required=True,  help="Directory containing all suspect model weights")
    parser.add_argument("--indices_path", required=True,  help="Path to .npy file with victim training sample indices")
    parser.add_argument("--output_csv",   default="step1_scores.csv", help="Where to save the results CSV")
    parser.add_argument("--batch_size",   type=int, default=512)
    parser.add_argument("--num_workers",  type=int, default=8)
    parser.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    log.info(f"Using device: {device}")

 

    # 1. Open and load the JSON file
    with open(args.indices_path, "r") as f:
        json_list = json.load(f)

    # 2. Convert the list to a NumPy array
    indices = np.array(json_list)
    log.info(f"Loaded {len(indices)} training indices from {args.indices_path}")

    loader = get_dataloader(indices, args.batch_size, args.num_workers)
    log.info(f"Dataset ready: {len(loader.dataset)} samples, {len(loader)} batches")

    log.info(f"Loading victim model from {args.victim_path}")
    victim_model = load_model(args.victim_path, device)
    log.info("Computing victim logits...")
    victim_logits = get_logits(victim_model, loader, device)
    log.info(f"Victim logits shape: {victim_logits.shape}")
    del victim_model  # free GPU memory

    suspect_paths = sorted([
        os.path.join(args.suspect_dir, f)
        for f in os.listdir(args.suspect_dir)
        if f.endswith(".safetensors")
    ])
    log.info(f"Found {len(suspect_paths)} suspect models in {args.suspect_dir}")

    results = []
    for path in tqdm(suspect_paths, desc="Evaluating suspects"):
        model_name = os.path.basename(path)
        
        suspect_model = load_model(path, device)
        suspect_logits = get_logits(suspect_model, loader, device)
        del suspect_model

        agreement = top1_agreement(victim_logits, suspect_logits)
        kl_div    = mean_kl_divergence(victim_logits, suspect_logits)
        cos_sim   = mean_cosine_similarity(victim_logits, suspect_logits)

        results.append({
            "model":           model_name,
            "top1_agreement":  round(agreement, 6),
            "kl_divergence":   round(kl_div,    6),
            "cosine_sim":      round(cos_sim,    6),
        })

        log.info(
            f"{model_name:40s} | agreement={agreement:.4f} | "
            f"kl={kl_div:.4f} | cos={cos_sim:.4f}"
        )

        

    df = pd.DataFrame(results)

    # Rank: high agreement, low KL, high cosine = most suspicious
    df["rank_agreement"] = df["top1_agreement"].rank(ascending=False)
    df["rank_kl"]        = df["kl_divergence"].rank(ascending=True)   # lower is more suspicious
    df["rank_cosine"]    = df["cosine_sim"].rank(ascending=False)
    df["combined_rank"]  = (df["rank_agreement"] + df["rank_kl"] + df["rank_cosine"]) / 3

    df = df.sort_values("combined_rank").reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    df.to_csv(args.output_csv, index=False)

    log.info(f"\nResults saved to {args.output_csv}")
    log.info(f"\nTop 10 most suspicious suspects:\n{df.head(10).to_string(index=False)}")


if __name__ == "__main__":
    main()