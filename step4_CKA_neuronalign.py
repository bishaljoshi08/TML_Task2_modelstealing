import os
import re
import json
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
from safetensors.torch import load_file as safetensors_load
from tqdm import tqdm
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)




LAYER_NAMES = ["layer1", "layer2", "layer3", "layer4", "avgpool"]


def build_resnet18(num_classes: int = 100) -> nn.Module:
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def load_model(path: str, device: torch.device, num_classes: int = 100) -> nn.Module:
    model = build_resnet18(num_classes)
    if path.endswith(".safetensors"):
        state_dict = safetensors_load(path, device="cpu")
    else:
        ckpt = torch.load(path, map_location="cpu")
        state_dict = (
            ckpt.get("model_state_dict") or ckpt.get("state_dict")
            or ckpt.get("model") or ckpt
        ) if isinstance(ckpt, dict) else ckpt
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


class MultiLayerExtractor:
    """
    Registers forward hooks on all target layers of a ResNet-18.
    Extracts spatially-averaged features at each layer in one forward pass.

    Spatial average pooling reduces:
      layer1: [B, 64,  32, 32] → [B, 64]
      layer2: [B, 128, 16, 16] → [B, 128]
      layer3: [B, 256,  8,  8] → [B, 256]
      layer4: [B, 512,  4,  4] → [B, 512]
      avgpool: [B, 512,  1,  1] → [B, 512]  (already pooled)
    """
    def __init__(self, model: nn.Module):
        self.model    = model
        self._feats   = {}
        self._hooks   = []

        target_modules = {
            "layer1": model.layer1,
            "layer2": model.layer2,
            "layer3": model.layer3,
            "layer4": model.layer4,
            "avgpool": model.avgpool,
        }

        for name, module in target_modules.items():
            hook = module.register_forward_hook(self._make_hook(name))
            self._hooks.append(hook)

    def _make_hook(self, name: str):
        def hook(module, input, output):
            # Spatial average pool → [B, C]
            if output.dim() == 4:
                self._feats[name] = output.mean(dim=[2, 3]).detach().cpu()
            else:
                self._feats[name] = output.flatten(1).detach().cpu()
        return hook

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    @torch.no_grad()
    def extract(self, loader: DataLoader, device: torch.device) -> dict[str, torch.Tensor]:
        """
        Returns dict: layer_name → [N, C] feature tensor.
        """
        accumulated = {name: [] for name in LAYER_NAMES}

        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            self.model(images)                        # triggers all hooks
            for name in LAYER_NAMES:
                accumulated[name].append(self._feats[name])

        return {name: torch.cat(chunks, dim=0)        # [N, C]
                for name, chunks in accumulated.items()}




def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    
    # Center each representation matrix (subtract column means)
    X = X - X.mean(dim=0, keepdim=True)   # [N, p]
    Y = Y - Y.mean(dim=0, keepdim=True)   # [N, q]

    # Compute cross-covariance and self-covariances
    # Use float64 for numerical stability
    X = X.double()
    Y = Y.double()

    XtX = X.T @ X   # [p, p]
    YtY = Y.T @ Y   # [q, q]
    YtX = Y.T @ X   # [q, p]

    numerator = (YtX ** 2).sum()
    denom     = torch.norm(XtX, p="fro") * torch.norm(YtY, p="fro")

    if denom < 1e-10:
        return 0.0

    return (numerator / denom).item()


def compute_cka_all_layers(
    victim_feats: dict[str, torch.Tensor],
    suspect_feats: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute CKA between victim and suspect at each layer."""
    return {
        name: linear_cka(victim_feats[name], suspect_feats[name])
        for name in LAYER_NAMES
    }




def neuron_alignment(
    X: torch.Tensor,     # [N, p] victim features at a layer
    Y: torch.Tensor,     # [N, q] suspect features at same layer
) -> float:
    """
    For each victim neuron i, find the suspect neuron j with the highest
    Pearson correlation of activation patterns across N probe inputs.

    alignment = mean over i of: max over j of |corr(X[:, i], Y[:, j])|

    Stolen models: most victim neurons have a well-correlated partner → score near 1
    Independent:   correlations are low and scattered → score near 0

    Implementation: compute full [p, q] correlation matrix efficiently,
    then take row-wise max and average.
    """
    X = X.double()
    Y = Y.double()

    # Normalize each neuron's activation vector to zero mean, unit std
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    X_std = X.std(dim=0, keepdim=True).clamp(min=1e-8)
    Y_std = Y.std(dim=0, keepdim=True).clamp(min=1e-8)

    X_norm = X / X_std   # [N, p]  each column has unit std
    Y_norm = Y / Y_std   # [N, q]

    N = X.shape[0]

    # Correlation matrix [p, q]: corr[i, j] = pearsonr(X[:, i], Y[:, j])
    corr_matrix = (X_norm.T @ Y_norm) / (N - 1)   # [p, q]

    # For each victim neuron, take the max absolute correlation
    max_corr_per_neuron = corr_matrix.abs().max(dim=1).values   # [p]

    return max_corr_per_neuron.mean().item()




def get_loader(indices: np.ndarray, n_samples: int, batch_size: int,
               num_workers: int, seed: int) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5071, 0.4867, 0.4408),
                             std=(0.2675, 0.2565, 0.2761)),
    ])
    full_ds = torchvision.datasets.CIFAR100(
        root="./data", train=True, download=True, transform=transform
    )
    rng     = np.random.default_rng(seed)
    chosen  = rng.choice(indices, size=min(n_samples, len(indices)), replace=False)
    return DataLoader(
        Subset(full_ds, chosen.tolist()),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )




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
    p = argparse.ArgumentParser(description="Step 4: CKA + Neuron Alignment")
    p.add_argument("--victim_path",  required=True)
    p.add_argument("--suspect_dir",  required=True)
    p.add_argument("--indices_path", required=True)
    p.add_argument("--output_csv",   default="results/step4_scores.csv")
    p.add_argument("--n_samples",    type=int, default=2000,
                   help="Probe inputs for CKA/alignment — more = more stable")
    p.add_argument("--batch_size",   type=int, default=512)
    p.add_argument("--num_workers",  type=int, default=8)
    p.add_argument("--num_classes",  type=int, default=100)
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()



def main():
    args   = parse_args()
    device = torch.device(args.device)
    log.info(f"Device   : {device}")
    log.info(f"N samples: {args.n_samples}")
    log.info(f"Layers   : {LAYER_NAMES}")

    with open(args.indices_path, "r") as f:
        indices = json.load(f)
    member_indices = np.array(indices)
    loader         = get_loader(
        member_indices, args.n_samples,
        args.batch_size, args.num_workers, args.seed,
    )
    log.info(f"Probe set: {len(loader.dataset)} samples")

    log.info(f"Extracting victim features from {args.victim_path}")
    victim_model    = load_model(args.victim_path, device, args.num_classes)
    victim_extractor = MultiLayerExtractor(victim_model)
    victim_feats    = victim_extractor.extract(loader, device)
    victim_extractor.remove_hooks()
    del victim_model

    for name, feat in victim_feats.items():
        log.info(f"  Victim {name}: {tuple(feat.shape)}")

    EXTS = (".pt", ".pth", ".safetensors")
    suspect_paths = sorted([
        os.path.join(args.suspect_dir, f)
        for f in os.listdir(args.suspect_dir)
        if f.endswith(EXTS)
    ])
    log.info(f"Found {len(suspect_paths)} suspect models")

    results = []
    failed  = []

    for path in tqdm(suspect_paths, desc="CKA + Neuron Alignment"):
        filename = os.path.basename(path)
        try:
            model_id = extract_model_id(filename)
        except ValueError as e:
            log.warning(str(e))
            continue

        try:
            model           = load_model(path, device, args.num_classes)
            extractor       = MultiLayerExtractor(model)
            suspect_feats   = extractor.extract(loader, device)
            extractor.remove_hooks()
            del model

            cka_scores = compute_cka_all_layers(victim_feats, suspect_feats)
            mean_cka   = float(np.mean(list(cka_scores.values())))

            alignment = neuron_alignment(
                victim_feats["avgpool"],
                suspect_feats["avgpool"],
            )

            results.append({
                "id":        model_id,
                "model":     filename,
                "mean_cka":  round(mean_cka,  6),
                "cka_l1":    round(cka_scores["layer1"],  6),
                "cka_l2":    round(cka_scores["layer2"],  6),
                "cka_l3":    round(cka_scores["layer3"],  6),
                "cka_l4":    round(cka_scores["layer4"],  6),
                "cka_pool":  round(cka_scores["avgpool"], 6),
                "alignment": round(alignment, 6),
            })

            log.info(
                f"[id={model_id:>3d}] {filename:40s} | "
                f"mean_cka={mean_cka:.4f}  "
                f"[L1={cka_scores['layer1']:.3f} "
                f"L2={cka_scores['layer2']:.3f} "
                f"L3={cka_scores['layer3']:.3f} "
                f"L4={cka_scores['layer4']:.3f} "
                f"pool={cka_scores['avgpool']:.3f}]  "
                f"alignment={alignment:.4f}"
            )

        except Exception as e:
            log.warning(f"[id={model_id}] FAILED on {filename}: {e}")
            failed.append({"id": model_id, "model": filename,
                           "mean_cka": None, "alignment": None})

    df = pd.DataFrame(results)

    # Both metrics: higher = more stolen
    df["norm_cka"]       = minmax_normalize(df["mean_cka"])
    df["norm_alignment"] = minmax_normalize(df["alignment"])
    df["score"]          = (0.6 * df["norm_cka"] + 0.4 * df["norm_alignment"]).round(6)

    if failed:
        log.warning(f"{len(failed)} models failed — assigned score=0.0")
        failed_df = pd.DataFrame([
            {**f, "cka_l1": None, "cka_l2": None, "cka_l3": None,
             "cka_l4": None, "cka_pool": None,
             "norm_cka": None, "norm_alignment": None, "score": 0.0}
            for f in failed if f["id"] is not None
        ])
        df = pd.concat([df, failed_df], ignore_index=True)

    log.info(f"\nTotal rows: {len(df)}  (success={len(results)}, failed={len(failed)})")

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)

    debug_path = args.output_csv.replace(".csv", "_debug.csv")
    df.sort_values("score", ascending=False).to_csv(debug_path, index=False)
    log.info(f"Debug CSV saved to {debug_path}")

    submission = df[["id", "score"]].sort_values("id").reset_index(drop=True)
    submission.to_csv(args.output_csv, index=False)
    log.info(f"Submission saved to {args.output_csv}")

    log.info(
        f"\nTop 10 most suspicious:\n"
        f"{df.sort_values('score', ascending=False).head(10)[['id','model','mean_cka','cka_l1','cka_l2','cka_l3','cka_l4','cka_pool','alignment','score']].to_string(index=False)}"
    )


if __name__ == "__main__":
    main()