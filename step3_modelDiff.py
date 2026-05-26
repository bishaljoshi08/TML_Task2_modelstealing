

import os
import re
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from safetensors.torch import load_file as safetensors_load
from scipy.stats import pearsonr
from tqdm import tqdm
import logging

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)




def setup_gpu():
    """Enable H100-specific performance settings."""
    if torch.cuda.is_available():
        # Allow cuDNN to auto-tune for fixed input sizes
        torch.backends.cudnn.benchmark     = True
        # Use TF32 on Ampere/Hopper (H100) — faster matmuls, negligible precision loss
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32       = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(f"GPU: {gpu_name}  |  VRAM: {gpu_mem:.1f} GB")




def build_resnet18(num_classes: int = 100) -> nn.Module:
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def load_model(
    path: str,
    device: torch.device,
    num_classes: int = 100,
    compile_model: bool = False,
) -> nn.Module:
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

    # torch.compile fuses ops into optimized CUDA kernels — big speedup on H100
    # Only compile if explicitly requested (adds ~30s warmup on first call)
    if compile_model and torch.cuda.is_available():
        model = torch.compile(model, mode="reduce-overhead")
        log.info("  Model compiled with torch.compile (mode=reduce-overhead)")

    return model




def generate_noise_and_directions(
    n_samples: int,
    image_shape: tuple,       # (C, H, W)
    device: torch.device,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:

    gen = torch.Generator()
    gen.manual_seed(seed)

    x = torch.randn(n_samples, *image_shape, generator=gen)

    # Random direction: sample Gaussian, then normalize to unit length
    d_raw = torch.randn(n_samples, *image_shape, generator=gen)
    # Normalize each direction vector to unit norm
    norms = d_raw.view(n_samples, -1).norm(dim=1)          # [N]
    d = d_raw / norms.view(n_samples, 1, 1, 1)             # [N, C, H, W]

    return x.to(device), d.to(device)


@torch.no_grad()
def find_upper_bound(
    model: nn.Module,
    x: torch.Tensor,                 # [N, C, H, W]
    d: torch.Tensor,                 # [N, C, H, W]
    orig_preds: torch.Tensor,        # [N]
    init_delta: float = 0.1,
    max_doublings: int = 15,
) -> torch.Tensor:

    N     = x.shape[0]
    delta = torch.full((N,), init_delta, device=x.device)
    found = torch.zeros(N, dtype=torch.bool, device=x.device)

    for _ in range(max_doublings):
        if found.all():
            break
        x_perturbed = x + delta.view(N, 1, 1, 1) * d
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            preds = model(x_perturbed).argmax(dim=1)
        changed     = (preds != orig_preds)
        found       = found | changed
        # Only double the ones that haven't crossed the boundary yet
        delta = torch.where(found, delta, delta * 2.0)

    return delta   # [N] upper bounds


@torch.no_grad()
def binary_search_boundary(
    model: nn.Module,
    x: torch.Tensor,             # [N, C, H, W]
    d: torch.Tensor,             # [N, C, H, W]
    orig_preds: torch.Tensor,    # [N]
    hi: torch.Tensor,            # [N] upper bounds from find_upper_bound
    n_steps: int = 20,
) -> torch.Tensor:
 
    N  = x.shape[0]
    lo = torch.zeros(N, device=x.device)

    for step in range(n_steps):
        mid       = (lo + hi) / 2.0
        x_mid     = x + mid.view(N, 1, 1, 1) * d
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            mid_preds = model(x_mid).argmax(dim=1)
        changed   = (mid_preds != orig_preds)

        # If changed: boundary is between lo and mid → hi moves down to mid
        # If unchanged: boundary is between mid and hi → lo moves up to mid
        hi = torch.where(changed, mid, hi)
        lo = torch.where(changed, lo,  mid)

    return (lo + hi) / 2.0    # [N] final δ* estimates


@torch.no_grad()
def compute_ddv(
    model: nn.Module,
    x: torch.Tensor,            # [N, C, H, W] — same for victim and suspect
    d: torch.Tensor,            # [N, C, H, W] — same for victim and suspect
    batch_size: int,
    n_search_steps: int = 20,
    init_delta: float = 0.1,
    max_doublings: int = 15,
) -> np.ndarray:

    N      = x.shape[0]
    ddv    = torch.zeros(N, device=x.device)

    for start in range(0, N, batch_size):
        end     = min(start + batch_size, N)
        x_b     = x[start:end]
        d_b     = d[start:end]

        # Step 1: get original predictions
        orig_preds = model(x_b).argmax(dim=1)

        # Step 2: find upper bound for binary search
        hi = find_upper_bound(
            model, x_b, d_b, orig_preds,
            init_delta=init_delta,
            max_doublings=max_doublings,
        )

        # Step 3: binary search for precise δ*
        delta_star = binary_search_boundary(
            model, x_b, d_b, orig_preds, hi,
            n_steps=n_search_steps,
        )

        ddv[start:end] = delta_star

    return ddv.cpu().numpy()



def ddv_similarity(ddv_victim: np.ndarray, ddv_suspect: np.ndarray) -> dict:
    """
    Compute Pearson r between victim and suspect DDVs.
    This is the paper's primary metric.

    Handles degenerate case: constant DDV (std=0) → r=0.
    """
    CONST_THRESHOLD = 1e-8

    if ddv_victim.std() < CONST_THRESHOLD:
        log.warning("  Victim DDV is constant — check victim model")
        return {"pearson_r": 0.0, "degenerate": True}

    if ddv_suspect.std() < CONST_THRESHOLD:
        log.warning(f"  Suspect DDV is constant (all δ*={ddv_suspect[0]:.4f}) — degenerate model")
        return {"pearson_r": 0.0, "degenerate": True}

    pearson_r, _ = pearsonr(ddv_victim, ddv_suspect)
    return {"pearson_r": float(pearson_r), "degenerate": False}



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
    p = argparse.ArgumentParser(description="Step 3: ModelDiff DDV")
    p.add_argument("--victim_path",    required=True)
    p.add_argument("--suspect_dir",    required=True)
    p.add_argument("--output_csv",     default="results/step3_scores.csv")
    p.add_argument("--n_samples",      type=int,   default=2000,
                   help="Number of (noise, direction) pairs — H100 can handle 2000-5000 easily")
    p.add_argument("--n_search_steps", type=int,   default=20,
                   help="Binary search steps — 20 gives precision of max_delta/2^20")
    p.add_argument("--init_delta",     type=float, default=0.1,
                   help="Starting step size for upper bound search")
    p.add_argument("--max_doublings",  type=int,   default=15,
                   help="Max doublings to find upper bound")
    p.add_argument("--batch_size",     type=int,   default=2048,
                   help="H100 can handle 2048 easily — all 2000 samples in one pass")
    p.add_argument("--num_classes",    type=int,   default=100)
    p.add_argument("--image_size",     type=int,   default=32)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--compile",        action="store_true",
                   help="Use torch.compile for extra speed (adds ~30s warmup, then faster)")
    p.add_argument("--device",         default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()




def main():
    args        = parse_args()
    device      = torch.device(args.device)
    image_shape = (3, args.image_size, args.image_size)

    setup_gpu()
    log.info(f"Device      : {device}")
    log.info(f"N samples   : {args.n_samples}")
    log.info(f"Batch size  : {args.batch_size}  "
             f"({'all samples in one pass' if args.batch_size >= args.n_samples else 'multi-batch'})")
    log.info(f"Search steps: {args.n_search_steps}  "
             f"(precision ≈ {args.init_delta / (2 ** args.n_search_steps):.2e})")
    log.info(f"torch.compile: {'ON' if args.compile else 'OFF'}")

    # These are the SAME for victim and every suspect — critical for DDV
    log.info("Generating shared noise inputs and direction vectors...")
    x, d = generate_noise_and_directions(args.n_samples, image_shape, device, args.seed)
    log.info(f"x shape: {tuple(x.shape)}  |  d shape: {tuple(d.shape)}")

    log.info(f"Computing victim DDV from {args.victim_path}")
    victim_model = load_model(args.victim_path, device, args.num_classes, compile_model=args.compile)
    victim_ddv   = compute_ddv(
        victim_model, x, d,
        batch_size=args.batch_size,
        n_search_steps=args.n_search_steps,
        init_delta=args.init_delta,
        max_doublings=args.max_doublings,
    )
    del victim_model

    log.info(
        f"Victim DDV — mean={victim_ddv.mean():.4f}  "
        f"std={victim_ddv.std():.4f}  "
        f"min={victim_ddv.min():.4f}  "
        f"max={victim_ddv.max():.4f}"
    )

    EXTS = (".pt", ".pth", ".safetensors")
    suspect_paths = sorted([
        os.path.join(args.suspect_dir, f)
        for f in os.listdir(args.suspect_dir)
        if f.endswith(EXTS)
    ])
    log.info(f"Found {len(suspect_paths)} suspect models")

    results = []
    failed  = []

    for path in tqdm(suspect_paths, desc="ModelDiff DDV"):
        filename = os.path.basename(path)
        try:
            model_id = extract_model_id(filename)
        except ValueError as e:
            log.warning(str(e))
            continue

        try:
            model       = load_model(path, device, args.num_classes, compile_model=args.compile)
            suspect_ddv = compute_ddv(
                model, x, d,
                batch_size=args.batch_size,
                n_search_steps=args.n_search_steps,
                init_delta=args.init_delta,
                max_doublings=args.max_doublings,
            )
            del model

            metrics = ddv_similarity(victim_ddv, suspect_ddv)

            results.append({
                "id":         model_id,
                "model":      filename,
                "pearson_r":  metrics["pearson_r"],
                "degenerate": metrics["degenerate"],
            })

            status = " [DEGENERATE]" if metrics["degenerate"] else ""
            log.info(
                f"[id={model_id:>3d}] {filename:40s} | "
                f"pearson_r={metrics['pearson_r']:+.4f}{status}"
            )

        except Exception as e:
            log.warning(f"[id={model_id}] FAILED on {filename}: {e}")
            failed.append({"id": model_id, "model": filename, "pearson_r": None})

    df = pd.DataFrame(results)
    df["score"] = minmax_normalize(df["pearson_r"]).round(6)

    if failed:
        log.warning(f"{len(failed)} models failed — assigned score=0.0")
        failed_df = pd.DataFrame([
            {**f, "degenerate": True, "score": 0.0}
            for f in failed if f["id"] is not None
        ])
        df = pd.concat([df, failed_df], ignore_index=True)

    log.info(f"\nTotal rows: {len(df)}  (success={len(results)}, failed={len(failed)})")

    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)

    ddv_path = args.output_csv.replace(".csv", "_victim_ddv.npy")
    np.save(ddv_path, victim_ddv)
    log.info(f"Victim DDV saved to {ddv_path}")

    debug_path = args.output_csv.replace(".csv", "_debug.csv")
    df.sort_values("score", ascending=False).to_csv(debug_path, index=False)
    log.info(f"Debug CSV saved to {debug_path}")

    submission = df[["id", "score"]].sort_values("id").reset_index(drop=True)
    submission.to_csv(args.output_csv, index=False)
    log.info(f"Submission saved to {args.output_csv}")

    log.info(
        f"\nTop 10 most suspicious:\n"
        f"{df.sort_values('score', ascending=False).head(10)[['id','model','pearson_r','score']].to_string(index=False)}"
    )


if __name__ == "__main__":
    main()