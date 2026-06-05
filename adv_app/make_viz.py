"""
Generate the per-image attack/defense visualization grid for the README.

For a small sample of CIFAR-100 test images this saves a single PNG showing,
per column:  clean | FGSM adv | PGD adv | (amplified) PGD perturbation,
with predicted-class labels under each tile. Run after weights are present:

    python adv_app/make_viz.py --n 6
"""
import os
import argparse
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt
from torch.utils.data import Subset

from models.classifier import (build_resnet18_cifar100, get_device,
                                CIFAR100_MEAN, CIFAR100_STD, CIFAR100_CLASSES)
from models.attacks import fgsm_attack, pgd_attack
from models.baseline_defenses import _denorm

HERE      = os.path.dirname(os.path.abspath(__file__))
WEIGHTS   = os.path.join(HERE, "weights", "victim_resnet18_cifar100.pth")
DATA_ROOT = os.path.join(HERE, "data")
OUT_DIR   = os.path.join(os.path.dirname(HERE), "results")


def to_image(x: torch.Tensor) -> np.ndarray:
    return _denorm(x.unsqueeze(0)).squeeze(0).clamp(0, 1).cpu().permute(1, 2, 0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n",   type=int, default=6,  help="how many images to show")
    ap.add_argument("--eps", type=float, default=8/255)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = get_device()

    model = build_resnet18_cifar100().to(device)
    state = torch.load(WEIGHTS, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state); model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
    test_ds = torchvision.datasets.CIFAR100(DATA_ROOT, train=False, download=True, transform=test_tf)

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(test_ds), args.n, replace=False).tolist()
    X = torch.stack([test_ds[i][0] for i in idx]).to(device)
    Y = torch.tensor([test_ds[i][1] for i in idx], device=device)

    eps = args.eps / min(CIFAR100_STD)
    Xf  = fgsm_attack(model, X, Y, epsilon=eps, n_restarts=5, device=device)
    Xp  = pgd_attack(model, X, Y, epsilon=eps, alpha=eps/4, steps=20,
                     random_start=True, device=device)

    with torch.no_grad():
        pred_c = model(X ).argmax(1).cpu().numpy()
        pred_f = model(Xf).argmax(1).cpu().numpy()
        pred_p = model(Xp).argmax(1).cpu().numpy()
    true_y = Y.cpu().numpy()

    # Amplified perturbation = (adv - clean) scaled to [0,1] for visualisation.
    diff = (_denorm(Xp) - _denorm(X)).cpu()
    diff = ((diff - diff.amin()) / (diff.amax() - diff.amin() + 1e-9)).permute(0, 2, 3, 1).numpy()

    fig, axes = plt.subplots(4, args.n, figsize=(2.1 * args.n, 9.2))
    row_titles = ["Clean", "FGSM adv", "PGD adv", "PGD perturbation (norm.)"]
    for r, title in enumerate(row_titles):
        axes[r, 0].set_ylabel(title, fontsize=11, rotation=90, labelpad=10)

    for c in range(args.n):
        axes[0, c].imshow(to_image(X [c])); axes[0, c].set_title(CIFAR100_CLASSES[true_y[c]], fontsize=9)
        axes[1, c].imshow(to_image(Xf[c]))
        axes[2, c].imshow(to_image(Xp[c]))
        axes[3, c].imshow(diff[c])
        ok = "ok" if pred_c[c] == true_y[c] else "wrong"
        axes[0, c].set_xlabel(f"pred: {CIFAR100_CLASSES[pred_c[c]]} ({ok})", fontsize=8)
        axes[1, c].set_xlabel(f"pred: {CIFAR100_CLASSES[pred_f[c]]}", fontsize=8)
        axes[2, c].set_xlabel(f"pred: {CIFAR100_CLASSES[pred_p[c]]}", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])

    plt.suptitle(f"FGSM / PGD attacks on ResNet-18, CIFAR-100 (eps = {args.eps*255:.0f}/255)",
                 fontsize=12, y=0.995)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "attack_grid.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
