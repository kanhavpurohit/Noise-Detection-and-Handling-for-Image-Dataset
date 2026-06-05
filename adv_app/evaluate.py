"""
Headless adversarial-robustness evaluation (no Streamlit).

Pipeline on a fixed CIFAR-100 test subset (seed=42), epsilon = 8/255:
    Clean -> FGSM -> FGSM+Purify -> PGD -> PGD+Purify
Purification: MimicDiffusion (backbone google/ddpm-cifar10-32).

    python adv_app/evaluate.py --subset 256 --purify-batch 16
"""
import os
import argparse
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from models.classifier import (build_resnet18_cifar100, get_device,
                                CIFAR100_MEAN, CIFAR100_STD)
from models.attacks import fgsm_attack, pgd_attack

HERE      = os.path.dirname(os.path.abspath(__file__))
WEIGHTS   = os.path.join(HERE, "weights", "victim_resnet18_cifar100.pth")
DATA_ROOT = os.path.join(HERE, "data")


def accuracy(model, X, Y, device, batch):
    correct = 0
    with torch.no_grad():
        for xb, yb in zip(X.split(batch), Y.split(batch)):
            correct += model(xb.to(device)).argmax(1).eq(yb.to(device)).sum().item()
    return 100 * correct / len(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset",        type=int,   default=256)
    ap.add_argument("--purify-batch",  type=int,   default=16)
    ap.add_argument("--eps",           type=float, default=8 / 255)
    ap.add_argument("--t-start",       type=int,   default=150)
    ap.add_argument("--clean-only",    action="store_true", help="sanity check: clean accuracy only")
    ap.add_argument("--attacks-only",  action="store_true", help="skip diffusion purification (fast)")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = get_device()
    print(f"device: {device}", flush=True)

    model = build_resnet18_cifar100().to(device)
    state = torch.load(WEIGHTS, map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
    test_ds = torchvision.datasets.CIFAR100(DATA_ROOT, train=False, download=True, transform=test_tf)
    idx = np.random.default_rng(42).choice(len(test_ds), args.subset, replace=False).tolist()
    loader = DataLoader(Subset(test_ds, idx), batch_size=args.purify_batch, shuffle=False)

    X = torch.cat([x for x, _ in loader])
    Y = torch.cat([y for _, y in loader])
    b = args.purify_batch
    eps = args.eps / min(CIFAR100_STD)

    clean = accuracy(model, X, Y, device, b)
    print(f"[1] clean                : {clean:6.2f}%  (n={len(Y)})", flush=True)
    if args.clean_only:
        return

    # FGSM
    Xf = torch.cat([fgsm_attack(model, xb.to(device), yb.to(device),
                                epsilon=eps, n_restarts=5, device=device).cpu()
                    for xb, yb in zip(X.split(b), Y.split(b))])
    fgsm = accuracy(model, Xf, Y, device, b)
    print(f"[2] FGSM (eps=8/255, x5)  : {fgsm:6.2f}%", flush=True)

    # PGD
    Xp = torch.cat([pgd_attack(model, xb.to(device), yb.to(device),
                               epsilon=eps, alpha=eps / 4, steps=20,
                               random_start=True, device=device).cpu()
                    for xb, yb in zip(X.split(b), Y.split(b))])
    pgd = accuracy(model, Xp, Y, device, b)
    print(f"[3] PGD (eps=8/255, 20it) : {pgd:6.2f}%", flush=True)

    if args.attacks_only:
        print("\n==================== RESULTS (eps=8/255, n={}, attacks-only) ====================".format(len(Y)), flush=True)
        print(f"{'stage':<24}{'accuracy':>10}{'vs clean':>10}", flush=True)
        for name, a in [("Clean", clean), ("FGSM", fgsm), ("PGD", pgd)]:
            print(f"{name:<24}{a:>9.2f}%{a-clean:>+9.2f}", flush=True)
        return

    # Purification
    from models.purification import build_purifier
    print("    loading MimicDiffusion (google/ddpm-cifar10-32)...", flush=True)
    purifier = build_purifier(device, lam=0.8)

    def purify_acc(advX, tag):
        correct = 0
        for xb, yb in zip(advX.split(b), Y.split(b)):
            with torch.no_grad():
                pur = purifier.purify(xb.to(device), t_start=args.t_start)
                correct += model(pur).argmax(1).eq(yb.to(device)).sum().item()
            torch.cuda.empty_cache()
        acc = 100 * correct / len(Y)
        print(f"    {tag}: {acc:6.2f}%", flush=True)
        return acc

    fgsm_pur = purify_acc(Xf, "[4] FGSM + Purify        ")
    pgd_pur  = purify_acc(Xp, "[5] PGD + Purify         ")

    print("\n==================== RESULTS (eps=8/255, n={}) ====================".format(len(Y)), flush=True)
    print(f"{'stage':<24}{'accuracy':>10}{'vs clean':>10}", flush=True)
    rows = [("Clean", clean, 0.0), ("FGSM", fgsm, fgsm-clean),
            ("FGSM + Purify", fgsm_pur, fgsm_pur-clean),
            ("PGD", pgd, pgd-clean), ("PGD + Purify", pgd_pur, pgd_pur-clean)]
    for name, a, d in rows:
        print(f"{name:<24}{a:>9.2f}%{d:>+9.2f}", flush=True)
    print(f"\nrecovery: FGSM {fgsm_pur-fgsm:+.2f}pp   PGD {pgd_pur-pgd:+.2f}pp", flush=True)


if __name__ == "__main__":
    main()
