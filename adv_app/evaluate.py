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
from models.baseline_defenses import BASELINES, _denorm

HERE      = os.path.dirname(os.path.abspath(__file__))
WEIGHTS   = os.path.join(HERE, "weights", "victim_resnet18_cifar100.pth")
DATA_ROOT = os.path.join(HERE, "data")


def accuracy(model, X, Y, device, batch):
    correct = 0
    with torch.no_grad():
        for xb, yb in zip(X.split(batch), Y.split(batch)):
            correct += model(xb.to(device)).argmax(1).eq(yb.to(device)).sum().item()
    return 100 * correct / len(Y)


def psnr_ssim(X_ref: torch.Tensor, X_adv: torch.Tensor) -> tuple[float, float]:
    """Mean PSNR (dB) and SSIM between two batches in normalised space.
    Both are computed in raw [0,1] pixel space."""
    a = _denorm(X_ref).clamp(0, 1)
    b = _denorm(X_adv).clamp(0, 1)
    mse  = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    psnr = (10 * torch.log10(1.0 / mse)).mean().item()
    # SSIM (Wang 2004) on luminance with 8x8 mean window -- a lightweight
    # implementation sufficient for ranking defenses.
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    a_y = (0.299 * a[:, 0] + 0.587 * a[:, 1] + 0.114 * a[:, 2]).unsqueeze(1)
    b_y = (0.299 * b[:, 0] + 0.587 * b[:, 1] + 0.114 * b[:, 2]).unsqueeze(1)
    k = torch.ones(1, 1, 8, 8, device=a.device) / 64.0
    mu_a  = torch.nn.functional.conv2d(a_y, k);  mu_b = torch.nn.functional.conv2d(b_y, k)
    sa    = torch.nn.functional.conv2d(a_y * a_y, k) - mu_a ** 2
    sb    = torch.nn.functional.conv2d(b_y * b_y, k) - mu_b ** 2
    sab   = torch.nn.functional.conv2d(a_y * b_y, k) - mu_a * mu_b
    ssim  = ((2 * mu_a * mu_b + C1) * (2 * sab + C2) /
             ((mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2)))
    return psnr, ssim.mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset",        type=int,   default=256)
    ap.add_argument("--purify-batch",  type=int,   default=16)
    ap.add_argument("--eps",           type=float, default=8 / 255)
    ap.add_argument("--t-start",       type=int,   default=170)
    ap.add_argument("--clean-only",    action="store_true", help="sanity check: clean accuracy only")
    ap.add_argument("--attacks-only",  action="store_true", help="skip diffusion purification (fast)")
    ap.add_argument("--autoattack",    action="store_true",
                    help="run the AutoAttack suite (APGD-CE/APGD-DLR/FAB/Square) on the "
                         "victim and on MimicDiffusion purification, then exit")
    ap.add_argument("--aa-version",    default="standard", choices=["standard", "plus", "rand"],
                    help="AutoAttack version (default: standard)")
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

    # ---- AutoAttack (Croce & Hein 2020): parameter-free robustness benchmark ----
    if args.autoattack:
        from models.autoattack_eval import run_autoattack
        from models.baseline_defenses import _denorm
        X01 = _denorm(X).clamp(0, 1)          # AutoAttack works in raw [0,1] pixel space
        print(f"\n--- AutoAttack [{args.aa_version}] on victim (eps=8/255, L_inf) ---", flush=True)
        X_aa, aa_acc = run_autoattack(model, X01, Y, eps=args.eps, device=device,
                                      version=args.aa_version, batch_size=b * 4)
        print(f"\n[AA] victim robust accuracy : {aa_acc:6.2f}%", flush=True)

        # Adaptive setting: does MimicDiffusion purification survive AutoAttack?
        from models.purification import build_purifier
        print("    loading MimicDiffusion (google/ddpm-cifar10-32)...", flush=True)
        purifier = build_purifier(device, lam=0.8)
        mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1)
        std  = torch.tensor(CIFAR100_STD,  device=device).view(1, 3, 1, 1)
        correct = 0
        for xb, yb in zip(X_aa.split(b), Y.split(b)):
            with torch.no_grad():
                xn  = ((xb.to(device) - mean) / std)
                pur = purifier.purify(xn, t_start=args.t_start)
                correct += model(pur).argmax(1).eq(yb.to(device)).sum().item()
            torch.cuda.empty_cache()
        aa_pur = 100.0 * correct / len(Y)
        print(f"[AA] purified robust acc.   : {aa_pur:6.2f}%   "
              f"(recovery {aa_pur - aa_acc:+.2f}pp)", flush=True)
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

    # ---- Baseline (input-transformation) defenses on FGSM and PGD adv. ----
    # These are cheap, classical defenses; useful as a sanity floor for the
    # diffusion-based purifier later on.
    print("\n--- Baseline input-transformation defenses ---", flush=True)
    psnr_f, ssim_f = psnr_ssim(X, Xf)
    psnr_p, ssim_p = psnr_ssim(X, Xp)
    print(f"    image fidelity (vs clean): FGSM adv PSNR {psnr_f:.2f} dB SSIM {ssim_f:.3f} | "
          f"PGD adv PSNR {psnr_p:.2f} dB SSIM {ssim_p:.3f}", flush=True)

    baseline_rows = []                                # for the final table
    for name, defense in BASELINES.items():
        Xf_def = torch.cat([defense(xb.to(device)).cpu() for xb in Xf.split(b)])
        Xp_def = torch.cat([defense(xb.to(device)).cpu() for xb in Xp.split(b)])
        a_f = accuracy(model, Xf_def, Y, device, b)
        a_p = accuracy(model, Xp_def, Y, device, b)
        psf, ssf = psnr_ssim(X, Xf_def)
        psp, ssp = psnr_ssim(X, Xp_def)
        print(f"  {name:<28}  FGSM+def {a_f:6.2f}%  PGD+def {a_p:6.2f}%  "
              f"PSNR(F/P) {psf:.1f}/{psp:.1f}  SSIM(F/P) {ssf:.3f}/{ssp:.3f}", flush=True)
        baseline_rows.append((name, a_f, a_p))

    if args.attacks_only:
        print("\n==================== RESULTS (eps=8/255, n={}, no diffusion) ====================".format(len(Y)), flush=True)
        print(f"{'defense':<28}{'FGSM+def':>11}{'PGD+def':>11}", flush=True)
        print(f"{'(none)':<28}{fgsm:>10.2f}%{pgd:>10.2f}%", flush=True)
        for name, af, ap in baseline_rows:
            print(f"{name:<28}{af:>10.2f}%{ap:>10.2f}%", flush=True)
        print(f"\nClean accuracy (no attack, no defense): {clean:.2f}%", flush=True)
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
