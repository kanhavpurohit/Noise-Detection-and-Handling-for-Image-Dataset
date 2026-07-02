"""
AutoAttack evaluation (Croce & Hein, ICML 2020).

AutoAttack is the standard *parameter-free* robustness benchmark. The standard
suite chains four diverse attacks so that a defense cannot look robust by
exploiting the weakness of any single attack (e.g. gradient masking):

  - APGD-CE   : Auto-PGD on the cross-entropy loss
  - APGD-DLR  : Auto-PGD (targeted) on the Difference-of-Logits-Ratio loss
  - FAB       : Fast Adaptive Boundary attack (targeted)
  - Square    : a query-efficient black-box / score-based attack

We use the reference implementation from https://github.com/fra31/auto-attack
(`version="standard"` = apgd-ce, apgd-t, fab-t, square).

The victim ResNet-18 expects *normalised* inputs, but AutoAttack operates in
raw [0,1] pixel space (where L_inf eps = 8/255 is defined). `NormalizedModel`
folds the CIFAR-100 normalisation into the forward pass so AutoAttack can
perturb genuine pixels while the classifier still sees normalised tensors.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.classifier import CIFAR100_MEAN, CIFAR100_STD


class NormalizedModel(nn.Module):
    """Wrap a classifier so it accepts images in raw [0,1] pixel space.

    AutoAttack clips perturbations to the [0,1] cube; this wrapper applies the
    CIFAR-100 mean/std normalisation internally so the underlying victim sees
    exactly what it was trained on."""

    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__()
        self.model = model
        mean = torch.tensor(CIFAR100_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR100_STD, device=device).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)


def run_autoattack(
    model: nn.Module,
    X01: torch.Tensor,
    Y: torch.Tensor,
    eps: float,
    device: torch.device,
    version: str = "standard",
    batch_size: int = 64,
):
    """Run AutoAttack on raw [0,1] images.

    Parameters
    ----------
    model   : victim classifier expecting *normalised* inputs
    X01     : clean images in [0,1] pixel space, shape (N, 3, 32, 32)
    Y       : ground-truth labels
    eps     : L_inf radius in pixel space (e.g. 8/255)
    version : "standard" (apgd-ce, apgd-t, fab-t, square) or "plus"

    Returns
    -------
    X_adv   : adversarial images in [0,1]
    robust_acc : top-1 accuracy (%) of the victim on X_adv
    """
    from autoattack import AutoAttack

    wrapped = NormalizedModel(model, device).to(device).eval()
    adversary = AutoAttack(wrapped, norm="Linf", eps=eps, version=version,
                           device=device, verbose=True)

    X01 = X01.to(device)
    Y = Y.to(device)
    X_adv = adversary.run_standard_evaluation(X01, Y, bs=batch_size)

    with torch.no_grad():
        correct = 0
        for xb, yb in zip(X_adv.split(batch_size), Y.split(batch_size)):
            correct += wrapped(xb).argmax(1).eq(yb).sum().item()
    robust_acc = 100.0 * correct / len(Y)
    return X_adv.cpu(), robust_acc
