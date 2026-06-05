"""
Headless training of the victim ResNet-18 on CIFAR-100 (no Streamlit).
Checkpoints to weights/victim_resnet18_cifar100.pth every epoch.

    python adv_app/train_victim.py --epochs 30
"""
import os
import sys
import time
import argparse

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from models.classifier import (build_resnet18_cifar100, get_device,
                                CIFAR100_MEAN, CIFAR100_STD)

HERE      = os.path.dirname(os.path.abspath(__file__))
WEIGHTS   = os.path.join(HERE, "weights", "victim_resnet18_cifar100.pth")
DATA_ROOT = os.path.join(HERE, "data")


def get_loaders(batch):
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR100_MEAN, CIFAR100_STD)])
    tr = torchvision.datasets.CIFAR100(DATA_ROOT, train=True,  download=True, transform=train_tf)
    te = torchvision.datasets.CIFAR100(DATA_ROOT, train=False, download=True, transform=test_tf)
    return (DataLoader(tr, batch, shuffle=True,  num_workers=0, pin_memory=True),
            DataLoader(te, batch, shuffle=False, num_workers=0, pin_memory=True))


@torch.no_grad()
def test_acc(model, loader, device):
    model.eval(); correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += model(x).argmax(1).eq(y).sum().item(); total += y.size(0)
    return 100 * correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch",  type=int, default=128)
    args = ap.parse_args()

    device = get_device()
    print(f"device: {device} "
          f"({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)

    tr, te = get_loaders(args.batch)
    model = build_resnet18_cifar100().to(device)
    crit  = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt   = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                            weight_decay=5e-4, nesterov=True)
    sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
    os.makedirs(os.path.dirname(WEIGHTS), exist_ok=True)

    best = 0.0
    for ep in range(args.epochs):
        model.train(); t0 = time.time()
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        sch.step()
        acc = test_acc(model, te, device)
        torch.save(model.state_dict(), WEIGHTS)        # checkpoint every epoch
        best = max(best, acc)
        print(f"epoch {ep+1:>3}/{args.epochs}  test_acc {acc:6.2f}  "
              f"best {best:6.2f}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"DONE  best_acc={best:.2f}  weights={WEIGHTS}", flush=True)


if __name__ == "__main__":
    main()
