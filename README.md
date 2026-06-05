# Adversarial Robustness: Attacks and Diffusion-Based Purification

White-box adversarial attacks against a ResNet-18 image classifier on
CIFAR-100, paired with a **diffusion-based purification** defense that
reproduces *MimicDiffusion* (Yang et al., arXiv 2312.04802).

The flagship code lives in `adv_app/`. The `legacy/` folder holds an
earlier course-project iteration (heuristic per-noise-type cleaners under a
Streamlit UI) that this project grew out of.

## What's here

| Component                | Where                                |
|--------------------------|--------------------------------------|
| ResNet-18 victim (CIFAR-100) | `adv_app/models/classifier.py`   |
| FGSM (multi-restart)     | `adv_app/models/attacks.py`          |
| PGD (random-start)       | `adv_app/models/attacks.py`          |
| MimicDiffusion purifier  | `adv_app/models/purification.py`     |
| Streamlit demo (train / attack / purify) | `adv_app/app.py`     |
| Headless evaluation CLI  | `adv_app/evaluate.py`                |

## Method

- **Attacks** operate in normalised pixel space with box constraints to
  keep decoded pixels in `[0, 1]`.
  - **FGSM** runs *n* random restarts and returns the strongest;
    single-step FGSM is the n=1 case.
  - **PGD** is iterative, with α = ε/4 and an optional random start.
- **Purification** runs a reverse DDPM loop over a pretrained
  `google/ddpm-cifar10-32` prior. Within a `[step_s, step_e]` window we add
  Manhattan-distance guidance — both *long-range* (`sign(x_adv - x̂_0)`)
  and *short-range* (`sign(x_adv - x_t)`) — to bias the denoiser toward
  reconstructions close to the (unknown) clean image. See
  `adv_app/models/purification.py` for the schedule and the algorithm.

## Results

Headless evaluation: `python adv_app/evaluate.py --subset 256 --attacks-only`

ResNet-18 victim, CIFAR-100 test split, ε = 8/255:

| Stage                              | Accuracy | Δ vs clean |
|------------------------------------|---------:|-----------:|
| Clean                              | 76.95%   | —          |
| FGSM (5 random restarts)           |  6.64%   |  −70.3 pp  |
| PGD (20 steps, random start)       |  0.00%   |  −76.9 pp  |

PGD reduces top-1 accuracy to 0% — the standard "model fully fooled"
result that motivates the purification defense. The full pipeline
(`evaluate.py` without `--attacks-only`) adds FGSM + Purify and
PGD + Purify rows; running it requires downloading the DDPM prior
(~80 MB) and roughly 20–30 minutes on a small consumer GPU.

## Reproducing

```bash
pip install -r adv_app/requirements.txt
# place a trained ResNet-18 victim at adv_app/weights/victim_resnet18_cifar100.pth
python adv_app/evaluate.py --subset 256 --attacks-only    # fast: attacks only
python adv_app/evaluate.py --subset 256                   # full: attacks + purify
streamlit run adv_app/app.py                              # interactive UI
```

CIFAR-100 downloads automatically on first run; the DDPM prior is pulled
from HuggingFace Hub on first purification call.
