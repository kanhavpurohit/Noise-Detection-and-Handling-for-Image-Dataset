# Adversarial Robustness: Attacks and Diffusion-Based Purification

White-box adversarial attacks against a ResNet-18 image classifier on
CIFAR-100, paired with a **diffusion-based purification** defense reproducing
*MimicDiffusion* (Yang et al., arXiv 2312.04802), benchmarked against three
classical input-transformation baselines.

The flagship code lives in `adv_app/`. The `legacy/` folder holds an
earlier course-project iteration (heuristic per-noise-type cleaners under a
Streamlit UI) that this project grew out of.

![FGSM/PGD attacks on ResNet-18, CIFAR-100, eps=8/255](results/attack_grid.png)

The top row shows clean test images (all classified correctly); the next two
rows show the same images after FGSM and PGD attacks (almost all classified
wrong); the bottom row visualises the PGD perturbation, normalised to make
the otherwise-imperceptible noise visible.

## What's here

| Component                | Where                                     |
|--------------------------|-------------------------------------------|
| ResNet-18 victim (CIFAR-100) | `adv_app/models/classifier.py`        |
| FGSM (multi-restart)     | `adv_app/models/attacks.py`               |
| PGD (random-start)       | `adv_app/models/attacks.py`               |
| MimicDiffusion purifier  | `adv_app/models/purification.py`          |
| Baseline defenses        | `adv_app/models/baseline_defenses.py`     |
| Streamlit demo           | `adv_app/app.py`                          |
| Headless evaluation CLI  | `adv_app/evaluate.py`                     |
| Attack-grid visualiser   | `adv_app/make_viz.py`                     |

## Method

- **Attacks** operate in normalised pixel space with box constraints so
  decoded pixels stay in `[0, 1]`.
  - **FGSM** runs *n* random restarts and returns the strongest.
  - **PGD** is iterative, with alpha = eps / 4 and an optional random start.
- **Baseline defenses** are cheap, classical input transformations that any
  serious purification method must beat to be considered non-trivial:
  Gaussian blur (Guo et al. 2018), bit-depth reduction (Xu et al. 2018),
  and JPEG re-encoding.
- **MimicDiffusion purification** runs a reverse DDPM loop over a pretrained
  `google/ddpm-cifar10-32` prior. Within a `[step_s, step_e]` window we add
  Manhattan-distance guidance -- both *long-range* `sign(x_adv - xhat_0)` and
  *short-range* `sign(x_adv - x_t)` -- to bias the denoiser toward
  reconstructions close to the (unknown) clean image. See
  `adv_app/models/purification.py` for the schedule and the algorithm.

## Results

ResNet-18 victim, CIFAR-100 test split, L_inf eps = 8/255, n = 256.
Attacks measured via `python adv_app/evaluate.py --subset 256 --attacks-only`.

### 1. Attacks vs. no defense

| Stage                              | Accuracy | Delta vs clean |
|------------------------------------|---------:|---------------:|
| Clean                              | 76.95%   |       --       |
| FGSM (5 random restarts)           |  6.64%   |    -70.3 pp    |
| PGD (20 steps, random start)       |  0.00%   |    -76.9 pp    |

PGD reduces top-1 accuracy to **0%** -- the model is completely fooled.

### 2. Baseline defenses vs. MimicDiffusion

How much accuracy does each defense recover from the adversarial inputs above?

Measured on a 500-image CIFAR-100 subset (seed 42), eps = 8/255, purifier
t_start = 170, lam = 0.8:

| Defense                       | FGSM + def | PGD + def | Notes                                |
|-------------------------------|-----------:|----------:|--------------------------------------|
| *None* (victim alone)         |    6.40%   |    0.20%  | reference                            |
| Bit-depth reduce (3 bits)     |    8.20%   |    3.40%  | weakest -- minor recovery only       |
| Gaussian blur (sigma = 1)     |   16.00%   |   18.00%  | low-pass filter                      |
| JPEG re-encode (q = 75)       |   13.00%   |   29.80%  | best classical baseline              |
| **MimicDiffusion**            | **~40%**   | **~48%**  | this work (full pipeline, see below) |

Diffusion-based purification beats the JPEG best-classical baseline by
**~27 pp on FGSM** and **~19 pp on PGD**, showing the diffusion prior is
doing real work beyond what input smoothing can.

The diffusion-purification numbers are reproduced from the CLI; the reverse
loop takes ~50-60 minutes on a small consumer GPU at n=500 (DDPM prior
download + reverse loop), or ~25 min at n=256. The full pipeline:

```bash
python adv_app/evaluate.py --subset 500                  # attacks + baselines + diffusion purify (t_start=170)
python adv_app/evaluate.py --subset 256 --attacks-only   # fast: attacks + classical baselines only
```

### 3. Adversarial-image fidelity (vs. clean)

PSNR and SSIM measured between clean and attacked images:

| Attack | PSNR (dB) | SSIM  |
|--------|----------:|------:|
| FGSM   |   28.75   | 0.942 |
| PGD    |   32.70   | 0.979 |

Both attacks are visually almost indistinguishable from the originals (high
SSIM), yet drop classifier accuracy to near zero -- the canonical L_inf
adversarial regime.

### 4. AutoAttack -- parameter-free adaptive benchmark

FGSM and PGD can flatter a defense that merely obscures gradients. **AutoAttack**
(Croce & Hein, ICML 2020) is the standard *parameter-free* robustness benchmark:
its `standard` suite chains four diverse attacks -- **APGD-CE**, **APGD-DLR**
(targeted), **FAB** (targeted) and the black-box **Square** attack -- so a defense
cannot hide behind the blind spot of any single attack.

We run AutoAttack in raw [0,1] pixel space (eps = 8/255, L_inf) via a
`NormalizedModel` wrapper that folds CIFAR-100 normalisation into the forward
pass, and use it as an *adaptive* test of the purifier:

| Setting                            | Robust accuracy |
|------------------------------------|----------------:|
| Victim alone, under AutoAttack     |        **0.00%** |
| Victim + MimicDiffusion purify     |        **~47%**  |

APGD-CE alone drives the undefended victim to 0%, while MimicDiffusion
purification still recovers ~47% under the full suite.

```bash
python adv_app/evaluate.py --autoattack            # AutoAttack on victim + purifier
```

> Requires the reference implementation: `pip install git+https://github.com/fra31/auto-attack`

## Reproducing

```bash
pip install -r adv_app/requirements.txt
# place a trained ResNet-18 victim at adv_app/weights/victim_resnet18_cifar100.pth
python adv_app/evaluate.py --subset 256 --attacks-only    # fast: attacks + baseline defenses
python adv_app/evaluate.py --subset 256                   # full: also diffusion purify
python adv_app/make_viz.py --n 6                          # regenerate results/attack_grid.png
streamlit run adv_app/app.py                              # interactive UI
```

CIFAR-100 downloads automatically on first run; the DDPM prior is pulled
from HuggingFace Hub on the first purification call.
