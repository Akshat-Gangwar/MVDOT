# Running MvDOT on NoisyMNIST

These steps go from a fresh clone of this repository to a NoisyMNIST training run. Commands are for Windows PowerShell; on Linux or macOS use `python3`, `/` paths, and `source .venv/bin/activate`.

## 1. Which NoisyMNIST to use

| Option | What it is | Use it for |
|---|---|---|
| **A. Standard NoisyMNIST (recommended)** | The benchmark from Wang et al. (2015) used by MvDOT's baselines (MvCLN, SURE). It has 70,000 two-view samples (784 + 784 features, 10 classes). View 1 is a rotated MNIST digit. View 2 is a *different* image of the same digit with uniform noise added. | Comparing with the MvDOT paper |
| B. Our self-built version | `datasets/prepare_noisymnist.py`. View 1 is the original MNIST digit. View 2 is the *same* image rotated by ±45° with Gaussian noise (σ = 0.2). | Quick experiments only; **not comparable to the paper** |

**Download links for option A:**
- `NoisyMNIST.mat` (458 MB), as a direct file: https://drive.google.com/file/d/1qdFoSvkK_LuUwSbCnq_ItNuM0tZKV78v/view
- The same file inside the full XLearning-SCU dataset folder (it also has `NoisyMNIST-30000.mat`, Caltech101 and others): https://drive.google.com/drive/folders/1WFbxX1X_pNJX0bDRkbF577mRrviIcyKe
- Baidu mirror: https://pan.baidu.com/s/1NdgRH3k9Pq9SQjrorWSEeg (password `rqv4`)
- Where these links come from: the MvCLN README, https://github.com/XLearning-SCU/2021-CVPR-MvCLN
- The dataset's original paper: Wang, Arora, Livescu, Bilmes, *On Deep Multi-View Representation Learning*, ICML 2015 (https://arxiv.org/abs/1602.01024)

`NoisyMNIST.mat` stores Wang et al.'s train/tune/test split:

| Split | View 1 | View 2 | Labels |
|---|---|---|---|
| Train | `X1` (50000 × 784) | `X2` (50000 × 784) | `trainLabel` |
| Tune | `XV1` (10000 × 784) | `XV2` (10000 × 784) | `tuneLabel` |
| Test | `XTe1` (10000 × 784) | `XTe2` (10000 × 784) | `testLabel` |

The converter in step 4 joins the three splits into one set of 70,000 samples, as in the MvDOT paper's Table 1.

## 2. Clone the repository

The history contains a Git LFS pointer to an old self-built `datasets/noisymnist.pt` whose contents were never uploaded. Skip LFS downloads when cloning, or the checkout fails on that file:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/Akshat-Gangwar/MVDOT.git
cd MVDOT
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
```

After cloning, `datasets\noisymnist.pt` is a small text placeholder, not data. Don't train on it.

## 3. Set up Python

Python 3.12 was used. `requirements.txt` doesn't list PyTorch, so install it separately (the CPU build is enough):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision
pip install -r requirements.txt
python -m pytest tests -q
```

All tests should pass (one is skipped).

## 4. Get the data

### Option A: standard NoisyMNIST (recommended)

Download `NoisyMNIST.mat` with a browser from the link above and save it as `datasets\raw\NoisyMNIST.mat`. Or download it from the command line:

```powershell
pip install gdown
New-Item -ItemType Directory -Force datasets\raw | Out-Null
gdown 1qdFoSvkK_LuUwSbCnq_ItNuM0tZKV78v -O datasets\raw\NoisyMNIST.mat
```

Convert it to this repository's format. The pixels are already in [0, 1], so turn per-feature scaling off:

```powershell
python datasets\prepare_mat_views.py --mat datasets\raw\NoisyMNIST.mat --output datasets\noisymnist_standard.pt --scale none
```

The script should print `samples=70000 dims=[784, 784] clusters=10`. Rows are shuffled once (seed 0), because the training code treats the first rows as the aligned ones.

### Option B: our self-built version

```powershell
python datasets\prepare_noisymnist.py
```

This downloads MNIST through torchvision into `datasets\raw\` and writes `datasets\noisymnist.pt`, which replaces the LFS placeholder from step 2.

### Disk and memory

| Item | Size |
|---|---|
| Downloaded `.mat` | 458 MB |
| Converted `.pt` | about 440 MB |
| Peak RAM during conversion | about 2 GB |

`.gitignore` excludes `*.pt` and `datasets\raw\`, so neither file gets committed. You can delete the `.mat` after converting.

## 5. Smoke test (a few minutes)

Check that everything runs end to end before starting a long run:

```powershell
python scripts\train_paper_mvdot.py --data datasets\noisymnist_standard.pt --experiment-dir experiments\noisymnist_smoke --aligned-rate 0.5 --warmup-epochs 1 --epochs 1 --batch-size 256 --max-train-batches 5 --max-init-samples 4096 --skip-evaluation --no-checkpoint
```

`--experiment-dir` must be a new or empty folder. Each run writes `metrics.csv` there, plus a log if you redirect the output.

## 6. Full run

These are the settings that work best on CUB and Caltech-5V: paired barycenter initialisation, 10 k-means restarts, and `plan` bandwidth.

```powershell
python scripts\train_paper_mvdot.py --data datasets\noisymnist_standard.pt --experiment-dir experiments\noisymnist_rate0.5_s42 --aligned-rate 0.5 --seed 42 --batch-size 256 --warmup-epochs 10 --epochs 100 --posterior-bandwidth plan --kmeans-restarts 10 --center-init paired --no-checkpoint
```

- **Aligned rate.** Change `--aligned-rate` to `1.0`, `0.5` or `0.0`. At `0.0` there are no known pairs, and the paired initialisation falls back to matching clusters by geometry (see `PAPER_IMPLEMENTATION_NOTES.md`).
- **Paper-faithful baseline.** Replace `--center-init paired --kmeans-restarts 10` with `--center-init stacked --kmeans-restarts 1`.
- **Warm-up length.** `--warmup-epochs 10` is about 2,700 optimiser steps on 70,000 samples, far more than CUB's 200 epochs (400 steps). These NoisyMNIST settings haven't been tuned.
- **Checkpoints.** Keep `--no-checkpoint` unless you need model files; each checkpoint is tens of MB.
- **Runtime.** This is much heavier than CUB. Each epoch solves a sparse matching over the 35,000 unaligned samples (at rate 0.5) and evaluates on all 70,000. On a laptop CPU, expect several hours per 100-epoch run. A CUDA GPU helps the network parts, via `--device cuda` with a CUDA build of PyTorch.

## 7. Reading the results

`metrics.csv` has one row per epoch: losses, `acc`/`nmi`/`ari`, per-reference-view scores (`acc_ref0`, `acc_ref1`), and label-only diagnostics such as `matching_same_label_mass`. Labels are only used for scoring, never in training. Report the mean of the last 10 epochs, averaged over several seeds, not the best single epoch.

MvDOT paper targets for NoisyMNIST (Table 3):

| Aligned rate | ACC | NMI | ARI |
|---|---|---|---|
| 1.0 | 99.54 | 98.51 | 98.99 |
| 0.5 | 97.60 | 93.36 | 94.81 |
| 0.0 | 63.04 | 53.74 | 46.16 |
