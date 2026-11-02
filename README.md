# KD & Robustness to Sub-sampling — Medical Point Clouds

Point clouds applied to **medical imaging** with a focus on **Knowledge Distillation (KD)**.
Assigned subject: **Robustness to sub-sampling (classification)**.

> **Status: complete.** Data pipeline, teacher/student baselines (1 and 5 seeds), six
> distillation variants with an augmentation-only control, a robust teacher, paired
> statistics, and an honest verdict: **H1 is refuted** — the robustness comes from training on
> sub-sampled clouds, not from the teacher. [`explain.md`](explain.md) is the plain-language
> walkthrough; the notebook is the narrated (French) version.

## Research question & hypothesis

**RQ.** Does knowledge distillation from a teacher trained on *dense* point clouds make a
lightweight student **more robust to point sub-sampling at inference** for lung-nodule
classification?

**H1.** A *distilled* student degrades more gracefully as test points are removed than the
same student trained from scratch (cross-entropy only).

## Data — why NoduleMNIST3D

**NoduleMNIST3D** (MedMNIST v2): 28³ CT nodule volumes, binary (benign/malignant),
1158/165/310 train/val/test. Chosen because it is **medical & public**, **lightweight**
(laptop-GPU budget), **naturally convertible to point clouds** (intensity-weighted voxel
sampling → `(x,y,z,intensity)` points), and **ideal for sub-sampling** experiments (build a
dense 1024-point cloud, then drop points at test). Class imbalance ~21–25 % positive → we
report **ROC-AUC** and **balanced accuracy** (raw accuracy is misleading) and use
inverse-frequency class weights.

## Architectures — why PointNet

Vanilla **PointNet** (shared MLP + global max-pool, no T-Net) for both teacher and student:
canonical, permutation-invariant, and its single global max-pool makes robustness to
sub-sampling easy to reason about; light enough to train teacher + student + KD variants on a
laptop GPU. **Teacher**: emb 1024 (~0.8M params). **Student**: emb 256 (~54k params) — the
model we want to make robust.

## Protocol

1. Build a **dense 1024-point** cloud per nodule (intensity-weighted voxel sampling, coords
   centred + scaled to the unit ball).
2. Train (light jitter augmentation; some variants also sub-sample during training, see below).
3. **Robustness curve**: evaluate the *same* model while keeping a random subset of
   N ∈ {1024, 512, 256, 128, 64, 32, 16} points, averaged over 5 random sub-samples per N.
4. **5 seeds** per variant; mean ± std, 95 % bootstrap CI, **paired** comparisons per seed
   (seed *s* of a student distils from the teacher of seed *s*).

<p align="center">
  <img src="presentation/assets/pointcloud_subsampling.png" alt="Same nodule point cloud sub-sampled from 1024 down to 16 points" width="100%">
</p>
<p align="center"><em>Same nodule, sub-sampled from dense (1024 pts) to very sparse (16 pts).</em></p>

## Variants (`src/kd.py`)

| variant | teacher | student input during training | loss |
|---|---|---|---|
| `scratch` | – | dense | CE |
| `aug` (**control**) | – | random sub-sample (16–1024, log-uniform) | CE |
| `kd` (Hinton) | dense PointNet, frozen | dense | α·CE + (1−α)·T²·KL |
| `kd_robust` | dense PointNet, sees the **dense** cloud | random sub-sample | α·CE + (1−α)·T²·KL |
| `kd_robust_feat` | as above | random sub-sample | + feature alignment on `g` |
| `kd_robust_rt` | **robust** PointNet (trained as `aug`) | random sub-sample | α·CE + (1−α)·T²·KL |

`aug` sees exactly the same inputs as `kd_robust` without a teacher, so
**`kd_robust − aug` isolates the teacher's contribution**. T = 2, α = 0.7 were chosen on the
validation set (9-point grid, all within 0.83–0.85 val AUC).

## Results (test ROC-AUC, mean over 5 seeds)

| # points | teacher (0.8M) | scratch | **aug** | kd | **kd_robust** | kd_robust_feat | kd_robust_rt |
|---:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1024 | 0.765 | 0.763 | 0.791 | 0.779 | 0.793 | 0.796 | 0.794 |
| 512 | 0.762 | 0.758 | 0.796 | 0.779 | 0.795 | 0.798 | 0.794 |
| 256 | 0.748 | 0.746 | 0.798 | 0.765 | 0.795 | 0.797 | 0.793 |
| 128 | 0.720 | 0.714 | 0.779 | 0.739 | 0.778 | 0.779 | 0.775 |
| 64 | 0.668 | 0.660 | 0.743 | 0.673 | 0.740 | 0.744 | 0.739 |
| 32 | 0.671 | 0.654 | 0.726 | 0.666 | 0.726 | 0.722 | 0.731 |
| 16 | 0.605 | 0.585 | 0.648 | 0.582 | 0.643 | 0.648 | 0.652 |

Seed std is ≈ 0.01–0.03 everywhere (full tables with CIs in `results_*.json`).

<p align="center">
  <img src="robustness_curves_kd.png" alt="Robustness curves of all KD variants vs baselines, 5 seeds" width="100%">
</p>

**Paired AUC differences** (mean over seeds, t-test p, seeds won out of 5):

| comparison | 1024 pts | 128 pts | 64 pts | 16 pts |
|---|:-:|:-:|:-:|:-:|
| kd_robust − scratch | +0.030 (p=.01, 5/5) | +0.064 (p<.01, 5/5) | +0.080 (p<.01, 5/5) | +0.059 (p<.01, 5/5) |
| aug − scratch | +0.028 (p=.07, 4/5) | +0.065 (p<.01, 5/5) | +0.082 (p<.01, 5/5) | +0.063 (p=.01, 5/5) |
| **kd_robust − aug** | **+0.002 (p=.87)** | **−0.000 (p=.90)** | **−0.003 (p=.69)** | **−0.004 (p=.75)** |
| kd_robust_rt − aug | +0.003 (p=.77) | −0.003 (p=.51) | −0.003 (p=.45) | +0.004 (p=.72) |
| teacher_aug − student_aug | −0.009 (p=.38) | −0.005 (p=.60) | −0.015 (p=.08, 0/5) | −0.002 (p=.87) |

## Critical analysis

- **H1 is refuted.** `kd_robust` beats `scratch` by +0.03 → +0.08 AUC on 5/5 seeds — but the
  teacher-free `aug` control does exactly the same (`kd_robust − aug` ≈ 0 at every density).
  The gain is the **sub-sampling augmentation**, not distillation. Hinton KD on dense clouds
  and feature KD add nothing measurable either.
- **A robust teacher does not rescue it.** A 0.8M teacher trained on sub-sampled clouds is
  itself no better than the 54k `aug` student (0/5 seeds at 64 pts), so it has nothing to
  transfer; leaning on it harder (α = 0.3) makes the student *worse* at 16 pts (p = .02).
- **Why:** KD can only transfer what the teacher knows *beyond* the student. On 1158 nodules,
  extra PointNet capacity buys nothing — the teacher overfits rather than learning more.
- **The first-half "surprise" was noise.** With 1 seed the student beat the teacher at
  1024 pts (0.810 vs 0.791); over 5 seeds they are equal (0.770 ± 0.028 vs 0.765 ± 0.008).
- **Side findings.** Sub-sampling regularises (`aug` is better even at 1024 pts). And the
  decision threshold is density-dependent: AUC survives sparsity, but dense-trained models
  predict "benign" for everyone at ≤ 64 pts (balanced accuracy 0.50) while sub-sampling-trained
  ones under-call at 1024 pts — a deployed model needs a per-density calibrated threshold.

**Limits.** Coordinates are scaled to the unit ball, which erases nodule **size** (a strong
malignancy cue) and likely caps every model near AUC 0.8; 310 test nodules × 5 seeds cannot
resolve effects below ~0.01 AUC; only random (not structured) point removal is tested.

## Reproduce

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt   # + a CUDA torch
python prepare_data.py          # rebuilds data/processed_clouds.npz bit-for-bit (seed 0)
python run_half.py              # first half: 1 seed, teacher + student, results.json
python run_seeds.py             # baselines on 5 seeds         -> results_seeds.json
python run_kd.py                # (T, α) sweep + 5 variants × 5 seeds -> results_kd.json
python run_robust_teacher.py    # robust teacher + distilled students -> results_robust_teacher.json
```

Each script also writes its `robustness_curves*.png`. Per-seed checkpoints
(`models/*_s{0..4}.pt`) are regenerated, not versioned.

**Files.** `src/data.py` (volumes → clouds + sub-sampling), `src/models.py` (scalable
PointNet), `src/engine.py` (train/eval, robustness curves, bootstrap CI), `src/kd.py` (all KD
variants + the `aug` control), `notebooks/01_pointclouds_robustness.ipynb` (narrated, FR),
`presentation/` (deck + assets).
