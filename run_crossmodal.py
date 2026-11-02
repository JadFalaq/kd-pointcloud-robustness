"""Cross-modal KD: a 3D CNN teacher on the voxel grid -> the PointNet student on point clouds.

run_kd.py / run_robust_teacher.py refuted H1 because no PointNet teacher knew more than the
student. The voxel grid keeps information the clouds lose (nodule size, full intensity field),
so a 3D CNN teacher is genuinely stronger. Question: does distilling it help the student,
and in particular its robustness to sub-sampling, beyond the `aug` control?

1. Train the CNN teacher on each seed (flip/rot90 augmentation, same selection rule as run_seeds).
2. Small (T, alpha) sweep for kd_robust_cm on the VALIDATION set, seed 0.
3. Students on every seed, all with the same selection rule (mean val AUC over VAL_NS):
   aug (control, retrained here), kd_cm (dense input), kd_robust_cm, kd_robust_cm_feat.
4. Paired comparisons per seed against aug.

    python run_crossmodal.py            # ~15 min on an RTX 5060 laptop GPU
"""
import sys, json, time, argparse, itertools; sys.path.insert(0, "src")
import numpy as np, torch
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data import NoduleCloudDataset
from models import student as make_student, n_params
from cnn3d import CNN3D, VolumeDataset, to_volume_tensor
from kd import train_kd, val_score
from engine import train_model, evaluate, robustness_curve_multi, bootstrap_ci, DEVICE

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--draws", type=int, default=5)
ap.add_argument("--no-sweep", action="store_true", help="skip the sweep, use T=2, alpha=0.5")
args = ap.parse_args()

NS = [1024, 512, 256, 128, 64, 32, 16]
VAL_NS = (1024, 128, 32)
print("device:", DEVICE)
d = np.load("data/processed_clouds.npz")
raw = np.load("data/nodulemnist3d.npz")
for s in ["train", "val", "test"]:   # clouds were built in volume order: same index = same nodule
    assert (raw[f"{s}_labels"].ravel() == d[f"{s}_labels"]).all()
yb = d["train_labels"]; cw = [len(yb) / (2 * np.bincount(yb)[c]) for c in [0, 1]]
train_vols = to_volume_tensor(raw["train_images"])


def ds(split, seed, train=False, with_vol=False):
    return NoduleCloudDataset(d[f"{split}_clouds"], d[f"{split}_labels"], train=train, seed=seed,
                              volumes=train_vols if with_vol else None)


def vds(split, seed, train=False):
    return VolumeDataset(raw[f"{split}_images"], d[f"{split}_labels"], train=train, seed=seed)


def fit(mode, seed, teacher=None, **kw):
    torch.manual_seed(seed); np.random.seed(seed)
    return train_kd(make_student(), ds("train", seed, True, with_vol=teacher is not None), ds("val", seed),
                    teacher=teacher, mode=mode, epochs=args.epochs, class_weight=cw, val_ns=VAL_NS,
                    seed=seed, log=False, **kw)


# 1. teachers
teachers, teacher_test = [], []
for seed in range(args.seeds):
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time(); t = CNN3D()
    train_model(t, vds("train", seed, True), vds("val", seed), epochs=args.epochs, class_weight=cw, log=False)
    torch.save(t.state_dict(), f"models/teacher_cnn3d_s{seed}.pt")
    teachers.append(t); teacher_test.append(evaluate(t, vds("test", seed)))
    print(f"seed {seed} teacher_cnn3d ({time.time()-t0:4.0f}s, {n_params(t):,} params) test "
          + " ".join(f"{k} {v:.3f}" for k, v in teacher_test[-1].items()))

# 2. hyper-parameter sweep on validation (never touches the test set)
T, ALPHA = 2.0, 0.5
sweep = []
if not args.no_sweep:
    print("\n=== (T, alpha) sweep for kd_robust_cm on val, seed 0 ===")
    for T_, a_ in itertools.product([2.0, 4.0, 8.0], [0.3, 0.5, 0.7]):
        m = fit("kd_robust", 0, teachers[0], T=T_, alpha=a_)
        v = val_score(m, ds("val", 0), VAL_NS)
        sweep.append({"T": T_, "alpha": a_, "val_auc": v}); print(f"  T={T_:<4} alpha={a_:<4} val auc {v:.3f}")
    best = max(sweep, key=lambda r: r["val_auc"]); T, ALPHA = best["T"], best["alpha"]
print(f"using T={T}, alpha={ALPHA}")

# 3. students
VARIANTS = {
    "student_aug":              dict(mode="aug"),
    "student_kd_cm":            dict(mode="kd", T=T, alpha=ALPHA),
    "student_kd_robust_cm":     dict(mode="kd_robust", T=T, alpha=ALPHA),
    "student_kd_robust_cm_feat": dict(mode="kd_robust", T=T, alpha=ALPHA, feat_w=1.0),
}
runs = {name: [] for name in VARIANTS}
for seed in range(args.seeds):
    for name, kw in VARIANTS.items():
        t0 = time.time()
        m = fit(seed=seed, teacher=teachers[seed] if kw["mode"].startswith("kd") else None, **kw)
        torch.save(m.state_dict(), f"models/{name}_s{seed}.pt")
        runs[name].append(robustness_curve_multi(m, ds("test", seed), NS, args.draws))
        print(f"seed {seed} {name:26s} ({time.time()-t0:4.0f}s) auc: "
              + " ".join(f"{r['n_points']}:{r['auc']:.3f}" for r in runs[name][-1]))

# 4. aggregate + paired comparisons
summary = {"teacher_cnn3d": {}}
for key in ["auc", "balacc", "f1"]:
    v = [m[key] for m in teacher_test]; mean, lo, hi = bootstrap_ci(v)
    summary["teacher_cnn3d"][key] = {"mean": mean, "std": float(np.std(v, ddof=1)), "ci95": [lo, hi], "per_seed": v}
for name, curves in runs.items():
    summary[name] = []
    for i, n in enumerate(NS):
        row = {"n_points": n}
        for key in ["auc", "balacc", "f1"]:
            v = [c[i][key] for c in curves]; mean, lo, hi = bootstrap_ci(v)
            row[key] = {"mean": mean, "std": float(np.std(v, ddof=1)), "ci95": [lo, hi], "per_seed": v}
        summary[name].append(row)

PAIRS = [("student_kd_robust_cm", "student_aug"), ("student_kd_cm", "student_aug"),
         ("student_kd_robust_cm_feat", "student_aug"), ("student_kd_robust_cm_feat", "student_kd_robust_cm")]
paired = {}
for a, b in PAIRS:
    paired[f"{a} - {b}"] = []
    for i, n in enumerate(NS):
        diff = np.array(summary[a][i]["auc"]["per_seed"]) - np.array(summary[b][i]["auc"]["per_seed"])
        mean, lo, hi = bootstrap_ci(diff)
        paired[f"{a} - {b}"].append({"n_points": n, "mean_diff": mean, "ci95": [lo, hi],
                                     "p_ttest": float(stats.ttest_1samp(diff, 0).pvalue),
                                     "wins": int((diff > 0).sum())})

json.dump({"config": {**vars(args), "T": T, "alpha": ALPHA, "val_ns": VAL_NS}, "sweep": sweep,
           "results": summary, "paired_auc": paired}, open("results_crossmodal.json", "w"), indent=2)

ta = summary["teacher_cnn3d"]["auc"]
print(f"\nteacher_cnn3d test AUC {ta['mean']:.3f} ± {ta['std']:.3f} (voxel grid, no sub-sampling)")
for key in ["auc", "balacc"]:
    print(f"\n{key} (mean ± std over {args.seeds} seeds)")
    print(f"{'N':>5} " + "".join(f"{n.replace('student_', ''):>20s}" for n in runs))
    for i, n in enumerate(NS):
        print(f"{n:>5} " + "".join(f"{summary[m][i][key]['mean']:>13.3f}±{summary[m][i][key]['std']:.3f}" for m in runs))
print("\npaired AUC differences: mean [95% CI]  p(t-test)  wins/seeds")
for k, rows in paired.items():
    print(" ", k); print("    " + "  ".join(f"{r['n_points']}:{r['mean_diff']:+.3f}[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] p={r['p_ttest']:.2f} {r['wins']}/{args.seeds}" for r in rows))

fig, ax = plt.subplots(figsize=(8, 5))
ax.axhline(ta["mean"], ls="--", c="k", label=f"teacher_cnn3d (voxels) {ta['mean']:.3f}")
for name in runs:
    mu = np.array([r["auc"]["mean"] for r in summary[name]]); sd = np.array([r["auc"]["std"] for r in summary[name]])
    ax.plot(NS, mu, marker="o", label=name); ax.fill_between(NS, mu - sd, mu + sd, alpha=.12)
ax.set_xscale("log", base=2); ax.invert_xaxis(); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_xlabel("# points at inference"); ax.set_ylabel("test ROC-AUC")
ax.set_title(f"Cross-modal KD: 3D CNN (voxels) → PointNet student — {args.seeds} seeds, T={T}, α={ALPHA}")
fig.tight_layout(); fig.savefig("robustness_curves_crossmodal.png", dpi=120)
print("\nsaved results_crossmodal.json + robustness_curves_crossmodal.png")
