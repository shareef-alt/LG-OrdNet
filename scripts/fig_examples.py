"""Figure: example Messidor-2 images with predicted lesion maps, the OD-fovea quadrant frame and the
lesion x quadrant evidence grid of the final model.  Run from the repository root:
    python scripts/fig_examples.py --ckpt runs/stage2_detach/best.pt \
        --pred results/stage2_detach/messidor2/predictions.csv --out figs/fig_examples
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from lg_ordnet.data.dataset import FundusDataset, load_table  # noqa: E402
from lg_ordnet.engine.evaluate import load_model  # noqa: E402
from lg_ordnet.models.anatomy import quadrant_masks  # noqa: E402
from lg_ordnet.models.ordinal import corn_class_probs  # noqa: E402

LES = ["MA", "HE", "EX", "SE"]
QN = ["SN", "ST", "IN", "IT"]
COL = {"MA": (0.0, 0.85, 0.2), "HE": (1.0, 0.1, 0.1), "EX": (1.0, 0.9, 0.0), "SE": (0.2, 0.6, 1.0)}
GRADE = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "PDR"]

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--pred", required=True)
ap.add_argument("--csv", default="data/master_clean.csv")
ap.add_argument("--grades", default="4,3,2")
ap.add_argument("--thr", default="0.10,0.25,0.50,0.50")
ap.add_argument("--temperature", type=float, default=1.282)
ap.add_argument("--out", default="figs/fig_examples")
ap.add_argument("--relax", action="store_true", help="testing: ignore the correct-prediction and frame filters")
a = ap.parse_args()
thr = [float(t) for t in a.thr.split(",")]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, cfg = load_model(a.ckpt, dev)
model.eval()
S = cfg["data"]["size"]

pr = pd.read_csv(a.pred)
picks = []
for g in [int(x) for x in a.grades.split(",")]:
    c = pr[pr.grade == g] if a.relax else pr[(pr.grade == g) & (pr.pred == g) & (pr.frame_mode == 2)]
    c = c.sort_values("uncertainty")
    if len(c):
        picks.append(c.iloc[0].image)
df = load_table(a.csv)
df = df[df.image.isin(picks)].set_index("image").loc[picks].reset_index()
ds = FundusDataset(df, S, mode="eval", train=False)

rows, info = [], []
with torch.no_grad():
    for i in range(len(ds)):
        x = ds[i]["image"][None].to(dev)
        out = model(x)
        seg = torch.sigmoid(out["seg"].float())[0].cpu().numpy()
        frame = {"fovea": out["fovea"].float(), "u": out["axis_u"].float(), "v": out["axis_v"].float()}
        qm = quadrant_masks(frame, 256, 256)[0].cpu().numpy()                     # 4,256,256
        ev = out["evidence"].float()[0].cpu().numpy()                             # 4 lesions x 4 quadrants
        he = torch.expm1(out["he_count_log"].float().clamp_min(0))[0].cpu().numpy()
        p = corn_class_probs(out["ord"].float() / a.temperature)[0].cpu().numpy()
        img = cv2.cvtColor(cv2.resize(cv2.imread(df.image[i]), (S, S)), cv2.COLOR_BGR2RGB)
        rows.append((img, seg, qm, ev, frame["fovea"][0].cpu().numpy(), frame["u"][0].cpu().numpy()))
        info.append({"image": Path(df.image[i]).name, "grade": int(df.grade[i]), "probs": p.round(3).tolist(),
                     "he_count": he.round(1).tolist(), "evidence": ev.round(4).tolist()})

n = len(rows)
fig, axes = plt.subplots(n, 3, figsize=(12, 4.1 * n), gridspec_kw={"width_ratios": [1, 1, 0.9]})
axes = np.atleast_2d(axes)
for r, (img, seg, qm, ev, fv, u) in enumerate(rows):
    H = img.shape[0]
    fov = img.max(2) > 15
    # (a) image + quadrant frame
    ax = axes[r, 0]
    ax.imshow(img)
    big = cv2.resize(np.argmax(qm, 0).astype(np.uint8), (H, H), interpolation=cv2.INTER_NEAREST)
    edges = (cv2.Laplacian(big.astype(np.float32), cv2.CV_32F) != 0) & fov
    ov = np.zeros((H, H, 4))
    ov[edges] = (1, 1, 1, 0.9)
    ax.imshow(ov)
    ax.plot(fv[0] * H, fv[1] * H, "x", color="white", ms=10, mew=2)
    for q in range(4):
        m = cv2.resize(qm[q], (H, H), interpolation=cv2.INTER_NEAREST) * fov
        ys, xs = np.nonzero(m)
        if len(xs):
            cx, cy = np.median(xs), np.median(ys)
            cx, cy = fv[0] * H + 0.6 * (cx - fv[0] * H), fv[1] * H + 0.6 * (cy - fv[1] * H)
            ax.text(cx, cy, QN[q], color="white", fontsize=12, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.45, lw=0))
    ax.set_title(f"({'abc'[0]}{r + 1}) {GRADE[info[r]['grade']]}: OD-fovea quadrants", fontsize=11)
    # (b) lesion overlay
    ax = axes[r, 1]
    ax.imshow((img * 0.55).astype(np.uint8))
    ov = np.zeros((H, H, 4))
    for k, l in enumerate(LES):
        m = (seg[k] > thr[k]) & fov
        ov[m] = (*COL[l], 0.85)
    ax.imshow(ov)
    ax.set_title(f"(b{r + 1}) predicted lesions", fontsize=11)
    if r == 0:
        handles = [plt.Line2D([], [], marker="s", ls="", color=COL[l], ms=9, label=l) for l in LES]
        ax.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    # (c) evidence grid
    ax = axes[r, 2]
    rng = ev.max() - ev.min()
    e = (ev - ev.min()) / rng if rng > 0 else ev * 0
    ax.imshow(e, cmap="Blues", vmin=0, vmax=1.15)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{ev[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if e[i, j] > 0.55 else "black")
    ax.set_xticks(range(4), QN)
    ax.set_yticks(range(4), LES)
    pg = int(np.argmax(info[r]["probs"]))
    hc = ", ".join(f"{q} {c:.0f}" for q, c in zip(QN, info[r]["he_count"]))
    ax.set_title(f"(c{r + 1}) evidence weights; P(grade {pg}) = {info[r]['probs'][pg]:.2f}\nHE count: {hc}",
                 fontsize=10)
for ax in axes[:, :2].ravel():
    ax.axis("off")
plt.tight_layout()
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
plt.savefig(a.out + ".png", dpi=200)
plt.savefig(a.out + ".jpg", dpi=110, pil_kwargs={"quality": 80})
Path(a.out + ".json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
print("saved", a.out + ".png")
