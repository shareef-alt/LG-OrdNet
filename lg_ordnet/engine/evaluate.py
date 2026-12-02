"""Evaluation with test-time augmentation, MC-dropout uncertainty, temperature calibration and referral.

    python -m lg_ordnet.engine.evaluate --ckpt runs/stage3/best.pt --csv data/master.csv \
        --split external --datasets messidor2 --passes 8 --calibrate-on val --out results/messidor2

Writes metrics.json (grading, referral curve, segmentation, bootstrap CIs) and predictions.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.common import CLASSES, LESIONS
from ..data.dataset import FundusDataset, load_table
from ..metrics import SegAccumulator, bootstrap_ci, grading_metrics, qwk, referral_curve
from ..models import LGOrdNet, enable_mc_dropout
from ..models.ordinal import corn_class_probs, corn_cum_probs

# 8 dihedral test-time transforms: (forward, inverse) on (B,C,H,W) tensors
TTA_OPS = []
for _rot in (0, 1):
    for _hf in (False, True):
        for _vf in (False, True):
            def _f(x, r=_rot, h=_hf, v=_vf):
                x = torch.rot90(x, r, (-2, -1)) if r else x
                x = torch.flip(x, (-1,)) if h else x
                return torch.flip(x, (-2,)) if v else x

            def _i(x, r=_rot, h=_hf, v=_vf):
                x = torch.flip(x, (-2,)) if v else x
                x = torch.flip(x, (-1,)) if h else x
                return torch.rot90(x, -r, (-2, -1)) if r else x
            TTA_OPS.append((_f, _i))


@torch.no_grad()
def predict(model, loader, device, passes: int = 1, mc_dropout: bool = False, temperature: float = 1.0,
            with_grade: bool = True, seg_classes=CLASSES, amp_dtype=None, collect_seg: bool = True,
            max_seg_images: int | None = None, seg_thresholds=None):
    """Returns dict with per-image arrays and a SegAccumulator."""
    if mc_dropout and passes > 1:
        enable_mc_dropout(model)
    else:
        model.eval()
    seg_acc = SegAccumulator(list(seg_classes), thresholds=seg_thresholds)
    res = {"index": [], "grade": [], "cum": [], "cum_passes": [], "evidence": [], "logits": [],
           "he_count": [], "he_count_gt": [], "has_he": [], "fovea": [], "frame_mode": []}
    n_seg = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        cum_p, seg_p, ev_p, lg_p = [], [], [], []
        for t in range(passes):
            f, inv = TTA_OPS[t % len(TTA_OPS)]
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                out = model(f(x), with_grade=with_grade)
            seg_p.append(torch.sigmoid(inv(out["seg"].float())))
            if with_grade:
                lg = out["ord"].float() / temperature
                lg_p.append(lg)
                cum_p.append(corn_cum_probs(lg))
                if "evidence" in out:
                    ev = out["evidence"].float()                   # B,4 lesions,4 quadrants (in transformed frame)
                    ev_p.append(ev)
                if t == 0 and "he_count_log" in out:              # identity pass: anatomical quadrants in image frame
                    res["he_count"].append(torch.expm1(out["he_count_log"].float().clamp_min(0)).cpu().numpy())
                    res["fovea"].append(out["fovea"].float().cpu().numpy())
                    res["frame_mode"].append(out["frame_mode"].float().cpu().numpy())
                    if "he_pts" in batch:
                        from ..losses import he_count_targets
                        res["he_count_gt"].append(he_count_targets(out, batch["he_pts"].to(device),
                                                                   batch["he_valid"].to(device)).cpu().numpy())
                        res["has_he"].append((batch["label_mask"][:, 1] > 0).numpy())
        seg = torch.stack(seg_p).mean(0).cpu().numpy()
        if with_grade:
            cp = torch.stack(cum_p, 1)                              # B,T,4
            res["cum_passes"].append(cp.cpu().numpy())
            res["cum"].append(cp.mean(1).cpu().numpy())
            res["logits"].append(lg_p[0].cpu().numpy())
            if ev_p:
                res["evidence"].append(ev_p[0].cpu().numpy())       # identity pass -> quadrants in image frame
        res["index"].append(batch["index"].numpy())
        res["grade"].append(batch["grade"].numpy())
        if collect_seg and (max_seg_images is None or n_seg < max_seg_images):
            lm = batch["label_mask"].numpy()
            tg = batch["masks"].numpy()
            for b in range(seg.shape[0]):
                if lm[b].sum() > 0:
                    seg_acc.update(seg[b], tg[b], lm[b])
                    n_seg += 1
    out = {k: np.concatenate(v) for k, v in res.items() if v}
    out["seg_acc"] = seg_acc
    return out


def summarize_grading(pred_out, u_threshold=None):
    keep = pred_out["grade"] >= 0
    if not keep.any() or "cum" not in pred_out:
        return {}, None
    cum = pred_out["cum"][keep]
    y = pred_out["grade"][keep]
    pred = (cum > 0.5).sum(1)
    one = np.ones((len(cum), 1))
    class_probs = np.clip(np.concatenate([one, cum], 1) - np.concatenate([cum, 0 * one], 1), 0, 1)
    expected = pred_out["cum_passes"][keep].sum(-1)                 # N,T expected grade per pass
    u = expected.var(1)
    m = grading_metrics(y, pred, cum, class_probs)
    m["qwk_95ci"] = bootstrap_ci(qwk, y, pred, n=500)
    if "frame_mode" in pred_out:
        fm = pred_out["frame_mode"][keep]
        m["anatomical_frame"] = {"fovea_and_od": float((fm == 2).mean()), "od_only": float((fm == 1).mean()),
                                 "image_centre_fallback": float((fm == 0).mean())}
    m["referral_curve"] = referral_curve(y, pred, u)
    if u_threshold is not None:
        refer = (u > u_threshold) | (pred >= 2)
        m["refer_rate_total"] = float(refer.mean())
        m["uncertain_rate"] = float((u > u_threshold).mean())
    return m, {"y": y, "pred": pred, "cum": cum, "u": u, "keep": keep}


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lg = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    logt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        p = corn_class_probs(lg / logt.exp()).clamp_min(1e-8)
        loss = -torch.log(p[torch.arange(len(yt)), yt]).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return float(logt.exp().item())


def load_model(ckpt_path: str, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    mcfg = dict(cfg["model"])
    mcfg.setdefault("encoder", {})["pretrained"] = False
    model = LGOrdNet(mcfg)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device), cfg


def make_loader(df, size, batch_size, workers):
    ds = FundusDataset(df, size, mode="eval", train=False)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--split", default="test", help="train | val | test | external")
    ap.add_argument("--datasets", nargs="*", help="restrict to these datasets")
    ap.add_argument("--passes", type=int, default=8, help="TTA passes (1 = no TTA)")
    ap.add_argument("--no-mc-dropout", action="store_true")
    ap.add_argument("--calibrate-on", default=None, help="split used to fit temperature and the referral threshold")
    ap.add_argument("--refer-frac", type=float, default=0.10, help="fraction flagged as uncertain on the calibration split")
    ap.add_argument("--tune-seg-thr-on", default=None,
                    help="split whose images with masks are used to pick per-class segmentation thresholds (e.g. val)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(a.ckpt, device)
    size = cfg["data"]["size"]
    df = load_table(a.csv)
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    temperature, u_thr = 1.0, None
    if a.calibrate_on:
        cal = df[(df["split"] == a.calibrate_on) & df["has_grade"]]
        if a.datasets is not None and a.calibrate_on != "val":
            cal = cal[cal["dataset"].isin(a.datasets)]
        po = predict(model, make_loader(cal, size, a.batch_size, a.workers), device, passes=1, collect_seg=False,
                     amp_dtype=amp)
        temperature = fit_temperature(po["logits"], po["grade"])
        po = predict(model, make_loader(cal, size, a.batch_size, a.workers), device, passes=a.passes,
                     mc_dropout=not a.no_mc_dropout, temperature=temperature, collect_seg=False, amp_dtype=amp)
        _, g = summarize_grading(po)
        u_thr = float(np.quantile(g["u"], 1 - a.refer_frac))
        print(f"calibration on {a.calibrate_on}: temperature={temperature:.3f}, uncertainty threshold={u_thr:.4f}")

    seg_thr = None
    if a.tune_seg_thr_on:
        from ..data.common import MASK_COLS
        tv = df[df["split"] == a.tune_seg_thr_on]
        tv = tv[(tv[MASK_COLS].astype(str).replace("nan", "") != "").any(axis=1)]
        po = predict(model, make_loader(tv, size, a.batch_size, a.workers), device, passes=a.passes,
                     mc_dropout=False, with_grade=False, amp_dtype=amp)
        seg_thr = po["seg_acc"].best_thresholds()
        print(f"segmentation thresholds tuned on {a.tune_seg_thr_on} ({len(tv)} images):",
              dict(zip(CLASSES, seg_thr.round(2).tolist())))

    sub = df[df["split"] == a.split]
    if a.datasets:
        sub = sub[sub["dataset"].isin(a.datasets)]
    po = predict(model, make_loader(sub, size, a.batch_size, a.workers), device, passes=a.passes,
                 mc_dropout=not a.no_mc_dropout, temperature=temperature, amp_dtype=amp, seg_thresholds=seg_thr)
    metrics = {"split": a.split, "datasets": a.datasets, "passes": a.passes, "temperature": temperature,
               "uncertainty_threshold": u_thr}
    gm, g = summarize_grading(po, u_thr)
    metrics["grading"] = gm
    metrics["segmentation"] = po["seg_acc"].result()
    if "has_he" in po and po["has_he"].any():
        h = po["has_he"]
        err = np.abs(po["he_count"][h] - po["he_count_gt"][h])
        metrics["he_count_per_quadrant"] = {"n_images": int(h.sum()), "mae": float(err.mean()),
                                            "mae_by_quadrant": dict(zip(["SN", "ST", "IN", "IT"], err.mean(0).round(3).tolist()))}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    if g is not None:
        idx = po["index"][g["keep"]]
        rows = sub.reset_index(drop=True).iloc[idx][["image", "dataset", "patient_id"]].copy()
        rows["grade"], rows["pred"], rows["uncertainty"] = g["y"], g["pred"], g["u"]
        for k in range(4):
            rows[f"p_gt{k}"] = g["cum"][:, k]
        if u_thr is not None:
            rows["refer"] = ((g["u"] > u_thr) | (g["pred"] >= 2)).astype(int)
        QN = ["SN", "ST", "IN", "IT"]
        if "evidence" in po:
            ev = po["evidence"][g["keep"]]
            for i, les in enumerate(LESIONS):
                for q, qn in enumerate(QN):
                    rows[f"ev_{les}_{qn}"] = ev[:, i, q]
        if "he_count" in po:
            hc = po["he_count"][g["keep"]]
            for q, qn in enumerate(QN):
                rows[f"he_count_{qn}"] = hc[:, q].round(1)
            fv = po["fovea"][g["keep"]]
            rows["fovea_x"], rows["fovea_y"] = fv[:, 0], fv[:, 1]
            rows["frame_mode"] = po["frame_mode"][g["keep"]].astype(int)
        rows.to_csv(out_dir / "predictions.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items()}, indent=2, default=str)[:3000])


if __name__ == "__main__":
    main()
