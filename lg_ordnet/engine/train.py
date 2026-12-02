"""Three-stage LG-OrdNet training.

    # single GPU
    python -m lg_ordnet.engine.train --config configs/stage1_seg.yaml
    # 3 GPUs
    torchrun --nproc_per_node 3 -m lg_ordnet.engine.train --config configs/stage2_joint.yaml

Stage 1: segmentation warm-up (M1-M3) on images with masks, lesion-biased crops.
Stage 2: joint supervised training on masked + graded images (all losses except mean teacher).
Stage 3: stage 2 + mean-teacher consistency on graded images without masks.
Any key can be overridden from the command line, e.g.  --set train.epochs=1 data.size=256
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from ..data.common import CLASSES, LESIONS
from ..data.dataset import HE_IDX, DistributedWeightedSampler, FundusDataset, load_table, sample_weights
from ..losses import (boundary_loss, clinical_loss, corn_loss, count_loss, effective_number_weights,
                      he_count_targets, mean_teacher_loss, rule421_loss, seg_loss, sigmoid_rampup)
from ..models import LGOrdNet
from .evaluate import predict, summarize_grading


# ------------------------------------------------------------------------------------------------ utils
def deep_update(d, keys, value):
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def _load_with_base(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if "base" in cfg:
        cfg = merge(_load_with_base(path.parent / cfg.pop("base")), cfg)
    return cfg


def load_config(path, overrides):
    cfg = _load_with_base(path)
    for o in overrides or []:
        k, v = o.split("=", 1)
        deep_update(cfg, k.split("."), v)
    return cfg


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def setup_dist():
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
        dev = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
        return rank, world, dev
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def unwrap(m):
    return m.module if isinstance(m, DDP) else m


@torch.no_grad()
def ema_update(teacher, student, decay):
    sp = dict(unwrap(student).named_parameters())
    for n, p in teacher.named_parameters():
        p.mul_(decay).add_(sp[n].detach(), alpha=1 - decay)
    sb = dict(unwrap(student).named_buffers())
    for n, b in teacher.named_buffers():
        b.copy_(sb[n])


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def select(df, split, need):
    sub = df[df["split"] == split]
    if need == "mask":
        return sub[sub[[f"mask_{c}" for c in CLASSES]].ne("").any(axis=1)]
    if need == "grade":
        return sub[sub["has_grade"]]
    if need == "mask_or_grade":
        return sub[sub["has_grade"] | sub[[f"mask_{c}" for c in CLASSES]].ne("").any(axis=1)]
    raise ValueError(need)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides key.sub=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    rank, world, device = setup_dist()
    is_main = rank == 0
    D, T, L, M = cfg["data"], cfg["train"], cfg["loss"], cfg["model"]
    stage = int(cfg["stage"])
    seed_all(T.get("seed", 0) + rank)
    out_dir = Path(T["out_dir"])
    if is_main:  # if rank 0 refuses, torchrun stops the other ranks
        out_dir.mkdir(parents=True, exist_ok=True)
        # never silently overwrite an earlier run's checkpoints/log (a weaker re-run once replaced a better one)
        if (out_dir / "best.pt").exists() or (out_dir / "log.csv").exists():
            if not T.get("overwrite", False):
                raise SystemExit(f"{out_dir} already holds a run (best.pt/log.csv). Use a new train.out_dir, "
                                 f"or pass --set train.overwrite=true to archive the old files and continue.")
            stamp = time.strftime("%Y%m%d_%H%M%S")
            arch = out_dir / f"previous_{stamp}"
            arch.mkdir()
            for f in ("best.pt", "last.pt", "log.csv", "config.yaml"):
                if (out_dir / f).exists():
                    (out_dir / f).rename(arch / f)
            print(f"archived the previous run to {arch}")
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))

    # ---------------- data
    df = load_table(D["csv"])
    if D.get("datasets"):
        df = df[df["dataset"].isin(D["datasets"])]
    if stage == 1:
        tr = select(df, "train", "mask")
        va_seg, va_grade = select(df, "val", "mask"), None
    else:
        tr = select(df, "train", "mask_or_grade")
        va_seg, va_grade = select(df, "val", "mask"), select(df, "val", "grade")
    size = D["size"]
    crop = D.get("crop") if stage == 1 else None
    train_ds = FundusDataset(tr, size, "sup", train=True, crop=crop)
    w = sample_weights(tr, None if stage == 1 else D.get("masked_ratio", 0.25), D.get("grade_power", 0.5))
    n_per_epoch = D.get("samples_per_epoch", len(tr))
    sampler = DistributedWeightedSampler(w, n_per_epoch, rank, world, T.get("seed", 0))
    bs = T["batch_size"]
    train_dl = DataLoader(train_ds, bs, sampler=sampler, num_workers=D.get("num_workers", 4), pin_memory=True,
                          drop_last=True, persistent_workers=D.get("num_workers", 4) > 0)
    unlab_dl = None
    if stage == 3:
        un = df[(df["split"] == "train") & df["has_grade"] & ~df["has_mask"]]
        if D.get("unlab_datasets"):
            un = un[un["dataset"].isin(D["unlab_datasets"])]
        if D.get("unlab_max"):
            un = un.sample(min(len(un), int(D["unlab_max"])), random_state=T.get("seed", 0))
        unlab_sampler = DistributedWeightedSampler(np.ones(len(un)) / len(un), n_per_epoch, rank, world, T.get("seed", 0) + 7)
        unlab_dl = DataLoader(FundusDataset(un, size, "unlab", train=True), T.get("unlab_batch_size", bs),
                              sampler=unlab_sampler, num_workers=D.get("num_workers", 4), pin_memory=True, drop_last=True)
        if is_main:
            print(f"unlabelled pool: {len(un)} images")
    if is_main:
        print(f"stage {stage}: train {len(tr)} rows ({int(tr['has_mask'].sum())} with lesion masks, "
              f"{int(tr['has_grade'].sum())} graded); val seg {len(va_seg)}, val grade {0 if va_grade is None else len(va_grade)}")

    # ---------------- model
    model = LGOrdNet(M).to(device)
    if T.get("init_from"):
        ck = torch.load(T["init_from"], map_location="cpu", weights_only=False)
        msg = model.load_state_dict(ck["model"], strict=False)
        if is_main:
            print(f"init from {T['init_from']}: missing {len(msg.missing_keys)}, unexpected {len(msg.unexpected_keys)}")
    if stage == 1:
        for p in model.grading_parameters():
            p.requires_grad_(False)
    teacher = None
    if stage == 3:
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": float(T["lr_encoder"])},
                             {"params": head_params, "lr": float(T["lr_heads"])}],
                            weight_decay=float(T.get("weight_decay", 0.05)))
    if world > 1:
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=True)
    accum = int(T.get("accum_steps", 1))
    steps_per_epoch = max(len(train_dl) // accum, 1)
    total_steps = steps_per_epoch * T["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, steps_per_epoch * T.get("warmup_epochs", 0), total_steps))
    amp = T.get("amp", "bf16")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(amp) if device.type == "cuda" else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    class_w = L.get("class_w", [2, 1, 1, 1, 0.5, 0.5, 1.0])
    class_w = (list(class_w) + [1.0] * len(CLASSES))[:len(CLASSES)]     # tolerate older 6-class configs
    class_w = torch.tensor(class_w, dtype=torch.float32, device=device)
    grade_w = None
    if stage > 1:
        counts = np.bincount(tr.loc[tr["has_grade"], "grade"].values, minlength=5)
        grade_w = effective_number_weights(counts, L.get("beta", 0.999)).to(device)
        if is_main:
            print("grade counts", counts.tolist(), "CORN weights", [round(x, 3) for x in grade_w.tolist()])

    # ---------------- loop
    best = -1e9
    log_path = out_dir / "log.csv"
    step = 0
    for epoch in range(T["epochs"]):
        sampler.set_epoch(epoch)
        if unlab_dl is not None:
            unlab_dl.sampler.set_epoch(epoch)
            unlab_iter = iter(unlab_dl)
        model.train()
        agg, nb, t0 = {}, 0, time.time()
        opt.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_dl):
            x = batch["image"].to(device, non_blocking=True)
            masks = batch["masks"].to(device, non_blocking=True)
            lm = batch["label_mask"].to(device, non_blocking=True)
            y = batch["grade"].to(device, non_blocking=True)
            ub = None
            if stage == 3:
                try:
                    ub = next(unlab_iter)
                except StopIteration:
                    unlab_iter = iter(unlab_dl)
                    ub = next(unlab_iter)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                if ub is None:
                    out = model(x, with_grade=stage > 1)
                else:  # one forward pass for labelled + strong unlabelled views (DDP-safe)
                    xs = ub["strong"].to(device, non_blocking=True)
                    both = model(torch.cat([x, xs]), with_grade=True)
                    n = x.shape[0]
                    out = {k: v[:n] for k, v in both.items() if v is not None}
                    out.setdefault("edge", None)
                    s_out = {k: v[n:] for k, v in both.items() if v is not None}
                parts = {"seg": L.get("lambda_s", 1.0) * seg_loss(out["seg"], masks, lm, class_w)}
                bl = boundary_loss(out["edge"], masks[:, :4], lm[:, :4])
                if bl is not None:
                    parts["bnd"] = L.get("lambda_b", 0.5) * bl
                if stage > 1:
                    if "cls" in out:   # ablation C2(a): plain softmax cross-entropy
                        keep = y >= 0
                        ce = torch.nn.functional.cross_entropy(out["cls"][keep].float(), y[keep], weight=grade_w) if keep.any() else out["cls"].sum() * 0
                        parts["ord"] = L.get("lambda_o", 1.0) * ce
                    else:
                        parts["ord"] = L.get("lambda_o", 1.0) * corn_loss(out["ord"], y, grade_w)
                    parts["clin"] = L.get("lambda_c", 0.1) * clinical_loss(out["seg"], out["ord"])
                    if "he_count_log" in out:                       # 4-2-1 rule: counts + severe-NPDR hinge
                        has_he = lm[:, HE_IDX] > 0
                        tgt = he_count_targets(out, batch["he_pts"].to(device), batch["he_valid"].to(device))
                        if L.get("lambda_n", 0.2) > 0:
                            parts["cnt"] = L.get("lambda_n", 0.2) * count_loss(out["he_count_log"], tgt, has_he)
                        if L.get("lambda_r", 0.1) > 0:
                            parts["r421"] = L.get("lambda_r", 0.1) * rule421_loss(
                                out["he_count_log"], out["ord"], L.get("he_per_quadrant", 20.0), L.get("rule_tau", 2.0),
                                tgt, has_he)
                if ub is not None:
                    with torch.no_grad():
                        t_out = teacher(ub["weak"].to(device, non_blocking=True))
                    ramp = sigmoid_rampup(step, int(L.get("rampup_frac", 0.2) * total_steps))
                    parts["mt"] = L.get("lambda_u", 1.0) * ramp * mean_teacher_loss(s_out, t_out, L.get("conf", 0.9))
                loss = sum(parts.values()) / accum
            scaler.scale(loss).backward()
            if (it + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), T.get("clip_grad", 1.0))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if teacher is not None:
                    ema_update(teacher, model, L.get("ema_decay", 0.999))
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach())
            nb += 1
            if is_main and it % T.get("print_every", 50) == 0:
                print(f"ep {epoch} it {it}/{len(train_dl)} " + " ".join(f"{k}={v / nb:.4f}" for k, v in agg.items()), flush=True)

        # ---------------- validation (rank 0)
        if is_main and ((epoch + 1) % T.get("val_every", 1) == 0 or epoch + 1 == T["epochs"]):
            eval_model = teacher if (teacher is not None and T.get("eval_teacher", True)) else unwrap(model)
            vm = validate(eval_model, va_seg, va_grade, size, device, stage, D, amp_dtype)
            metric = vm.get("mean_lesion_dice", 0.0) if stage == 1 else vm.get("qwk", 0.0)
            row = {"epoch": epoch, "time_s": round(time.time() - t0, 1), "lr": opt.param_groups[1]["lr"],
                   **{f"loss_{k}": v / max(nb, 1) for k, v in agg.items()}, **vm, "select_metric": metric}
            new = not log_path.exists()
            with open(log_path, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new:
                    wr.writeheader()
                wr.writerow(row)
            if teacher is not None:
                teacher.eval()
            print(json.dumps(row, default=float))
            state = {"model": eval_model.state_dict(), "cfg": cfg, "epoch": epoch, "metric": metric}
            torch.save(state, out_dir / "last.pt")
            if metric > best:
                best = metric
                torch.save(state, out_dir / "best.pt")
                print(f"new best {metric:.4f} -> {out_dir / 'best.pt'}")
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


def validate(model, va_seg, va_grade, size, device, stage, D, amp_dtype):
    from .evaluate import make_loader
    out = {}
    bs, nw = D.get("val_batch_size", 2), D.get("num_workers", 4)
    if va_seg is not None and len(va_seg):
        vs = va_seg if not D.get("val_max_images") else va_seg.head(int(D["val_max_images"]))
        po = predict(model, make_loader(vs, size, bs, nw), device, passes=1, with_grade=False, amp_dtype=amp_dtype)
        out.update(po["seg_acc"].result())
    if stage > 1 and va_grade is not None and len(va_grade):
        vg = va_grade if not D.get("val_max_images") else va_grade.sample(min(len(va_grade), int(D["val_max_images"])), random_state=0)
        po = predict(model, make_loader(vg, size, bs, nw), device, passes=1, collect_seg=False, amp_dtype=amp_dtype)
        gm, _ = summarize_grading(po)
        out.update({k: gm[k] for k in ("qwk", "accuracy", "macro_f1", "ece", "referable_auc") if k in gm})
    return out


if __name__ == "__main__":
    main()
