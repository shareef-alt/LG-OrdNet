"""Import public DR datasets into the unified CSV schema (see common.py).

Usage
-----
    python -m lg_ordnet.data.prepare --dataset ddr      --root /data/DDR-dataset      --out csv/ddr.csv
    python -m lg_ordnet.data.prepare --dataset idrid    --root /data/IDRiD            --out csv/idrid.csv
    python -m lg_ordnet.data.prepare --dataset fgadr    --root /data/FGADR            --out csv/fgadr.csv
    python -m lg_ordnet.data.prepare --dataset eophtha  --root /data/e-ophtha         --out csv/eophtha.csv
    python -m lg_ordnet.data.prepare --dataset aptos    --root /data/aptos2019        --out csv/aptos.csv
    python -m lg_ordnet.data.prepare --dataset eyepacs  --root /data/eyepacs          --out csv/eyepacs.csv
    python -m lg_ordnet.data.prepare --dataset deepdrid --root /data/DeepDRiD         --out csv/deepdrid.csv
    python -m lg_ordnet.data.prepare --dataset messidor2 --root /data/messidor2       --out csv/messidor2.csv
    python -m lg_ordnet.data.prepare --dataset fives    --root /data/FIVES            --out csv/fives.csv
    python -m lg_ordnet.data.prepare --dataset generic  --root /data/any --csv labels.csv --out csv/x.csv

Each importer documents the folder layout it expects (the layout of the official download).
Importers search recursively and match on file/folder names, so small differences in the
top-level folder name do not matter. Always check the printed counts against the paper of each dataset.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .common import (CLASSES, COLUMNS, EMPTY, LESIONS, index_by_stem, list_images, make_row, stem)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _find_dirs(root: Path, *keywords: str) -> list[Path]:
    """Directories whose path (lower-cased) contains all keywords."""
    kws = [k.lower() for k in keywords]
    return [d for d in root.rglob("*") if d.is_dir() and all(k in str(d).lower() for k in kws)]


def _read_csv_any(path: Path, **kw) -> pd.DataFrame:
    if str(path).lower().endswith((".xls", ".xlsx")):
        return pd.read_excel(path, **kw)
    return pd.read_csv(path, **kw)


def _col(df: pd.DataFrame, *candidates: str) -> str:
    low = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for k, v in low.items():
            if cand.lower() in k:
                return v
    raise KeyError(f"none of {candidates} in columns {list(df.columns)}")


# ----------------------------------------------------------------------------------------------
# DDR  (github.com/nkicsl/DDR-dataset)
#   DR_grading/{train,valid,test}/*.jpg  + DR_grading/{train,valid,test}.txt  ("name grade"; 5 = ungradable)
#   lesion_segmentation/{train,valid,test}/image/*.jpg
#   lesion_segmentation/{train,valid,test}/label/{EX,HE,MA,SE}/*.tif
# All four lesion types are annotated for every segmentation image: a missing mask means "no lesion".
# DDR ships no patient IDs, so its official split is used as-is.
# ----------------------------------------------------------------------------------------------
def prepare_ddr(root: Path) -> list[dict]:
    rows = []
    split_map = {"train": "train", "valid": "val", "val": "val", "test": "test"}
    # grading
    for txt in root.rglob("*.txt"):
        sp = split_map.get(txt.stem.lower())
        if sp is None or "grading" not in str(txt.parent).lower() and "grading" not in str(txt).lower():
            continue
        img_dir_candidates = [txt.parent / txt.stem, txt.parent / txt.stem.lower()]
        img_dir = next((d for d in img_dir_candidates if d.is_dir()), None)
        if img_dir is None:
            continue
        idx = index_by_stem(list_images(img_dir))
        for line in txt.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            name, g = parts[0], int(parts[1])
            if g > 4:          # 5 = ungradable
                continue
            p = idx.get(Path(name).stem)
            if p is not None:
                rows.append(make_row(image=str(p), dataset="ddr", patient_id=f"ddr_{p.stem}", grade=g, split=sp))
    # segmentation
    for seg_split_dir in _find_dirs(root, "lesion_segmentation"):
        sp = split_map.get(seg_split_dir.name.lower())
        if sp is None:
            continue
        img_dir, lab_dir = seg_split_dir / "image", seg_split_dir / "label"
        if not img_dir.is_dir():
            continue
        lab = {c: index_by_stem(list_images(lab_dir / c)) if (lab_dir / c).is_dir() else {} for c in LESIONS}
        for p in list_images(img_dir):
            r = make_row(image=str(p), dataset="ddr", patient_id=f"ddr_{p.stem}", split=sp)
            for c in LESIONS:
                r[f"mask_{c}"] = str(lab[c][p.stem]) if p.stem in lab[c] else EMPTY
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------
# IDRiD  (ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid)
#   A. Segmentation/1. Original Images/{a. Training Set, b. Testing Set}/IDRiD_XX.jpg
#   A. Segmentation/2. All Segmentation Groundtruths/{a. Training Set, b. Testing Set}/
#        1. Microaneurysms/IDRiD_XX_MA.tif, 2. Haemorrhages/_HE, 3. Hard Exudates/_EX,
#        4. Soft Exudates/_SE, 5. Optic Disc/_OD
#   B. Disease Grading/1. Original Images/{a. Training Set, b. Testing Set}/IDRiD_XXX.jpg
#   B. Disease Grading/2. Groundtruths/*Training Labels.csv, *Testing Labels.csv  ("Image name","Retinopathy grade")
#   C. Localization/2. Groundtruths/2. Fovea Center Location/*Fovea*.csv  ("Image No","X- Coordinate","Y - Coordinate")
#      -> fovea centres for the 516 grading images (same IDRiD_XXX names); used to train the fovea (FV) channel
# ----------------------------------------------------------------------------------------------
def _idrid_fovea(root: Path) -> dict:
    fov = {}
    for csv in root.rglob("*.csv"):
        if "fovea" not in csv.name.lower():
            continue
        df = pd.read_csv(csv)
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
        try:
            ncol, xcol, ycol = _col(df, "Image No", "Image"), _col(df, "X- Coordinate", "X"), _col(df, "Y - Coordinate", "Y")
        except KeyError:
            continue
        sp = "test" if "test" in csv.name.lower() else "train"
        for _, rr in df.iterrows():
            name = str(rr[ncol]).strip()
            if name and name != "nan" and not pd.isna(rr[xcol]):
                fov[(sp, Path(name).stem)] = (float(rr[xcol]), float(rr[ycol]))
    return fov


def prepare_idrid(root: Path) -> list[dict]:
    rows = []
    allimgs = list_images(root)
    # segmentation
    seg_imgs = [p for p in allimgs if "segmentation" in str(p).lower() and "original" in str(p).lower()]
    masks = [p for p in allimgs if "groundtruth" in str(p).lower().replace(" ", "")]
    mask_idx = {}
    for m in masks:
        mm = re.match(r"(IDRiD_\d+)_(MA|HE|EX|SE|OD)$", m.stem, re.I)
        if mm:
            mask_idx[(mm.group(1).upper(), mm.group(2).upper())] = m
    for p in seg_imgs:
        sp = "test" if "test" in str(p).lower() else "train"
        r = make_row(image=str(p), dataset="idrid", patient_id=f"idrid_seg_{p.stem}", split=sp)
        for c in LESIONS + ["OD"]:
            m = mask_idx.get((p.stem.upper(), c))
            r[f"mask_{c}"] = str(m) if m is not None else EMPTY
        rows.append(r)
    # grading (+ fovea centres from the localization subset)
    fovea = _idrid_fovea(root)
    # IDRiD test grading images reuse the training names IDRiD_001..103, so key images by (split, name)
    grade_imgs = {}
    for p in allimgs:
        low = str(p).lower()
        if "grading" in low and "original" in low:
            grade_imgs[("test" if "test" in low else "train", p.stem)] = p
    for csv in root.rglob("*.csv"):
        low = str(csv).lower()
        if "grading" not in low or "label" not in low:
            continue
        sp = "test" if "test" in csv.name.lower() else "train"
        df = pd.read_csv(csv)
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
        ncol, gcol = _col(df, "Image name"), _col(df, "Retinopathy grade")
        for _, rr in df.iterrows():
            name = str(rr[ncol]).strip()
            if not name or name == "nan":
                continue
            p = grade_imgs.get((sp, name))
            if p is not None:
                r = make_row(image=str(p), dataset="idrid", patient_id=f"idrid_{sp}_{name}", grade=int(rr[gcol]), split=sp)
                if (sp, name) in fovea:
                    r["fovea_x"], r["fovea_y"] = fovea[(sp, name)]
                rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------
# FGADR  (csyizhou.github.io/FGADR, access on request)
#   Seg-set/Original_Images/*.png
#   Seg-set/{Microaneurysms_Masks, Hemohedge_Masks, HardExudate_Masks, SoftExudate_Masks, ...}/*.png
#   Seg-set/DR_Seg_Grading_Label.csv   (no header: image name, grade)
#   Grade-set (optional): images + label csv
# Every Seg-set image is annotated for all lesion types: a missing mask means "no lesion".
# ----------------------------------------------------------------------------------------------
_FGADR_KEYS = {"MA": ("micro",), "HE": ("hemo", "haem", "hemor"), "EX": ("hard",), "SE": ("soft",)}


def prepare_fgadr(root: Path) -> list[dict]:
    rows = []
    seg_root = next(iter(_find_dirs(root, "seg-set")), root)
    orig_dir = next((d for d in seg_root.rglob("*") if d.is_dir() and "original" in d.name.lower()), None)
    if orig_dir is None:
        raise FileNotFoundError("FGADR: could not find Original_Images under Seg-set")
    mask_dirs = {}
    for d in seg_root.iterdir():
        if d.is_dir() and "mask" in d.name.lower():
            for c, keys in _FGADR_KEYS.items():
                if any(k in d.name.lower() for k in keys):
                    mask_dirs[c] = index_by_stem(list_images(d))
    grades = {}
    for csv in seg_root.rglob("*.csv"):
        df = pd.read_csv(csv, header=None)
        for _, rr in df.iterrows():
            try:
                grades[Path(str(rr[0])).stem] = int(rr[1])
            except (ValueError, KeyError):
                continue
    for p in list_images(orig_dir):
        r = make_row(image=str(p), dataset="fgadr", patient_id=f"fgadr_{p.stem}", grade=grades.get(p.stem, -1))
        for c in LESIONS:
            if c in mask_dirs:
                r[f"mask_{c}"] = str(mask_dirs[c][p.stem]) if p.stem in mask_dirs[c] else EMPTY
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------
# e-ophtha  (adcis.net, form download)
#   e_ophtha_EX/EX/<patient>/*.jpg ; e_ophtha_EX/Annotation_EX/<patient>/<stem>_EX.png ; e_ophtha_EX/healthy/<patient>/*.jpg
#   e_ophtha_MA/MA/<patient>/*.jpg ; e_ophtha_MA/Annotation_MA/<patient>/<stem>.png    ; e_ophtha_MA/healthy/<patient>/*.jpg
# EX subset annotates only exudates, MA subset only microaneurysms. Folder name = patient.
# ----------------------------------------------------------------------------------------------
def prepare_eophtha(root: Path) -> list[dict]:
    rows = []
    for sub, cls in (("e_ophtha_ex", "EX"), ("e_ophtha_ma", "MA")):
        alt = sub.replace("ophtha", "optha")  # the official zips spell it e_optha_EX / e_optha_MA
        base = next((d for d in root.rglob("*") if d.is_dir() and d.name.lower() in (sub, alt)), None)
        if base is None:
            continue
        ann = {}
        for d in base.iterdir():
            if d.is_dir() and "annotation" in d.name.lower():
                for m in list_images(d):
                    ann[re.sub(rf"_{cls}$", "", m.stem, flags=re.I)] = m
        for d in base.iterdir():
            if not d.is_dir() or "annotation" in d.name.lower():
                continue
            for p in list_images(d):
                patient = p.parent.name
                r = make_row(image=str(p), dataset="eophtha", patient_id=f"eophtha_{patient}")
                r[f"mask_{cls}"] = str(ann[p.stem]) if p.stem in ann else EMPTY
                rows.append(r)
    return rows


# ----------------------------------------------------------------------------------------------
# APTOS 2019 (Kaggle): train.csv (id_code, diagnosis) + train_images/*.png. No patient IDs.
# ----------------------------------------------------------------------------------------------
def prepare_aptos(root: Path) -> list[dict]:
    csv = next(p for p in root.rglob("train.csv"))
    idx = index_by_stem(list_images(root))
    df = pd.read_csv(csv)
    rows = []
    for _, rr in df.iterrows():
        p = idx.get(str(rr["id_code"]))
        if p is not None:
            rows.append(make_row(image=str(p), dataset="aptos", patient_id=f"aptos_{p.stem}", grade=int(rr["diagnosis"])))
    return rows


# ----------------------------------------------------------------------------------------------
# EyePACS (Kaggle 2015): trainLabels.csv (image, level) + train/*.jpeg ;
# optional retinopathy_solution.csv (image, level, Usage) for the original test images.
# Image names are "<patient>_left|right" -> patient-level split is possible.
# ----------------------------------------------------------------------------------------------
def prepare_eyepacs(root: Path) -> list[dict]:
    idx = index_by_stem(list_images(root))
    rows = []
    for name in ("trainLabels.csv", "retinopathy_solution.csv", "testLabels.csv"):
        for csv in root.rglob(name):
            df = pd.read_csv(csv)
            for _, rr in df.iterrows():
                im = str(rr["image"])
                p = idx.get(im)
                if p is not None:
                    rows.append(make_row(image=str(p), dataset="eyepacs", patient_id=f"eyepacs_{im.split('_')[0]}",
                                         grade=int(rr["level"])))
    return rows


# ----------------------------------------------------------------------------------------------
# DeepDRiD (github.com/deepdrdoc/DeepDRiD) regular fundus images:
#   regular_fundus_images/regular-fundus-{training,validation}/regular-fundus-*.csv
#   columns include patient_id, image_id ("<patient>_l1", "<patient>_r2"...), left_eye_DR_Level, right_eye_DR_Level
#   official test labels (Online-Challenge1&2-Evaluation) may be a separate csv with image_id + DR_Levels.
# training + validation -> train/val ; test -> external.
# ----------------------------------------------------------------------------------------------
def prepare_deepdrid(root: Path) -> list[dict]:
    # NB: ultra-widefield images reuse the same file names, so images are looked up in each csv's own folder
    rows = []
    for csv in list(root.rglob("*.csv")) + list(root.rglob("*.xlsx")):
        low = csv.name.lower()
        if "ultra" in str(csv).lower():
            continue
        df = _read_csv_any(csv)
        try:
            icol = _col(df, "image_id")
        except KeyError:
            continue
        idx = index_by_stem(list_images(csv.parent))
        sp, role = ("train", "train")
        if "valid" in low:
            sp = "val"
        elif "test" in low or "evaluation" in low or "challenge" in low:
            sp, role = ("test", "external")
        for _, rr in df.iterrows():
            iid = str(rr[icol]).strip()
            p = idx.get(iid)
            if p is None:
                continue
            g = None
            for cand in ("DR_Levels", "DR_level", "dr_level"):
                if cand in df.columns:
                    g = rr[cand]
            if g is None:
                # per-eye grade; a few rows store it in the other eye's column, so take whichever is filled
                eye = iid.split("_")[-1][:1].lower() if "_" in iid else ""
                cols = ["left_eye_DR_Level", "right_eye_DR_Level"]
                if eye == "r":
                    cols.reverse()
                vals = [rr[c] for c in cols if c in df.columns and not pd.isna(rr[c])]
                g = vals[0] if vals else rr.get("patient_DR_Level", -1)
            try:
                g = int(g)
            except (TypeError, ValueError):
                continue
            if g < 0 or g > 4:
                continue
            pid = str(rr["patient_id"]) if "patient_id" in df.columns else iid.split("_")[0]
            rows.append(make_row(image=str(p), dataset="deepdrid", patient_id=f"deepdrid_{pid}", grade=g,
                                 split=sp, role=role))
    return rows


# ----------------------------------------------------------------------------------------------
# Messidor-2: images from ADCIS + adjudicated grades (Krause et al. 2018) e.g. Kaggle
# "messidor_data.csv" (id_code, diagnosis, adjudicated_dme, adjudicated_gradable). External test only.
# ----------------------------------------------------------------------------------------------
def prepare_messidor2(root: Path) -> list[dict]:
    idx = index_by_stem(list_images(root))
    rows = []
    csv = next(p for p in root.rglob("*.csv"))
    df = pd.read_csv(csv)
    icol, gcol = _col(df, "id_code", "image_id", "image"), _col(df, "diagnosis", "adjudicated_dr_grade", "dr_grade")
    gradable = _col(df, "adjudicated_gradable", "gradable") if any("gradable" in c.lower() for c in df.columns) else None
    for _, rr in df.iterrows():
        if gradable is not None and int(rr[gradable]) == 0:
            continue
        if pd.isna(rr[gcol]):
            continue
        p = idx.get(Path(str(rr[icol])).stem)
        if p is not None:
            rows.append(make_row(image=str(p), dataset="messidor2", patient_id=f"messidor2_{p.stem}",
                                 grade=int(rr[gcol]), split="test", role="external"))
    return rows


# ----------------------------------------------------------------------------------------------
# FIVES vessel dataset: {train,test}/Original/*.png and {train,test}/Ground truth/*.png
# ----------------------------------------------------------------------------------------------
def prepare_fives(root: Path) -> list[dict]:
    rows = []
    for orig in _find_dirs(root, "original"):
        gt = next((d for d in orig.parent.iterdir() if d.is_dir() and "ground" in d.name.lower()), None)
        if gt is None:
            continue
        gidx = index_by_stem(list_images(gt))
        sp = "test" if "test" in str(orig).lower() else "train"
        for p in list_images(orig):
            if p.stem in gidx:
                rows.append(make_row(image=str(p), dataset="fives", patient_id=f"fives_{sp}_{p.stem}", split=sp,
                                     mask_VS=str(gidx[p.stem])))
    return rows


# ----------------------------------------------------------------------------------------------
# generic: a csv with at least "image"; optional grade, patient_id, split, role, fovea_x, fovea_y, mask_MA ... mask_FV
# (use this for fovea-annotated sets such as ADAM, REFUGE or PALM: image + fovea_x + fovea_y)
# relative paths are resolved against --root
# ----------------------------------------------------------------------------------------------
def prepare_generic(root: Path, csv: str, name: str = "generic") -> list[dict]:
    df = pd.read_csv(csv)
    rows = []
    for _, rr in df.iterrows():
        r = make_row(dataset=name)
        for c in COLUMNS:
            if c in df.columns and not pd.isna(rr[c]):
                r[c] = rr[c]
        for c in ["image"] + [f"mask_{k}" for k in CLASSES]:
            v = str(r[c])
            if v and v != EMPTY and not Path(v).is_absolute():
                r[c] = str(root / v)
        r["patient_id"] = r["patient_id"] or f"{name}_{stem(r['image'])}"
        rows.append(r)
    return rows


IMPORTERS = {
    "ddr": prepare_ddr, "idrid": prepare_idrid, "fgadr": prepare_fgadr, "eophtha": prepare_eophtha,
    "aptos": prepare_aptos, "eyepacs": prepare_eyepacs, "deepdrid": prepare_deepdrid,
    "messidor2": prepare_messidor2, "fives": prepare_fives,
}


def summarize(df: pd.DataFrame) -> str:
    lines = [f"{len(df)} rows, {df['patient_id'].nunique()} patients"]
    g = df[df["grade"] >= 0]["grade"].value_counts().sort_index()
    if len(g):
        lines.append("grades: " + ", ".join(f"{k}:{v}" for k, v in g.items()))
    for c in CLASSES:
        col = df[f"mask_{c}"].astype(str)
        ann = (col != "").sum()
        if ann:
            lines.append(f"mask_{c}: annotated {ann}, with lesion {(~col.isin(['', EMPTY])).sum()}")
    fx = df["fovea_x"].astype(str).replace("nan", "")
    if (fx != "").any():
        lines.append(f"fovea centres: {(fx != '').sum()}")
    lines.append("split: " + ", ".join(f"{k or '-'}:{v}" for k, v in df["split"].value_counts().items()))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(IMPORTERS) + ["generic"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", help="label csv for --dataset generic")
    ap.add_argument("--name", default="generic", help="dataset name for --dataset generic")
    a = ap.parse_args()
    root = Path(a.root).expanduser().resolve()
    rows = prepare_generic(root, a.csv, a.name) if a.dataset == "generic" else IMPORTERS[a.dataset](root)
    if not rows:
        raise SystemExit(f"No images found for {a.dataset} under {root}. Check the expected layout in prepare.py.")
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(subset=["image"] + [f"mask_{c}" for c in CLASSES])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[{a.dataset}] -> {a.out}\n{summarize(df)}")


if __name__ == "__main__":
    main()
