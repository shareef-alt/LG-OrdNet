"""Create tiny fake datasets that mimic the official folder layouts (DDR, IDRiD, e-ophtha, APTOS, Messidor-2),
so the whole pipeline can be smoke-tested without downloading anything.

    python tests/make_synthetic.py --out /tmp/lg_synth
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def fundus(size, grade, rng):
    img = np.zeros((size, size + size // 6, 3), np.uint8)          # wider canvas -> border crop is exercised
    c = (img.shape[1] // 2, size // 2)
    cv2.circle(img, c, size // 2 - 4, (40, 70, 150), -1)
    masks = {k: np.zeros(img.shape[:2], np.uint8) for k in ("MA", "HE", "EX", "SE", "OD")}
    side = 1 if rng.random() < 0.5 else -1                          # right / left eye: OD on either side
    cv2.circle(img, (c[0] + side * size // 5, c[1]), size // 14, (120, 200, 230), -1)
    cv2.circle(masks["OD"], (c[0] + side * size // 5, c[1]), size // 14, 255, -1)
    fovea = (c[0] - side * size // 20, c[1])
    cv2.circle(img, fovea, size // 25, (25, 45, 100), -1)            # darker macula
    n = {0: 0, 1: 2, 2: 6, 3: 14, 4: 20}[grade]
    for _ in range(n):
        kind = rng.choice(["MA", "HE", "EX", "SE"])
        x, y = rng.randint(c[0] - size // 3, c[0] + size // 3), rng.randint(c[1] - size // 3, c[1] + size // 3)
        r = {"MA": 2, "HE": 5, "EX": 4, "SE": 6}[kind]
        col = {"MA": (20, 20, 120), "HE": (10, 10, 90), "EX": (100, 220, 240), "SE": (200, 200, 220)}[kind]
        cv2.circle(img, (x, y), r, col, -1)
        cv2.circle(masks[kind], (x, y), r, 255, -1)
    masks["fovea"] = fovea
    return img, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/lg_synth")
    ap.add_argument("--size", type=int, default=192)
    a = ap.parse_args()
    rng = random.Random(0)
    out = Path(a.out)
    S = a.size
    # DDR
    for sp, n in (("train", 24), ("valid", 8), ("test", 8)):
        gdir = out / "DDR-dataset/DR_grading" / sp
        gdir.mkdir(parents=True, exist_ok=True)
        lines = []
        for i in range(n):
            g = rng.randint(0, 4)
            img, _ = fundus(S, g, rng)
            name = f"ddr_{sp}_{i:03d}.jpg"
            cv2.imwrite(str(gdir / name), img)
            lines.append(f"{name} {g}")
        (out / "DDR-dataset/DR_grading" / f"{sp}.txt").write_text("\n".join(lines))
        sdir = out / "DDR-dataset/lesion_segmentation" / sp
        (sdir / "image").mkdir(parents=True, exist_ok=True)
        for i in range(n // 2):
            img, m = fundus(S, rng.randint(1, 4), rng)
            name = f"seg_{sp}_{i:03d}"
            cv2.imwrite(str(sdir / "image" / f"{name}.jpg"), img)
            for k in ("EX", "HE", "MA", "SE"):
                (sdir / "label" / k).mkdir(parents=True, exist_ok=True)
                if m[k].any():
                    cv2.imwrite(str(sdir / "label" / k / f"{name}.tif"), m[k])
    # IDRiD
    for sp, folder in (("train", "a. Training Set"), ("test", "b. Testing Set")):
        idir = out / "IDRiD/A. Segmentation/1. Original Images" / folder
        idir.mkdir(parents=True, exist_ok=True)
        for i in range(1, 5):
            img, m = fundus(S, 3, rng)
            nm = f"IDRiD_{i + (0 if sp == 'train' else 50):02d}"
            cv2.imwrite(str(idir / f"{nm}.jpg"), img)
            for j, (k, sub) in enumerate((("MA", "1. Microaneurysms"), ("HE", "2. Haemorrhages"), ("EX", "3. Hard Exudates"),
                                          ("SE", "4. Soft Exudates"), ("OD", "5. Optic Disc"))):
                if m[k].any():
                    d = out / "IDRiD/A. Segmentation/2. All Segmentation Groundtruths" / folder / sub
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{nm}_{k}.tif"), m[k])
        gdir = out / "IDRiD/B. Disease Grading/1. Original Images" / folder
        gdir.mkdir(parents=True, exist_ok=True)
        rows, loc = [], []
        for i in range(1, 9):
            g = rng.randint(0, 4)
            img, mm = fundus(S, g, rng)
            nm = f"IDRiD_{i + (0 if sp == 'train' else 400):03d}"
            cv2.imwrite(str(gdir / f"{nm}.jpg"), img)
            rows.append({"Image name": nm, "Retinopathy grade": g, "Risk of macular edema ": 0})
            loc.append({"Image No": nm, "X- Coordinate": mm["fovea"][0], "Y - Coordinate": mm["fovea"][1]})
        ldir = out / "IDRiD/C. Localization/2. Groundtruths/2. Fovea Center Location"
        ldir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(loc).to_csv(ldir / f"IDRiD_Fovea_Center_{'Training' if sp == 'train' else 'Testing'} Set_Markups.csv", index=False)
        lab = out / "IDRiD/B. Disease Grading/2. Groundtruths"
        lab.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(lab / f"IDRiD_Disease Grading_{'Training' if sp == 'train' else 'Testing'} Labels.csv", index=False)
    # e-ophtha EX
    for i in range(4):
        pdir = out / f"e-ophtha/e_ophtha_EX/EX/patient{i}"
        pdir.mkdir(parents=True, exist_ok=True)
        img, m = fundus(S, 3, rng)
        cv2.imwrite(str(pdir / f"img{i}.jpg"), img)
        adir = out / f"e-ophtha/e_ophtha_EX/Annotation_EX/patient{i}"
        adir.mkdir(parents=True, exist_ok=True)
        if m["EX"].any():
            cv2.imwrite(str(adir / f"img{i}_EX.png"), m["EX"])
    # APTOS
    ad = out / "aptos/train_images"
    ad.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(30):
        g = rng.randint(0, 4)
        img, _ = fundus(S, g, rng)
        cv2.imwrite(str(ad / f"ap{i:04d}.png"), img)
        rows.append({"id_code": f"ap{i:04d}", "diagnosis": g})
    pd.DataFrame(rows).to_csv(out / "aptos/train.csv", index=False)
    # Messidor-2 (external)
    md = out / "messidor2/IMAGES"
    md.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(16):
        g = rng.randint(0, 4)
        img, _ = fundus(S, g, rng)
        cv2.imwrite(str(md / f"m2_{i:03d}.png"), img)
        rows.append({"id_code": f"m2_{i:03d}.png", "diagnosis": g, "adjudicated_dme": 0, "adjudicated_gradable": 1})
    pd.DataFrame(rows).to_csv(out / "messidor2/messidor_data.csv", index=False)
    print("synthetic data in", out)


if __name__ == "__main__":
    main()
