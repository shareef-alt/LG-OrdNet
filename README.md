# LG-OrdNet: anatomy-anchored lesion evidence for diabetic retinopathy grading and referral

Code for the paper

> Shareef SK, Peneti S, Adudhodla M, Vemulapalli A, Bande V, Satyanarayana G.
> *Anatomy-anchored lesion evidence for interpretable diabetic retinopathy grading and uncertainty-based referral:
> a multi-dataset development and external validation study.* Submitted to BMC Medical Informatics and Decision Making, 2026.

LG-OrdNet segments retinopathy lesions, places them in anatomical quadrants defined by the optic disc–fovea axis,
turns each lesion × quadrant pair into an evidence token (mirroring the ICDR 4-2-1 rule), relates the tokens with a
small transformer and predicts a rank-consistent ordinal grade (CORN). Test-time augmentation with MC-dropout gives an
uncertainty score used to refer the least certain images to a human grader.

### Main results (single seed, Messidor-2 held out entirely)

| Test set | QWK (95% CI) | Accuracy | AUC referable DR | Sens / Spec (referable) | ECE |
|---|---|---|---|---|---|
| Messidor-2 (external, n = 1,744) | 0.850 (0.827–0.871) | 0.795 | 0.974 | 0.810 / 0.963 | 0.042 |
| IDRiD test (n = 103) | 0.814 (0.725–0.888) | — | 0.949 | 0.85 / 0.92 | 0.073 |

Referring the 20% most uncertain Messidor-2 images raises QWK on the rest from 0.850 to 0.897.
IDRiD lesion Dice: MA 0.42, HE 0.68, EX 0.76, SE 0.70; optic disc 0.95.

## Model

| Module | File | What it does |
|
Model size (ConvNeXt-S encoder): 56.1 M parameters. In the final model the lesion maps are **detached** before
the evidence tokens (`model.detach_lesion_maps: true` in `configs/stage2_joint.yaml`), so the grading loss does not
change the segmentation decoder; without this, soft-exudate segmentation collapsed.

## 1. Install

```bash
python -m venv ~/venvs/lgordnet && source ~/venvs/lgordnet/bin/activate      # Python 3.10–3.12
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick your CUDA
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.11, PyTorch 2.11 (CUDA 12.8) on NVIDIA A100 80 GB GPUs.

## 2a. Download the datasets

Scriptable (needs a Kaggle API token in `~/.kaggle/kaggle.json`, and the APTOS + EyePACS competition rules
accepted once on kaggle.com):

```bash
pip install kaggle gdown maples-dr && sudo apt-get install -y p7zip-full
DATA=/data bash scripts/download_datasets.sh            # aptos eyepacs messidor2_grades ddr deepdrid fives maples
```

| Dataset | Source | Access | Size (approx.) |
|---|---|---|---|
| APTOS 2019 | Kaggle competition `aptos2019-blindness-detection` | accept rules | ~10 GB |
| EyePACS (train) | Kaggle competition `diabetic-retinopathy-detection` (train.zip.001–005) | accept rules | ~35 GB |
| Messidor-2 grades | Kaggle dataset `google-brain/messidor2-dr-grades` | free | <1 MB |
| DDR | Google Drive folder from github.com/nkicsl/DDR-dataset (Baidu mirror if Drive quota hits) | free, CC BY-NC-SA 4.0 | 10 zip chunks |
| DeepDRiD | `git clone github.com/deepdrdoc/DeepDRiD` | free, CC BY-SA 4.0 | 2.7 GB (verified) |
| FIVES | figshare article 19688169 | free | ~2 GB |
| MAPLES-DR labels | `pip install maples-dr` (figshare) | free | small; images = MESSIDOR |
| **IDRiD** | ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid | free IEEE login; download A, B and **C. Localization** (fovea) | ~0.6 GB |
| **Messidor-2 images** | adcis.net/en/third-party/messidor2/ | academic request form | ~2.5 GB |
| **e-ophtha** | adcis.net/en/third-party/e-ophtha/ | request form; emailed link valid 7 days | 215 MB |
| **FGADR** | csyizhou.github.io/FGADR | sign the IIAI agreement, email yizhou.szcn@gmail.com | 1,842 images |

Bold = manual. Put each in `$DATA/<name>/` and run the importers below. Verified on the real DeepDRiD release:
2,000 regular-fundus images, 500 patients, train 1,200 / val 400 / test 400 (the importer ignores the
ultra-widefield images, which reuse the same file names).

## 2. Prepare data

Download each dataset (see the dataset table in the survey doc), then import each into the unified CSV.
Each importer documents the folder layout it expects at the top of `lg_ordnet/data/prepare.py`.

```bash
python -m lg_ordnet.data.prepare --dataset ddr       --root /data/DDR-dataset --out csv/ddr.csv
python -m lg_ordnet.data.prepare --dataset idrid     --root /data/IDRiD       --out csv/idrid.csv   # incl. C. Localization (fovea)
python -m lg_ordnet.data.prepare --dataset fgadr     --root /data/FGADR       --out csv/fgadr.csv
python -m lg_ordnet.data.prepare --dataset eophtha   --root /data/e-ophtha    --out csv/eophtha.csv
python -m lg_ordnet.data.prepare --dataset fives     --root /data/FIVES       --out csv/fives.csv
python -m lg_ordnet.data.prepare --dataset aptos     --root /data/aptos2019   --out csv/aptos.csv
python -m lg_ordnet.data.prepare --dataset eyepacs   --root /data/eyepacs     --out csv/eyepacs.csv
python -m lg_ordnet.data.prepare --dataset deepdrid  --root /data/DeepDRiD    --out csv/deepdrid.csv
python -m lg_ordnet.data.prepare --dataset messidor2 --root /data/messidor2   --out csv/messidor2.csv
```

**Check every printed count against the dataset paper** (e.g. IDRiD: 81 segmentation images, 516 graded;
DDR: 757 segmentation images). If a count is off, the folder layout differs; adjust the importer or use
`--dataset generic --csv your_labels.csv`.

Mask convention in the CSV: a path = annotated; `EMPTY` = annotated but no lesion of that type;
empty cell = not annotated (excluded from the loss). This is what lets e-ophtha (EX or MA only) and FIVES
(vessels only) be mixed with fully annotated sets.

Cache (border crop → square → 1024 px → CLAHE on luminance), then build patient-level splits:

```bash
python -m lg_ordnet.data.preprocess --csv csv/*.csv --out cache --size 1024 --workers 16
python -m lg_ordnet.data.make_splits --csv cache/*.cached.csv --out data/master.csv
# if you also train on MAPLES-DR, list its Messidor image names so they are kept out of training:
#   --exclude-overlap maples_stems.txt
```

Then check for duplicate photographs between training and test data (same photo under two names, which a
patient-level split cannot catch). It found a real case in DeepDRiD's own release (test 420_l2 = val 410_l1):

```bash
python -m lg_ordnet.data.check_leakage --csv data/master.csv --out results/leakage_pairs.csv --write-clean data/master_clean.csv
```
If pairs are found, evaluate on `master_clean.csv` (no retraining needed) and report the number removed.

`make_splits` keeps official splits (DDR, IDRiD, FIVES, DeepDRiD), splits the rest **by patient**,
puts Messidor-2 and DeepDRiD-test in `external`, and moves any patient that appears in two splits to the
more held-out one (prints a warning). APTOS has no patient IDs and is used for training/validation only.


## 3. Train

The datasets themselves are not redistributed here; see section 2a for where to get them.

On a Slurm cluster (edit `slurm/env.sh` first):

```bash
sbatch slurm/train.sbatch                                  # 3 GPUs: stage 1 -> stage 2 -> evaluation
NG=1 sbatch --gres=gpu:1 -c 8 slurm/train.sbatch           # or on one GPU
```

Without Slurm:

```bash
torchrun --standalone --nproc_per_node 1 -m lg_ordnet.engine.train --config configs/stage1_seg.yaml \
    --set data.csv=data/master_clean.csv train.amp=bf16 train.batch_size=4 train.out_dir=runs/stage1_seg
torchrun --standalone --nproc_per_node 1 -m lg_ordnet.engine.train --config configs/stage2_joint.yaml \
    --set data.csv=data/master_clean.csv train.amp=bf16 train.batch_size=4 \
          train.init_from=runs/stage1_seg/best.pt train.out_dir=runs/stage2_detach
```

`configs/stage3_semi.yaml` (mean-teacher fine-tuning on unlabelled images) is included but did not help
(ΔQWK −0.007) and is not part of the reported model.

## 4. Evaluate

```bash
bash slurm/evaluate.sh runs/stage2_detach/best.pt results/stage2_detach
```

Runs 8 passes (flip TTA + MC-dropout), fits the temperature and the per-class segmentation thresholds on the
validation split, and writes `metrics.json` and `predictions.csv` (grade, prediction, uncertainty, P(grade > k),
16 lesion × quadrant evidence scores, per-quadrant haemorrhage counts, fovea position) for Messidor-2 and IDRiD.

Figure 3 of the paper (example images with quadrants, lesion overlay and evidence grid):

```bash
python scripts/fig_examples.py --ckpt runs/stage2_detach/best.pt \
    --pred results/stage2_detach/messidor2/predictions.csv --out figs/fig_examples
```

## 5. Ablations and significance tests

```bash
sbatch --array=0-7%2 slurm/ablations.sbatch
python scripts/paired_bootstrap.py --ref results/stage2_detach/messidor2/predictions.csv \
    --other results/abl_c2_no_rule421/messidor2/predictions.csv --n 2000
```

| Config | Change | Messidor-2 ΔQWK | p |
|---|---|---|---|
| `b0_plain_classifier` | ConvNeXt-S + softmax, no lesion branch | −0.027 | 0.016 |
| `c2_no_rule421` | no 4-2-1 rule hinge | −0.020 | 0.027 |
| `c2_no_clinical` | no clinical-consistency loss | −0.008 | n.s. |
| `c1_image_quadrants` | image-centre quadrants instead of OD–fovea frame | −0.005 | 0.48 |
| `c1_no_quadrants` | whole-image lesion pooling | 0.000 | n.s. |
| `c1_gap_pooling` | global average pooling instead of lesion tokens | +0.002 | n.s. |
| `c2_softmax_ce` | softmax head instead of CORN | +0.001 | n.s. |
| `c3_maps_not_detached` | grading loss also trains the decoder | +0.008 | n.s. |

## 6. Smoke test (CPU, ~2 minutes, no downloads)

```bash
bash tests/smoke_test.sh
```

Builds fake DDR / IDRiD / e-ophtha / APTOS / Messidor-2 folders, runs prepare → preprocess → splits →
stages 1–3 → evaluation with a tiny encoder. On this synthetic data a 40-epoch run reached lesion Dice ≈ 0.61
and external QWK ≈ 0.94, which only shows the pipeline learns; it says nothing about real performance.

## Notes and known limitations

* **Fovea labels.** The FV channel is trained on the IDRiD localization fovea centres (516 images). Add more with
  `--dataset generic` and `fovea_x, fovea_y` columns (e.g. ADAM, REFUGE, PALM). With few fovea labels, the frame
  falls back to placing the fovea 2.5 disc diameters from the OD; check the frame-mode rates in `metrics.json`.
* **Quadrant orientation.** Nasal/temporal follows the OD–fovea axis, so it is correct for left and right eyes.
  "Superior" is the side pointing up in the image, which is right for standard photographs but not under the
  flips/rotations used as training augmentation; the 4-2-1 rule needs all four quadrants, so the rule is unaffected.
* **Haemorrhage counts** are connected components of the HE mask. Touching haemorrhages merge into one component,
  so counts are a lower bound; `loss.he_per_quadrant` (default 20, the ICDR value) can be tuned on validation data.
* Under DDP with `accum_steps > 1`, gradients are synchronised every micro-step (correct, slightly slower).
* DDR has no patient IDs, so its official split is used; IDRiD segmentation and grading images use different
  names and are treated as different patients — check for overlap if you add your own data.
* Report results as mean ± SD over 3 seeds (`--set train.seed=1`, etc.).

## Citation

If you use this code, please cite the paper above (see `CITATION.cff`) and our earlier IC2T work:

> Jagadesh BN, Karthik MG, Siri D, Shareef SKK, Mantena SV, Vatambeti R. Segmentation using the IC2T model and
> classification of diabetic retinopathy using the rock hyrax swarm-based coordination attention mechanism.
> IEEE Access. 2023;11:124441–58. https://doi.org/10.1109/ACCESS.2023.3330436

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences and terms of use; several (DDR, e-ophtha,
Messidor-2, IDRiD) are for non-commercial research only.

This is research code. It is not a medical device and must not be used for clinical decisions.

Contact: Sk Khaja Shareef, khaja.sk08@gmail.com
