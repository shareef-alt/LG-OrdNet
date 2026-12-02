#!/usr/bin/env bash
# Download the LG-OrdNet datasets that can be fetched by script, into $DATA (default ./datasets).
#
#   bash scripts/download_datasets.sh                # everything scriptable
#   bash scripts/download_datasets.sh aptos ddr      # selected datasets
#
# Scriptable (this script):  aptos  eyepacs  messidor2_grades  ddr  deepdrid  fives  maples
# Manual (login / form / email - see README "Datasets"): IDRiD, Messidor-2 images, e-ophtha, FGADR
#
# Requirements
#   * Kaggle API token: kaggle.com -> Settings -> API -> "Create New Token" -> ~/.kaggle/kaggle.json (chmod 600)
#   * On kaggle.com, open each competition once and click "Late Submission"/"I Understand and Accept" for its rules:
#       https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules
#       https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules
#   * pip install kaggle gdown maples-dr ; unzip, 7z (p7zip-full) for EyePACS multi-part zips
#   * Disk: about 70 GB for everything (EyePACS train alone ~35 GB). Use --eyepacs-skip-test (default) to avoid the 50 GB test set.
set -uo pipefail
DATA=${DATA:-$(pwd)/datasets}
mkdir -p "$DATA"
cd "$DATA" || exit 1
ALL=(aptos eyepacs messidor2_grades ddr deepdrid fives maples)
if [ $# -gt 0 ]; then TARGETS=("$@"); else TARGETS=("${ALL[@]}"); fi

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "missing '$1' -> $2"; return 1; }; }

aptos() {   # APTOS 2019: 3,662 graded train images (~9 GB)
  need kaggle "pip install kaggle" || return 1
  mkdir -p aptos2019 && cd aptos2019 || return 1
  kaggle competitions download -c aptos2019-blindness-detection && \
  unzip -qo aptos2019-blindness-detection.zip && rm -f aptos2019-blindness-detection.zip
  ls train_images | wc -l | xargs echo "APTOS train images:"; cd ..
}

eyepacs() { # EyePACS / Kaggle 2015: ~35k graded train images (train.zip.001-005, ~35 GB)
  need kaggle "pip install kaggle" || return 1; need 7z "apt-get install p7zip-full" || return 1
  mkdir -p eyepacs && cd eyepacs || return 1
  for f in trainLabels.csv.zip train.zip.001 train.zip.002 train.zip.003 train.zip.004 train.zip.005; do
    [ -f "$f" ] || kaggle competitions download -c diabetic-retinopathy-detection -f "$f" || return 1
  done
  unzip -qo trainLabels.csv.zip
  7z x -y train.zip.001 >/dev/null && rm -f train.zip.00*      # 7z joins the multi-part archive
  ls train | wc -l | xargs echo "EyePACS train images:"; cd ..
}

messidor2_grades() { # adjudicated grades (Krause et al. 2018); images come from ADCIS (manual)
  need kaggle "pip install kaggle" || return 1
  mkdir -p messidor2 && cd messidor2 || return 1
  kaggle datasets download -d google-brain/messidor2-dr-grades --unzip
  ls *.csv; cd ..
}

ddr() {     # DDR: 13,673 graded images + 757 lesion masks; Google Drive folder with 10 zip chunks
  need gdown "pip install gdown" || return 1
  mkdir -p ddr && cd ddr || return 1
  gdown --folder "https://drive.google.com/drive/folders/1z6tSFmxW_aNayUqVxx6h6bY4kwGzUTEC" -O . || {
    echo "Google Drive refused (quota/limit). Download the folder in a browser, or use Baidu:";
    echo "  https://pan.baidu.com/s/1560JK2pzxTN9Ny1TcmNasQ  (password ue0t)"; cd ..; return 1; }
  find . -name 'DDR-dataset.zip.0*' -exec mv {} . \; 2>/dev/null
  cat DDR-dataset.zip.0* > DDR-dataset.zip && unzip -qo DDR-dataset.zip && rm -f DDR-dataset.zip DDR-dataset.zip.0*
  find . -maxdepth 3 -type d | head -20; cd ..
}

deepdrid() { # DeepDRiD: images are in the GitHub repository (CC BY-SA 4.0)
  need git "install git" || return 1
  [ -d DeepDRiD/.git ] || git clone --depth 1 https://github.com/deepdrdoc/DeepDRiD.git
  find DeepDRiD/regular_fundus_images -name '*.jpg' | wc -l | xargs echo "DeepDRiD regular fundus images:"
}

fives() {   # FIVES: 800 images + vessel masks, figshare article 19688169
  mkdir -p fives && cd fives || return 1
  python - <<'EOF' || { cd ..; return 1; }
import json, urllib.request, subprocess
meta = json.load(urllib.request.urlopen("https://api.figshare.com/v2/articles/19688169"))
for f in meta["files"]:
    print("downloading", f["name"], round(f["size"] / 1e9, 2), "GB")
    subprocess.run(["curl", "-L", "-C", "-", "-o", f["name"], f["download_url"]], check=True)
EOF
  for z in *.zip *.rar; do [ -f "$z" ] && (unzip -qo "$z" 2>/dev/null || 7z x -y "$z" >/dev/null); done
  cd ..
}

maples() {  # MAPLES-DR labels (198 Messidor images). Images come from MESSIDOR (manual).
  python -c "import maples_dr" 2>/dev/null || pip install -q maples-dr
  python - <<'EOF'
import maples_dr
maples_dr.export_train_set("maples_dr/train/")
maples_dr.export_test_set("maples_dr/test/")
print("MAPLES-DR labels exported to maples_dr/ (fundus images: configure MESSIDOR path, see maples-dr docs)")
EOF
}

for t in "${TARGETS[@]}"; do
  log "== $t =="
  "$t" || echo "!! $t did not finish - see message above"
done

log "Manual downloads still needed (see README 'Datasets'):"
cat <<'EOF'
  IDRiD       https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid
              free IEEE account -> download A. Segmentation.zip, B. Disease Grading.zip, C. Localization.zip -> $DATA/idrid/
  Messidor-2  https://www.adcis.net/en/third-party/messidor2/  (academic request form) -> images into $DATA/messidor2/
  e-ophtha    https://www.adcis.net/en/third-party/e-ophtha/   (request form; emailed link valid 7 days) -> $DATA/eophtha/
  FGADR       sign the IIAI research-use agreement and email it to yizhou.szcn@gmail.com -> $DATA/fgadr/
EOF
du -sh "$DATA"/* 2>/dev/null
