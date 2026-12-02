#!/bin/bash
# evaluate.sh <checkpoint> <out_dir>
# 8 passes (flip TTA + MC-dropout), temperature fitted on validation, segmentation thresholds tuned on validation.
set -euo pipefail
CK=$1; OUT=$2; CSV=${CSV:-data/master_clean.csv}
EV="python -m lg_ordnet.engine.evaluate --ckpt $CK --csv $CSV --passes 8 --calibrate-on val --tune-seg-thr-on val --workers 8"
$EV --split external --datasets messidor2 --out $OUT/messidor2
$EV --split test     --datasets idrid     --out $OUT/idrid_test
