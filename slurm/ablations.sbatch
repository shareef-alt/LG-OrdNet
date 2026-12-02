#!/bin/bash
# Stage-2 ablations, each started from the same stage-1 checkpoint (B0 starts from ImageNet weights).
# Usage:  sbatch --array=0-7%2 slurm/ablations.sbatch
#SBATCH -J lg_abl
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 1-00:00:00
#SBATCH -o %x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
ABL=(c1_gap_pooling c1_no_quadrants c1_image_quadrants c2_no_clinical c2_no_rule421 c2_softmax_ce b0_plain_classifier c3_maps_not_detached)
A=${ABL[$SLURM_ARRAY_TASK_ID]}
OUT=$RUNS/abl_$A
INIT="train.init_from=$RUNS/stage1_seg/best.pt"
[ "$A" = b0_plain_classifier ] && INIT=""
python -m lg_ordnet.engine.train --config configs/ablations/$A.yaml --set data.csv=$CSV data.num_workers=8 \
    train.amp=bf16 train.batch_size=4 train.accum_steps=1 $INIT train.out_dir=$OUT
bash slurm/evaluate.sh $OUT/best.pt $RES/abl_$A
