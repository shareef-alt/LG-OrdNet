#!/bin/bash
# Full training: stage 1 (segmentation) -> stage 2 (joint grading, lesion maps detached = final model),
# then evaluation on Messidor-2 (external) and the IDRiD test split.
# Usage:  sbatch slurm/train.sbatch            (NG=1 sbatch --gres=gpu:1 -c 8 slurm/train.sbatch for one GPU)
#SBATCH -J lgordnet
#SBATCH -N 1
#SBATCH --gres=gpu:3
#SBATCH -c 24
#SBATCH -t 3-00:00:00
#SBATCH -o %x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source slurm/env.sh
NG=${NG:-3}
COMMON="data.csv=$CSV data.num_workers=8 train.amp=bf16 train.batch_size=4 train.accum_steps=1"
RUN="torchrun --standalone --nproc_per_node $NG -m lg_ordnet.engine.train"
$RUN --config configs/stage1_seg.yaml  --set $COMMON train.out_dir=$RUNS/stage1_seg
$RUN --config configs/stage2_joint.yaml --set $COMMON train.init_from=$RUNS/stage1_seg/best.pt train.out_dir=$RUNS/stage2_detach
bash slurm/evaluate.sh $RUNS/stage2_detach/best.pt $RES/stage2_detach
