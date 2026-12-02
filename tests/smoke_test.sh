#!/usr/bin/env bash
# End-to-end CPU smoke test on synthetic data (no downloads). Run from the repository root.
set -euo pipefail
W=${1:-/tmp/lg_smoke}
rm -rf "$W"; mkdir -p "$W/csv"
python tests/make_synthetic.py --out "$W/raw"
for d in ddr idrid eophtha aptos; do
  python -m lg_ordnet.data.prepare --dataset $d --root "$W/raw" --out "$W/csv/$d.csv"
done
# messidor2 gets its own root, otherwise the importer also picks up the IDRiD grading CSV
python -m lg_ordnet.data.prepare --dataset messidor2 --root "$W/raw/messidor2" --out "$W/csv/messidor2.csv"
python -m lg_ordnet.data.preprocess --csv "$W"/csv/*.csv --out "$W/cache" --size 128 --workers 2
python -m lg_ordnet.data.make_splits --csv "$W"/cache/*.cached.csv --out "$W/master.csv"
S="data.csv=$W/master.csv data.size=128 data.num_workers=0 data.samples_per_epoch=16 data.val_max_images=8 \
   model.encoder.name=convnext_atto model.encoder.pretrained=false model.encoder.grad_ckpt=false \
   train.epochs=2 train.batch_size=2 train.accum_steps=1 train.warmup_epochs=1 train.amp=none data.datasets=null"
python -m lg_ordnet.engine.train --config configs/stage1_seg.yaml   --set $S data.crop=64 train.out_dir=$W/s1
python -m lg_ordnet.engine.train --config configs/stage2_joint.yaml --set $S train.init_from=$W/s1/best.pt train.out_dir=$W/s2
python -m lg_ordnet.engine.train --config configs/stage3_semi.yaml  --set $S "data.unlab_datasets=[aptos]" train.init_from=$W/s2/best.pt train.out_dir=$W/s3
python -m lg_ordnet.engine.evaluate --ckpt $W/s3/best.pt --csv $W/master.csv --split external --passes 4 \
   --calibrate-on val --workers 0 --out $W/eval
echo "SMOKE TEST PASSED -> $W/eval/metrics.json"
