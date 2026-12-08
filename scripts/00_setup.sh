#!/bin/bash
# One-time setup: third-party code at the exact commits we used, detector weights, and the hand-made annotations
# copied to where the pipeline reads them. Run from the repo root.
set -e
mkdir -p third_party outputs/cctv outputs/jobs outputs/rallynet data
clone() { [ -d third_party/$1 ] || git clone -q $2 third_party/$1; git -C third_party/$1 checkout -q $3; }
clone TrackNetV3   https://github.com/qaz812345/TrackNetV3                           6eda442
clone BirdsCourt   https://github.com/CiroZhang/BirdsCourt.git                       0f79b85
clone tram         https://github.com/yufu-wang/tram.git                             4861c11
clone bst          https://github.com/Va6lue/BST-Badminton-Stroke-type-Transformer   c93acfa
clone FreeTrack    https://github.com/Alexanderyk6/FreeTrack.git                     13093b7   # baseline (reference)
mkdir -p third_party/ext; clone ext/monotrack https://github.com/jhwang7628/monotrack.git 39e9227  # baseline (reference)
git -C third_party/TrackNetV3 apply ../../third_party_patches/TrackNetV3.patch 2>/dev/null || true
# third_party/birdseye_v1 (shuttle_physics.py + action/): Birdseye v1 code, ships with the release bundle.
# TrackNetV3 checkpoints -> third_party/TrackNetV3/ckpts/TrackNet_best.pt (from the TrackNetV3 README).
# TRAM/VIMO: third_party/tram/data/pretrain/vimo_checkpoint.pth.tar and data/smpl/SMPL_NEUTRAL.pkl (TRAM README,
#   SMPL needs registration), then:  python src/detection/smpl_dechumpy.py third_party/tram/data/smpl/SMPL_NEUTRAL.pkl
# YOLOv8 weights (downloaded by ultralytics on first use):
mkdir -p third_party/weights
for w in yolov8x-pose.pt yolov8x.pt; do
  [ -f third_party/weights/$w ] || ( cd third_party/weights && python -c "from ultralytics import YOLO; YOLO('$w')" )
done
# hand-made inputs: fixed train/test split, close-up court clicks, the hit answer key, rally lists
cp -n annotations/split.json annotations/gt_hits_key147.json annotations/hit_answer_key_uids.json outputs/cctv/
cp -rn annotations/pcam_clicks outputs/cctv/
cp -n annotations/holdout_dv.txt annotations/heldout_uids.txt annotations/teacher_uids.txt annotations/tp_uids_long.txt outputs/jobs/
cp -n annotations/stroke_keep_bfmd.txt annotations/stroke_keep_fbs.txt outputs/
echo "setup done"
