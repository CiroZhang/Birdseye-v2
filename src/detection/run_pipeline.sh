#!/usr/bin/env bash
# Per-match preprocessing for DroneData: calibration (CPU) || TrackNet then pose (GPU).
# usage: bash src/detection/run_pipeline.sh BD17 BD18 ...
cd "$(dirname "$0")/../.."
python src/detection/calibrate_all.py "$@" >> outputs/calib_log.txt 2>&1 &
python src/detection/run_tracknet.py "$@" >> outputs/tracknet_log.txt 2>&1
python src/detection/run_pose.py "$@" >> outputs/pose_log.txt 2>&1
wait
echo "pipeline done: $*"
