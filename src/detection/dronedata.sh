#!/usr/bin/env bash
# Per-match preprocessing for DroneData: calibration (CPU) || TrackNet then pose (GPU).
# usage: bash src/detection/dronedata.sh BD17 BD18 ...
cd "$(dirname "$0")/../.."
python src/detection/calibrate.py dronedata_lines "$@" >> outputs/calib_log.txt 2>&1 &
python src/detection/shuttle.py dronedata "$@" >> outputs/tracknet_log.txt 2>&1
python src/detection/people.py dronedata "$@" >> outputs/pose_log.txt 2>&1
wait
echo "pipeline done: $*"
