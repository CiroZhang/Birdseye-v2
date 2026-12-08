#!/bin/bash
# Experiment 1 -- other-view check (Table 1): reconstruct from the input view only, project into a camera the method
# never saw (CCTV side camera / DroneData top drone), compare with that camera's own detections.
# Writes outputs/xview/*.json; the paper's files are copied in results/other_view/.
set -e
export PYTHONUTF8=1 OMP_NUM_THREADS=2
E="ARCH=rallyphys STUDENT=1 TEACH=10 TEACH_DIR=teach_all XVIEW=0.05 SHUTTLE3D=20 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 TCON=20 RK_DETACH=obs CONTACT3D=20 RACKET_TOP=100 PRIOR=0"
D="DRONE_TRAIN=BD26+BD27+BD28+BD29+BD30"
X=src/experiments/other_view

## students (sd0 = zero-shot, lf1 = + DroneData)
for t in sd0 lf1; do
  env $E TAG=$t python -u $X/xview_eval.py student          > outputs/xview/log_cctv_$t.txt    # players + shuttle, CCTV
  env $E $D TAG=$t python -u $X/xview_eval.py drone_student  > outputs/xview/log_drone_$t.txt   # players + shuttle, DroneData
  env $E DRONE_DEV=1 TAG=$t python -u src/student/train_rallynet.py eval > outputs/xview/log_hits_$t.txt   # hits (dev BD12-14)
  env $E python -u $X/racket_xview.py cctv $t               > outputs/xview/log_racket_cctv_$t.txt
  env $E $D python -u $X/racket_xview.py drone $t           > outputs/xview/log_racket_drone_$t.txt
done

## baselines
python $X/xview_eval.py baselines 8 && REDO_ERRORS=1 python $X/xview_eval.py baselines 8   # MonoTrack, TRAM on CCTV
python $X/xview_eval.py freetrack 12                                                       # FreeTrack on CCTV
python $X/xview_eval.py drone_tram                                                         # TRAM on DroneData
# GVHMR: needs a GVHMR checkout in third_party/GVHMR (or set GVHMR=...) and its own Python env; one GPU, ~1 min/rally.
python $X/gvhmr_run.py --uids $(python -c "import json;print(*json.load(open('annotations/split.json'))['test'])")   # CCTV -> outputs/gvhmr/raw_cctv
# [UNCONFIRMED] DroneData run: same script on the 288 BD15-BD23 back-drone rallies with --clips/--calib/--prep/--out
#   pointing at the drone clips and per-rally BirdsCourt back-camera calibrations ({"cam": ...} json per rally).
python $X/gvhmr_extract.py outputs/gvhmr/raw_cctv outputs/gvhmr/cctv
python $X/gvhmr_extract.py outputs/gvhmr/raw_drone outputs/gvhmr/drone
python $X/xview_eval.py gvhmr && python $X/xview_eval.py drone_gvhmr
M="BD15 BD16 BD17 BD18 BD19 BD20 BD21 BD22 BD23"
XTOP=1 DRONE_CALIB=calib_bc python $X/eval_shuttle.py --hits detected --methods v1,v2,mt --workers 8 --tag xtop_base $M   # MonoTrack shuttle, DroneData
XTOP=1 DRONE_CALIB=calib_bc python $X/eval_shuttle.py --hits detected --methods ft,mt --workers 8 --tag xtop_ft $M       # FreeTrack shuttle, DroneData

## figures / site
# reprojection comparison: env $E TAG=sd0 DA_TAG=lf1 python src/visualization/export_reproj.py <out> <rally ids>; python src/visualization/reproj_index.py <out>
# 3D viewer data:          env $E TAG=sd0 python src/visualization/export_viewer3d.py <out> <rally ids>
