#!/bin/bash
# Stage 1 -- 2D detection and calibration (off-the-shelf models only). Run from the repo root.
# Python: system env (requirements.txt); VIMO steps use .venv_vimo (TRAM's requirements); BirdsCourt runs in WSL
# (/root/bc_venv, called by fb_birdscourt.py). Lines marked [cluster] were run as Slurm arrays; same command, one task.
set -e
export PYTHONUTF8=1

## CCTV (training footage: broadcast + side + two close-ups per rally). Raw day videos in data/cctv/<session>/<id>.mp4 (ids below).
# Per session: scan, audio sync, rally cut, broadcast shuttle/pose/court/racket/VIMO, side calibration + shuttle,
# broadcast-side triangulation, split, base teacher. (Video URLs were collected by hand: src/ingest/cctv_fetch.py.)
bash src/ingest/cctv_ingest.sh d1026 tv=i000013m0uy side=s0000195od1 p1=k000091zgym p2=p0000721zix
bash src/ingest/cctv_ingest.sh sf    tv=z000017wzyg side=u000090125j p1=t000091un9z p2=player2_6wBe
cp annotations/split.json outputs/cctv/split.json      # keep the paper's fixed split (cctv_ingest re-runs cctv_split)

# side-camera pose for all 1,744 rallies [cluster]  -> outputs/cctv_side/pose_side
for t in 0 1 2 3; do python src/detection/people.py clips data/cctv/clips_side outputs/cctv_side/pose_side $t 4; done
# racket boxes in the side view and both close-ups [cluster]  -> outputs/cctv_{side,p1,p2}/racket
ls data/cctv/clips_side | sed 's/\.mp4$//' > outputs/jobs/all_uids.txt
for v in side p1 p2; do for t in 0 1 2 3; do
  python src/detection/rackets.py clips data/cctv/clips_$v outputs/cctv_$v/racket outputs/jobs/all_uids.txt $t 4; done; done
# close-up pose (768 px) -> outputs/cctv_p{1,2}/pose   [UNCONFIRMED flags: the original pass used the defaults]
for v in p1 p2; do FB_SET=cctv_$v POSE_ONLY=1 python src/detection/broadcast.py detect; done
# broadcast audio (16 kHz) for the hit labels
python src/ingest/cctv_audio.py

# close-up cameras: start from the hand-clicked court points, per-rally calibration, shuttle streaks
python src/detection/closeup_cameras.py clicks
for v in p1 p2; do
  python src/detection/closeup_cameras.py rally $v $(cat outputs/jobs/teacher_uids.txt)
  python src/detection/shuttle_closeup.py $v $(cat outputs/jobs/teacher_uids.txt)
done
# multi-view player tracks (broadcast + side + close-ups), 8 parts in parallel
split -n l/8 -d outputs/jobs/teacher_uids.txt outputs/jobs/mv_part_
for i in 0 1 2 3 4 5 6 7; do python src/detection/multiview_people.py run $(cat outputs/jobs/mv_part_0$i) & done; wait
# VIMO bodies: broadcast (4 people, multi-view boxes) and both close-ups
VIMO_MV=1 VIMO_N4=1 VIMO_DIR=vimo_mv FB_SET=cctv POSE_DIR=pose1280 .venv_vimo/Scripts/python src/teacher/vimo.py broadcast $(cat outputs/jobs/teacher_uids.txt)
.venv_vimo/Scripts/python src/teacher/vimo.py closeup p1 & .venv_vimo/Scripts/python src/teacher/vimo.py closeup p2 & wait

## DroneData (evaluation only: back drone = input, top drone = held-out view)
python src/ingest/dronedata_download.py
M="BD12 BD13 BD14 BD15 BD16 BD17 BD18 BD19 BD20 BD21 BD22 BD23 BD26 BD27 BD28 BD29 BD30"
bash src/detection/dronedata.sh $M                  # yellow-line calibration, TrackNet, back-view pose
python src/detection/dronedata.py gt $M                    # two-drone 3D shuttle ground truth -> outputs/gt, data/relabeled
python src/detection/calibrate.py dronedata $M            # BirdsCourt calibration -> outputs/calib_bc/<match>
python src/detection/rackets.py dronedata $M
python src/detection/people.py dronedata_top $M
python src/detection/rackets.py dronedata_top $M
python src/detection/dronedata_poses.py $M           # two-drone 3D players -> outputs/pose3d
python src/student/rays.py build drone
.venv_vimo/Scripts/python src/teacher/vimo.py dronedata $M   # TRAM baseline on DroneData [UNCONFIRMED: _bc variant]
