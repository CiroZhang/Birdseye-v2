#!/bin/bash
# Stage 3 -- the student (RallyPhys): broadcast detections in -> 3D players, rackets, shuttle, hits.
# Zero-shot model = sd0 (CCTV teacher labels only). "+ DroneData" = lf1, label-free self-fine-tune on DroneData
# footage BD26-30 (no hits, no 3D labels). One RTX 5080; sa1..sd0 take ~1 day.
set -e
export PYTHONUTF8=1 OMP_NUM_THREADS=1
RUN="python -u src/student/tf32run.py src/student/train_rallynet.py train"

# side-camera observations used by the cross-view training term (XSIDE), 16 shards
for i in $(seq 0 15); do SO_SHARD=$i/16 python src/student/side_obs.py & done; wait
# top-drone observations for the label-free fine-tune (lf1 only)
python src/student/top_obs.py

BASE="ARCH=rallyphys RK_DETACH=obs CONTACT3D=20 RACKET_TOP=100 DRONE_DEV=0 PRIOR=0 FOOT=0 HOLDOUT=outputs/jobs/holdout_dv.txt RK_TEACH_DIR=racket_tp RKT=100 XSIDE=0.2 B24_MINCAM=0 WORKERS=16"
A="VTEACH=30 STUDENT=1 TEACH=10 TEACH_DIR=teach_all BODY_DIR=body_tp XVIEW=0.05 SHUTTLE3D=20"
B="STUDENT=1 TEACH=10 TEACH_DIR=teach_all BODY_DIR=body_tp XVIEW=0.05 SHUTTLE3D=20 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 TCON=20 VCAM=0.5"
go() { [ -f outputs/rallynet/$1.pt.done ] && return; env $BASE "${@:2}" TAG=$1 $RUN > outputs/rallyphys_$1.raw 2>&1 && touch outputs/rallynet/$1.pt.done; }
go sa1 $A SETS=cctv STEPS=20000 SAVE_EVERY=2000 EVAL_EVERY=100000
go sa2 $B SETS=cctv INIT=sa1 LR=1e-4 STEPS=4000 SAVE_EVERY=500 EVAL_EVERY=100000
go sa3 $B SETS=cctv INIT=sa2 LR=1e-4 STEPS=4000 SAVE_EVERY=500 EVAL_EVERY=100000
go sd0 $B SETS=cctv INIT=sa3 LR=1e-4 STEPS=4000 SAVE_EVERY=500 EVAL_EVERY=100000

# label-free DroneData fine-tune: lf0 = back drone only (input view), lf1 = + top drone (reported as "+ DroneData")
LF="ARCH=rallyphys RK_DETACH=obs CONTACT3D=0 RACKET_TOP=0 SHUTTLE3D=0 DRONE_DEV=1 DRONE_TRAIN=BD26+BD27+BD28+BD29+BD30 LABELFREE=1 PRIOR=0 FOOT=0 HOLDOUT=outputs/jobs/holdout_dv.txt RK_TEACH_DIR=racket_tp RKT=100 XSIDE=0.2 B24_MINCAM=0 STUDENT=1 TEACH=10 TEACH_DIR=teach_all BODY_DIR=body_tp XVIEW=0.05 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 TCON=20 VCAM=0.5 SETS=cctv INIT=sd0 LR=1e-4 STEPS=4000 SAVE_EVERY=500 EVAL_EVERY=100000 WORKERS=16"
lf() { [ -f outputs/rallynet/$1.pt.done ] && return; env $LF "${@:2}" TAG=$1 $RUN > outputs/rallyphys_$1.raw 2>&1 && touch outputs/rallynet/$1.pt.done; }
lf lf0 TOPVIEW=0
lf lf1 TOPVIEW=1
