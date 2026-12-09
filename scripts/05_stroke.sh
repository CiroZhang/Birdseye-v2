#!/bin/bash
# Experiment 2 -- stroke recognition (Table 2) on BFMD (ShuttleSet broadcast) and FineBadminton-20K: a small classifier
# on the student's 3D (bodies + own shuttle and rackets), 3 seeds. Paper files: results/stroke/.
set -e
T=${T:-sd0}
export PYTHONUTF8=1 OMP_NUM_THREADS=4
S="ARCH=rallyphys STUDENT=1 TEACH=10 TEACH_DIR=teach_all XVIEW=0.05 SHUTTLE3D=20 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 PRIOR=0 FOOT=0 TCON=20 J24=1 TAG=$T"
X=src/experiments/stroke
BUILD=third_party/birdseye_v1/action/build_training_data_selfdetected.py
# BFMD (data/bfmd/v2 = BFMD clips + labels prepared as in Birdseye v1)
env $S CUDA_VISIBLE_DEVICES=-1 OUT_SD=${T}_sd        python -u $X/export_student.py
env $S CUDA_VISIBLE_DEVICES=-1 OUT_SD=${T}own_sd OWN=1 python -u $X/export_student.py
mkdir -p data/bfmd/$T && cp -r data/bfmd/v2/annotations data/bfmd/$T/
BFMD_DATA_ROOT=data/bfmd/$T BFMD_SELFDETECTED_ROOT=data/bfmd/${T}_sd python -u $BUILD
# FineBadminton-20K (src/ingest/finebadminton20k.py prepares data/fb20k)
env $S CUDA_VISIBLE_DEVICES=-1 REP=$T OWN=1 python -u $X/export_finebadminton.py
env $S CUDA_VISIBLE_DEVICES=-1 REP=$T OWN=1 FILL=1 OUT_REP=${T}fill python -u $X/export_finebadminton.py
BFMD_DATA_ROOT=data/fbs/${T}own BFMD_SELFDETECTED_ROOT=data/fbs/${T}own_sd python -u $BUILD
# classifier
export CFG=w32_d192_l4 BS=64 REFIT=1 FEAT=own
BFMD_DATA_ROOT=data/bfmd/$T    SD=$PWD/data/bfmd/${T}own_sd KEEP=outputs/stroke_keep_bfmd.txt TAG=${T}own_w32_refit     python -u $X/classifier.py
BFMD_DATA_ROOT=data/fbs/${T}own SD=$PWD/data/fbs/${T}fill_sd KEEP=outputs/stroke_keep_fbs.txt TAG=fbs_${T}own_w32_refit python -u $X/classifier.py

# baselines (independent of the student): VIMO 3D (FEAT=pose on data/bfmd/v2, data/fbs/vimo), 2D (export_2d.py ->
# data/bfmd/k2d, data/fbs/2d), CNN on frames (INPUT=rgb, frames from frames.py), VideoMAE (video_baseline.py),
# BST / BST-CG-AP / TemPose (skeleton_baselines.py run with STAGE=build, then STAGE=train MODEL=...; SET=fbs W=32 for FB20K).
