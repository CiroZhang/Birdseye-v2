#!/bin/bash
# Regression check for refactors: rerun a few rallies through each stage into separate folders (never the real
# outputs), then compare with a saved copy.   usage: bash tests/golden.sh <save-dir>
# Then: python tests/compare.py <dir-before> <dir-after>
set -u
cd "$(dirname "$0")/.."
G=$1; mkdir -p $G
export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=outputs/cctv; U="d1026_0085 sf_0541"
rm -rf $C/_g_*
t() { local s=$(date +%s); "$@" > $G/log_$N.txt 2>&1; echo "$N rc=$? $(( $(date +%s)-s ))s"; }
HF=$C/hits_all_fk.json
## teacher, per rally (as teacher_rally.sh, into _g_ folders)
for u in $U; do
  export BMV_PCAM=selfcal BMV_ROBUST=reproj
  N=body_$u     t env BMV_VIMO=vimo_mv BMV_SIG_GROUND=0.03 BMV_TRI=1 BMV_CLOSE=1 BMV_DIR=_g_body python src/teacher/body_mv.py $u
  N=racket1_$u  t env RK_BODY=_g_body RK_DIR=_g_rk1 RK_SIG_GRIP=0.03 RK_TEACH=$C/teach_best RK_HITS=$HF python src/teacher/racket_mv.py $u
  N=shotfit_$u  t env SF_BODY=_g_body SF_RACKET=_g_rk1 SF_SIG_REACH=0.01 SF_OUT=_g_sf python src/teacher/shot_fit.py $HF $u
  N=racket2_$u  t env RK_HIT_HARD=1 RK_BODY=_g_body RK_DIR=_g_rk RK_SIG_GRIP=0.03 RK_TEACH=$C/teach_best RK_HITS=$HF RK_CONTACTS=$C/_g_sf python src/teacher/racket_mv.py $u
done
N=base_teacher t env T_OUT=_g_teach T_AIR=30 T_REACH=2.0 T_DV_SPARSE=0.5 T_GLOBAL=1 T_PCAM=1 PCAM_SHUTTLE=shuttle_streak_m T_G_ALL=1 T_G_SEG=1.0 T_G_PX=25 T_G_GAP=0.25 T_PCAM_PX=6 NPROC=2 python src/teacher/cctv_teach.py $U
N=players     t env ST_DIR=_g_st python src/teacher/simple_teacher.py players $U
N=hit_decode  t env HV_DIR=hitvid_lead34 HP_TRACK=mv HP_TEACH=teach_best HD_PRIOR=0.5 HD_SAME=-2 python src/teacher/hit_decode.py --label outputs/cctv/gt_hits_key147.json $G/hits.json $U
for d in _g_body _g_rk1 _g_sf _g_rk _g_teach _g_st; do mkdir -p $G/$d; cp -r $C/$d/. $G/$d/ 2>/dev/null; done
## student
E="ARCH=rallyphys STUDENT=1 TEACH=10 TEACH_DIR=teach_all XVIEW=0.05 SHUTTLE3D=20 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 TCON=20 RK_DETACH=obs CONTACT3D=20 RACKET_TOP=100 PRIOR=0"
N=xview_cctv  t env $E OMP_NUM_THREADS=2 XV_UIDS=d1026_0085,sf_0541,d1026_0258 TAG=sd0 python -u src/experiments/other_view/xview_eval.py student
cp outputs/xview/cctv_sd0_demo.json $G/
N=xview_drone  t env $E OMP_NUM_THREADS=2 DRONE_TRAIN=BD26+BD27+BD28+BD29+BD30 python -u - $G/drone_lf1_2rallies.json <<'PY'
import json, os, sys
sys.path[:0] = ["src/experiments/other_view"]
import xview_eval as X   # sets up the rest of sys.path
import train_rallynet as TR
import numpy as np
model = TR.load_model("lf1"); R = {}
for m, r in [("BD15", "Rally-1"), ("BD20", "Rally-3")]:
    top, off, sh, pl = X.drone_refs(m, r)
    f = TR.load_feats(os.path.join(TR.OBS, "drone", f"{m}__{r}.npz")); o = TR.infer(model, f)
    feet = np.where((f["present"] > 0)[..., None], o["joints"][:, :, [15, 16], :2].mean(2), np.nan)
    R[f"{m}__{r}"] = X.drone_score(top, sh, pl, shuttle=o["shuttle"], feet=feet)
json.dump(R, open(sys.argv[1], "w"))
PY
N=train       t env ARCH=rallyphys RK_DETACH=obs CONTACT3D=20 RACKET_TOP=100 DRONE_DEV=0 PRIOR=0 FOOT=0 HOLDOUT=outputs/jobs/holdout_dv.txt RK_TEACH_DIR=racket_tp RKT=100 XSIDE=0.2 B24_MINCAM=0 WORKERS=1 STUDENT=1 TEACH=10 TEACH_DIR=teach_all BODY_DIR=body_tp XVIEW=0.05 SHUTTLE3D=20 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 TCON=20 VCAM=0.5 SETS=cctv INIT=sd0 LR=1e-4 STEPS=6 SAVE_EVERY=100000 EVAL_EVERY=100000 SEED=0 TAG=_g_train python -u src/student/tf32run.py src/student/train_rallynet.py train
grep -vE "^\[?[0-9:]+\]?|it/s|s/it|elapsed|sec" $G/log_train.txt | grep -iE "step|loss" > $G/train_losses.txt; rm -f outputs/rallynet/_g_train*
## figures
N=viewer3d    t env $E TAG=sd0 NOVIDEO=1 python src/visualization/export_viewer3d.py $G/viewer3d d1026_0085
N=reproj      t env $E TAG=sd0 DA_TAG=lf1 python src/visualization/export_reproj.py $G/reproj d1026_0085 BD15__Rally-1
rm -rf $C/_g_*
echo GOLDEN_DONE
