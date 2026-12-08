#!/bin/bash
# teacher, one rally: body fit -> racket (hands) -> shot fit -> racket pinned to the contacts
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BMV_PCAM=selfcal BMV_ROBUST=reproj
HF=outputs/cctv/hits_all_fk.json; u=$1
[ -f outputs/cctv/body_tp/$u.npz ] || BMV_VIMO=vimo_mv BMV_SIG_GROUND=0.03 BMV_TRI=1 BMV_CLOSE=1 BMV_DIR=body_tp python src/teacher/body_mv.py $u || exit 1
[ -f outputs/cctv/racket_tp1/$u.npz ] || RK_BODY=body_tp RK_DIR=racket_tp1 RK_SIG_GRIP=0.03 RK_TEACH=outputs/cctv/teach_best RK_HITS=$HF python src/teacher/racket_mv.py $u || exit 1
[ -f outputs/cctv/shot_fit_tp/$u.json ] || SF_BODY=body_tp SF_RACKET=racket_tp1 SF_SIG_REACH=0.01 SF_OUT=shot_fit_tp python src/teacher/shot_fit.py $HF $u || exit 1
[ -f outputs/cctv/racket_tp/$u.npz ] || RK_HIT_HARD=1 RK_BODY=body_tp RK_DIR=racket_tp RK_SIG_GRIP=0.03 RK_TEACH=outputs/cctv/teach_best RK_HITS=$HF RK_CONTACTS=outputs/cctv/shot_fit_tp python src/teacher/racket_mv.py $u || exit 1
