#!/bin/bash
# Stage 2 -- the four-camera teacher: hits, bodies, rackets, shuttle -> 3D labels on every training frame.
# Run from the repo root after 01_detection.sh. CPU-heavy; per-rally steps run 20 at a time.
set -e
export PYTHONUTF8=1
U=outputs/jobs/teacher_uids.txt

## base teacher (seeds the hit labels and the racket grip prior) -> outputs/cctv/teach_best
T_OUT=teach_best T_AIR=30 T_REACH=2.0 T_DV_SPARSE=0.5 T_GLOBAL=1 T_PCAM=1 PCAM_SHUTTLE=shuttle_streak_m T_G_ALL=1 \
  T_G_SEG=1.0 T_G_PX=25 T_G_GAP=0.25 T_PCAM_PX=6 NPROC=30 python src/teacher/base_teacher.py run $(cat $U)

## video hit detector: clips around candidate hits, 4 labelling rounds, average of the last two models
HC_OUT=outputs/cctv/hitclips python src/teacher/hit_clips.py 10
HC_OUT=outputs/cctv/hitclips_lead HC_LEAD=12 HC_EXCLUDE=outputs/cctv/hit_answer_key_uids.json python src/teacher/hit_clips.py 8
# round 1 labels come from the base teacher; rounds 2-3 add audio-visual agreement (src/teacher/hit_audio.py)
python src/teacher/hit_model.py train hitclips hitvid_local                    # round 1
python src/teacher/hit_labels.py round2                                                    # -> labels2.json
LABELS=labels2.json python src/teacher/hit_model.py train hitclips hitvid_local2
python src/teacher/hit_model.py infer outputs/cctv/hitvid_local2/best.pt outputs/cctv/hitclips outputs/cctv/hitvid_local2/all_probs
python src/teacher/hit_labels.py round3 outputs/cctv/hitvid_local2/all_probs     # -> labels3.json
NW=12 BS=16 EPOCHS=3 LABELS=labels3.json python src/teacher/hit_model.py train hitclips hitvid_local3
NW=12 BS=16 EPOCHS=3 LABELS=labels3.json python src/teacher/hit_model.py train hitclips_lead hitvid_local4
for n in 3 4; do python src/teacher/hit_model.py infer outputs/cctv/hitvid_local$n/best.pt outputs/cctv/hitclips_lead outputs/cctv/hitvid_local$n/key_probs; done
# average the two models' per-frame probabilities -> outputs/cctv/hitvid_lead34/key_probs   [inline in the original run]
# decode hits (HD threshold 0.85 as in the paper) -> outputs/cctv/hits_all.json
HV_DIR=hitvid_lead34 HP_TRACK=mv HP_TEACH=teach_best HP_DENSE=1 python src/teacher/hit_decode.py pick outputs/cctv/gt_hits_key147.json outputs/cctv/gt_hits_mv.json   # [UNCONFIRMED: candidates file gt_hits_mv.json was lost]
HV_DIR=hitvid_lead34 HP_TRACK=mv HP_TEACH=teach_best HD_PRIOR=0.5 HD_SAME=-2 python src/teacher/hit_decode.py label outputs/cctv/gt_hits_key147.json outputs/cctv/hits_all.json $(cat $U)
python -c "import json; H=json.load(open('outputs/cctv/hits_all.json')); json.dump({u:[[int(h[0]),int(h[1])] for h in v] for u,v in H.items()}, open('outputs/cctv/hits_all_fk.json','w'))"

## players triangulated from broadcast + side (start point), close-up self-calibration
python src/teacher/triangulation.py players $(cat $U)
for v in p1 p2; do for s in d1026 sf; do python src/teacher/closeup_selfcal.py centre $v $s; done; done
for v in p1 p2; do cat $U | xargs -P 12 -n 20 python src/teacher/closeup_selfcal.py rally $v; done

## per rally: four-camera body fit -> racket -> shot fit -> racket pinned to the contacts (20 workers)
cat outputs/jobs/tp_uids_long.txt | xargs -P 20 -n 1 bash src/teacher/teacher_rally.sh

## export: labels on every frame (TX_ALL=1) -> outputs/cctv/teach_all, checked against the 147-rally hit answer key
TX_ALL=1 TX_SF=shot_fit_tp python src/teacher/export.py teach_all
TX_ALL=1 TX_SF=shot_fit_tp python src/teacher/export.py --eval outputs/cctv/gt_hits_key147.json
