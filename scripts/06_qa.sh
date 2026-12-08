#!/bin/bash
# Experiment 3 -- question answering on FBBench (Table 3). Training questions are generated from FineBadminton-20K
# with one rule (never from FBBench); the model reads the student's 3D as text. NOT yet rerun on sd0.
set -e
T=${T:-sd0}
export PYTHONUTF8=1
X=src/experiments/qa
E="ARCH=rallyphys STUDENT=1 TEACH=10 TEACH_DIR=teach_all XVIEW=0.05 SHUTTLE3D=20 BODY24=20 TMOT=3000 FREE_S=1 VTEACH=0 B24_SHAPE=5 FOOTV=60 TCON=20 RK_DETACH=obs CONTACT3D=20 RACKET_TOP=100 PRIOR=0"
python $X/fbqa2_build.py                                   # -> outputs/fbqa2/{train,val}.jsonl (checks: fbqa2_check.py, fbqa2_overlap.py)
python $X/qa_frames.py fb && python $X/qa_frames.py fb20k  # video frames for the video arm
for s in fb fb20k; do env $E TAG=$T SET=$s SCENE_DIR=qa_scene_$T python $X/qa_scene.py; done   # the student's 3D per clip
# fine-tuned rows (Qwen2.5-VL-7B / Qwen3.5-9B LoRA, ~48 GB GPU), env .venv_qa; COND = none | rgb | 2d | 3d
for c in none rgb 2d 3d; do
  FBQA=fbqa2 SKIP_TASK=roundcount COND=$c SCENE_DIR=qa_scene_$T MODEL=Qwen/Qwen2.5-VL-7B-Instruct .venv_qa/Scripts/python $X/qa_train.py
done
# API rows (OpenRouter; key in ~/.openrouter_key): arms typed3d, typed2d, video, none
for arm in typed3d typed2d video none; do
  SCENE_DIR=qa_scene_$T ARM_SUFFIX=_$T PER_TASK=100000 python $X/qa_api.py run google/gemini-3.8-flash $arm
done
python $X/qa_api.py score
