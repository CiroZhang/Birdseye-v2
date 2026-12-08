# Birdseye

A whole badminton rally in 3D from one broadcast camera: every player's 24 joints, their rackets, the shuttle and
every hit, in metres on the court.

**[Project page and live 3D demo](https://cirozhang.github.io/Birdseye-v2/)** (served from the `gh-pages` branch).

- **Teacher (offline, training only).** CCTV films each match with four synchronised cameras (broadcast, a fixed side
  camera, two close-ups). A physics fit over all four turns every training rally into 3D labels. No manual 3D annotation.
- **Student (what you run).** RallyPhys, a 6.6M-parameter transformer, sees only the broadcast view's 2D detections
  (court, shuttle, keypoints, racket boxes) and outputs the whole rally in 3D in one forward pass.

## Layout

```
src/
  detection/              2D detection + calibration. Scripts: CCTV ingest, TrackNet, YOLO pose/rackets, BirdsCourt,
                          side/close-up cameras, VIMO bodies, DroneData preprocessing + ground truth.
                          Modules: court.py (court + camera model), courtfit.py, camtrack.py, players.py, tracknet.py,
                          refine2d.py, tracks.py, twoview.py
  teacher/                four-camera teacher. Scripts: video hit detector, close-up self-calibration, body / racket /
                          shot fit, label export (teacher_rally.sh = one rally).
                          Modules: teacher.py, teacher_dense.py, hitgraph.py, rallyseg.py, shuttle3d.py (physics),
                          footlock.py, hitclf.py, pipeline.py, broadcast.py
  student/                train_rallynet.py (training + hit eval), side_obs.py / top_obs.py.
                          Modules: rallyphys.py (the network), rallynet.py, rally_obs.py (detections -> camera rays,
                          the model's input), vcam.py, poseprior.py, hitnet.py
  experiments/
    other_view/           held-out-view check (Table 1): xview_eval.py, eval_shuttle.py, racket_xview.py, summarize.py,
                          gvhmr_run.py; baseline re-implementations monotrack_fit.py, freetrack_fit.py
    stroke/               stroke recognition on BFMD and FineBadminton-20K (Table 2)
    qa/                   FBBench question answering (Table 3)
  visualization/          site exports: 3D viewer, teacher viewer, reprojection figure
scripts/                  00_setup.sh ... 06_qa.sh -- the whole pipeline in order, exact settings;
                          TrackNetV3.patch (Windows + 4K loading fix, applied by 00_setup.sh)
results/                  the paper's result files (per-rally errors, stroke scores)
  other_view/{students,baselines}   stroke/{bfmd,finebadminton}   qa/ (pending: rerun on the final student)
annotations/              the only hand-made inputs: train/test split, close-up court clicks, 147-rally hit answer key,
                          rally lists, stroke-test keep lists
```

`data/`, `outputs/` and `third_party/` are not in git (videos, intermediate files, checkpoints, other repos).
Every script resolves paths from the repo root, so run everything from there.

## Reproduce

```bash
pip install -r requirements.txt          # Python 3.13, CUDA 12.8; VIMO steps use a separate .venv_vimo (TRAM)
bash scripts/00_setup.sh                 # third-party repos at our commits, weights, annotations -> outputs/
bash scripts/01_detection.sh             # 2D detections + calibration (CCTV training footage, DroneData eval)
bash scripts/02_teacher.sh               # four-camera teacher -> outputs/cctv/teach_all, body_tp, racket_tp
bash scripts/03_student.sh               # sd0 (zero-shot) and lf1 (+ DroneData, label-free)
bash scripts/04_other_view.sh            # Table 1
bash scripts/05_stroke.sh                # Table 2
bash scripts/06_qa.sh                    # Table 3
python src/experiments/other_view/summarize.py results/other_view/students/*.json results/other_view/baselines/*.json
```

The scripts are the exact commands behind the paper. Two caveats:
- The hit-label decoder (02_teacher.sh, `hit_pick.py` / `hit_decode.py`) was originally run against an answer-key file
  (`gt_hits_mv.json`) that no longer exists, so `hits_all.json` can only be rebuilt approximately. Ship the released
  `outputs/cctv/hits_all.json` to reproduce the teacher exactly.
- Steps marked `[cluster]` ran as Slurm arrays and steps marked `[UNCONFIRMED]` have no surviving log of the exact
  flags; the line given is our best reconstruction.

## Results (from `results/`)

Held-out view, median of per-rally median errors (cm, ± 95% bootstrap half-width):

| | CCTV player | CCTV shuttle | DroneData player | DroneData shuttle |
|---|---|---|---|---|
| MonoTrack | | 246.0 ± 13.2 | | |
| FreeTrack | | 231.6 ± 15.6 | | |
| TRAM | 64.1 ± 3.4 | | 33.8 ± 0.9 | |
| GVHMR | 157.0 ± 4.5 | | 32.8 ± 1.1 | |
| Birdseye (zero-shot, sd0) | 8.1 ± 0.2 | 23.2 ± 1.2 | 22.0 ± 0.6 | 90.9 ± 5.3 |
| Birdseye + DroneData (lf1) | 8.1 ± 0.2 | 22.8 ± 1.3 | 25.3 ± 0.8 | 36.4 ± 2.1 |

Stroke recognition (accuracy / macro-F1, 3 seeds): Birdseye 3D — BFMD 81.5 / 74.8, FineBadminton-20K 82.1 / 80.0.
