<div align="center">

# Birdseye: Full 3D Rally Reconstruction from Monocular Badminton Video

[![Project page](https://img.shields.io/badge/Project-Page-1d6b4c?style=for-the-badge)](https://cirozhang.github.io/Birdseye-v2/)
[![Interactive 3D viewer](https://img.shields.io/badge/Interactive-3D%20Viewer-2563eb?style=for-the-badge)](https://cirozhang.github.io/Birdseye-v2/viewer/)
[![Paper](https://img.shields.io/badge/Paper-arXiv%20(coming)-b31b1b?style=for-the-badge)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555?style=for-the-badge)](LICENSE)

<a href="https://cirozhang.github.io/Birdseye-v2/viewer/"><img src="assets/example.png" alt="A Birdseye reconstruction in the interactive viewer, next to the broadcast video and the network's input" width="100%"></a>

<sub>Click the image to open the interactive viewer: orbit around any rally, switch cameras, and compare with the broadcast video.</sub>

</div>

Birdseye turns an ordinary badminton broadcast into a full 3D rally: every player's 24 body joints, each racket's head
and direction, the shuttle in every frame, and every hit, all in metres on the court. It needs only the 2D detections
and calibration of the single broadcast camera, and reconstructs a whole rally feed-forward with a 6.6M-parameter
network, without per-rally optimization.

## Why it is hard

One camera cannot see depth along its own rays. A player or a shuttle can line up perfectly with the broadcast picture
and still be metres away in 3D, and no public badminton dataset has metric 3D annotation to learn the right depth from.

## How it works

![Method overview: multi-view teacher and broadcast-only student](assets/method.png)

- **Multi-view teacher (offline, training only).** China's CCTV films many matches with four synchronised cameras: the
  broadcast view, a fixed side camera and two close-ups that follow the players. The teacher triangulates players and
  shuttle where two cameras see them, self-calibrates the close-ups from the players' keypoints, lifts VIMO 3D bodies,
  finds hits with an audio-visual hit detector, and fits physically consistent shuttle flights (gravity and drag,
  contact at the hitter's racket) and bodies (feet on the floor) to every camera at once. This turns 1,308 rallies into
  3D labels without any manual 3D annotation.
- **Broadcast-only student (what you run).** Each 2D detection becomes a ray from the calibrated broadcast camera. Nine
  tokens per frame (four players, one shuttle, four rackets) go through six transformer blocks that alternate attention
  over time and across tokens. Heads output bone directions and lengths (decoded to a skeleton with forward
  kinematics), racket direction, shuttle depth along its ray and hit probabilities. It trains on the teacher's labels,
  on its own detections in the broadcast and side views, and on physics terms that need no labels; randomly placed
  virtual cameras teach it viewpoints other than the broadcast one.

## Checked from a camera it never sees

Every method is scored in a second, synchronised camera withheld at inference: the fixed side camera on held-out CCTV
matches, and the top drone on DroneData (a different venue and viewpoint the model never trained on). In the input
view every method fits the picture; the held-out view shows where each one actually put the shuttle and the players.

![Shuttle and players drawn into the input and the held-out camera, for Birdseye and the baselines](assets/reprojection.png)

Held-out view, median of per-rally median point-to-ray errors (cm, ± half the 95% bootstrap interval):

| | CCTV player | CCTV shuttle | DroneData player | DroneData shuttle |
|---|---|---|---|---|
| MonoTrack | | 246.0 ± 13.2 | | 133 ± 8 |
| FreeTrack | | 231.6 ± 15.6 | | 159 ± 13 |
| TRAM | 64.1 ± 3.4 | | 33.8 ± 0.9 | |
| GVHMR | 157.0 ± 4.5 | | 32.8 ± 1.1 | |
| **Birdseye** (zero-shot on DroneData) | **8.1 ± 0.2** | 23.2 ± 1.2 | **22.0 ± 0.6** | 90.9 ± 5.3 |
| **Birdseye + DroneData** (label-free fine-tune) | **8.1 ± 0.2** | **22.8 ± 1.3** | 25.3 ± 0.8 | **36.4 ± 2.1** |

The reconstruction is also a useful input downstream. A small stroke classifier on Birdseye's 3D reaches 81.5% accuracy
on BFMD and 82.1% on FineBadminton-20K. Written out as text, the reconstruction helps vision-language models answer
questions about a rally (FBBench); see the paper.

## Layout

The code follows the method figure: detections -> teacher (all four CCTV cameras) -> student (broadcast view only).

```
src/
  ingest/                 getting the footage: CCTV download, rally cutting, audio, train/test split
                          (cctv_ingest.sh runs one whole session), DroneData download, FineBadminton-20K clips
  detection/              per-view 2D detections and cameras
    shuttle.py              TrackNetV3 + sub-pixel refinement       shuttle_closeup.py   blur streaks in the close-ups
    people.py               YOLOv8x-pose players                    rackets.py           YOLOv8x racket boxes
    court.py                court + camera model                    court_lines.py       line-based calibration
    calibrate.py            BirdsCourt (broadcast, DroneData), DroneData lines, fixed side camera
    camera_track.py         per-frame cameras for cuts/pans         closeup_cameras.py   pan-tilt-zoom close-ups
    broadcast.py            shuttle + pose on broadcast clip sets   multiview_people.py  players across all cameras
    dronedata.py            DroneData two-drone ground truth        dronedata_poses.py, tracks.py, dronedata.sh
  teacher/                the multi-camera teacher (training only)
    triangulation.py        broadcast + side: shuttle and players   vimo.py              VIMO/TRAM 3D bodies per camera
    closeup_selfcal.py      close-up cameras from the players       base_teacher.py      two-view physics teacher (seeds hits)
    hit_clips.py, hit_model.py, hit_audio.py, hit_labels.py, hit_decode.py     the hit detector and its labelling rounds
    physics.py              drag + gravity shuttle flights          shuttle.py           shot-by-shot shuttle fit
    bodies.py, wrists.py, rackets.py                                bodies / wrists / rackets fitted to every camera
    export.py               labels for the student                  teacher_rally.sh     one rally, end to end
  student/                RallyPhys, broadcast view only
    rays.py                 detections -> camera rays (the input)   rallyphys.py         the network (tokens, frame/track
    train.py                training + evaluation                                         attention, heads, decode to 3D)
    virtual_cameras.py      teacher rallies seen from new cameras   second_view.py       side / top-drone training targets
  experiments/
    other_view/           Table 1: evaluate.py (every method scored in a camera it never saw), shuttle_dronedata.py,
                          rackets.py, summarize.py; baselines monotrack.py, freetrack.py, gvhmr_run.py + gvhmr_extract.py
    stroke/               Table 2: classifier.py on export_*.py features; video_baseline.py, skeleton_baselines.py
    qa/                   Table 3: questions.py (+ questions_check.py), scene.py, frames.py, finetune.py, api_models.py
  visualization/          viewer.py (project-page 3D viewers), reprojection.py (reprojection figure)
scripts/                  00_setup.sh ... 06_qa.sh -- the whole pipeline in order, exact settings;
                          TrackNetV3.patch (Windows + 4K loading fix, applied by 00_setup.sh)
tests/                    golden.sh + compare.py: rerun a few rallies through every stage, compare with a saved copy
results/                  the paper's result files (per-rally errors, stroke scores)
  other_view/{students,baselines}   stroke/{bfmd,finebadminton}   qa/ (pending: rerun on the final student)
annotations/              the only hand-made inputs: train/test split, close-up court clicks, 147-rally hit answer key,
                          rally lists, stroke-test keep lists
```

Every script prints its usage when run without arguments. Modules import each other as packages
(`from detection.court import Camera`).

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

The scripts are the exact commands behind the paper. Caveats:
- `hit_decode.py label` rebuilds the paper's `hits_all.json` (same hit frames and hitters; the per-hit confidences vary
  slightly run to run because the audio models run on the GPU). The hit-picker evaluation (`hit_decode.py pick`) needs a
  candidates file (`gt_hits_mv.json`) that no longer exists.
- The base teacher (`base_teacher.py run`, outputs/cctv/teach_best) does not reproduce the saved files exactly with
  these settings; it only seeds the hit labels and the racket grip prior. The paper teacher's bodies, rackets and shot
  fits (teacher_rally.sh) do reproduce exactly.
- Steps marked `[cluster]` ran as Slurm arrays and steps marked `[UNCONFIRMED]` have no surviving log of the exact
  flags; the line given is our best reconstruction.

## Data

No videos or datasets are redistributed here. `src/ingest/` downloads or prepares each source from its own release:
CCTV multi-camera broadcasts, DroneData (two-drone badminton recordings), BFMD and FineBadminton-20K / FBBench.
Use them under their own licences and terms. `annotations/` holds only our split files, hand clicks and the hit
answer key.

## License

Code: MIT (see `LICENSE`). Third-party repositories fetched by `scripts/00_setup.sh` (TrackNetV3, TRAM/VIMO, GVHMR,
BirdsCourt, ...) keep their own licences.

## Citation

```bibtex
@article{zhang2026birdseye,
  title   = {Birdseye: Full 3D Rally Reconstruction from Monocular Badminton Video},
  author  = {Zhang, Ciro},
  journal = {arXiv preprint},
  year    = {2026}
}
```
