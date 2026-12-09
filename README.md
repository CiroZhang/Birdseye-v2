# Birdseye

A whole badminton rally in 3D from one broadcast camera: every player's 24 joints, their rackets, the shuttle and
every hit, in metres on the court.

**[Project page and live 3D demo](https://cirozhang.github.io/Birdseye-v2/)** (served from the `gh-pages` branch).

- **Teacher (offline, training only).** CCTV films each match with four synchronised cameras (broadcast, a fixed side
  camera, two close-ups). A physics fit over all four turns every training rally into 3D labels. No manual 3D annotation.
- **Student (what you run).** RallyPhys, a 6.6M-parameter transformer, sees only the broadcast view's 2D detections
  (court, shuttle, keypoints, racket boxes) and outputs the whole rally in 3D in one forward pass.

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

## Results (from `results/`)

Held-out view, median of per-rally median errors (cm, ± 95% bootstrap half-width):

| | CCTV player | CCTV shuttle | DroneData player | DroneData shuttle |
|---|---|---|---|---|
| MonoTrack | | 246.0 ± 13.2 | | 133 ± 8 |
| FreeTrack | | 231.6 ± 15.6 | | 159 ± 13 |
| TRAM | 64.1 ± 3.4 | | 33.8 ± 0.9 | |
| GVHMR | 157.0 ± 4.5 | | 32.8 ± 1.1 | |
| Birdseye (zero-shot, sd0) | 8.1 ± 0.2 | 23.2 ± 1.2 | 22.0 ± 0.6 | 90.9 ± 5.3 |
| Birdseye + DroneData (lf1) | 8.1 ± 0.2 | 22.8 ± 1.3 | 25.3 ± 0.8 | 36.4 ± 2.1 |

Stroke recognition (accuracy / macro-F1, 3 seeds): Birdseye 3D — BFMD 81.5 / 74.8, FineBadminton-20K 82.1 / 80.0.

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
