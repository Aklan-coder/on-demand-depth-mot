# On-Demand Depth Estimation for Efficient Multi-Object Tracking

## Project Title

**On-Demand Depth Estimation for Efficient Multi-Object Tracking**

📄 [Final report (PDF)](docs/CSCE585_Final_Report.pdf) · 🖥️ [Slides (PDF)](docs/CSCE585_Final_Presentation.pdf) · 🎥 [Video](https://drive.google.com/file/d/1H6ivd22TXiXystUIgB0dwPGyH5ICL6k0/view?usp=drive_link) · 📊 [Results and logs](data/results/)

![Pipeline overview](report/figs/overview.png)

## Group Info

* Abdulahi Taiwo
  * Email: [ataiwo@email.sc.edu](mailto:ataiwo@email.sc.edu)

## Project Summary/Abstract

Monocular depth can help a multi-object tracker separate people who overlap, but running a depth network on every frame is expensive. This project adds an ambiguity monitor to ByteTrack that reuses the tracker's own association similarities: Depth Anything V2 runs only on frames where a track or detection has two nearly equally good matches, and every other frame is tracked in 2D only. On held-out MOT17, MOT20 and DanceTrack data, on-demand depth ran on only 4.4–15.7% of frames and was 3.0–4.35× faster than always-on depth, while keeping HOTA within 0.03 of the no-depth tracker. No significant accuracy gain was established, because depth changes a matching decision in at most 1.3% of frames; the main contribution is efficiency.

## Problem Description

* **Problem description:** Given a video, a tracker must detect every person and keep the same identity on each one across frames. When people overlap or cross, 2D box overlap (IoU) cannot tell who is who, which causes identity switches. Monocular depth can resolve this, but computing it on every frame adds about 50 ms per frame. The question is: *when is monocular depth necessary, and can ambiguity-triggered depth keep accuracy while greatly reducing latency?*
* **Motivation**
  * Multi-object tracking is used in robotics, autonomous driving, surveillance and sports analytics, often on devices with limited compute.
  * Existing depth-aware trackers (DepthMOT, GRASPTrack, DepTR-MOT) compute depth on every frame, although most frames contain no ambiguity.
  * Deciding *when* to compute an expensive perception cue could remove most of its cost without losing accuracy.
* **Challenges**
  * Detecting ambiguity cheaply, without running the depth network first.
  * Monocular depth is relative and becomes unreliable exactly where boxes overlap.
  * Choosing the trigger threshold fairly (on tuning data only) and measuring cost and accuracy on identical inputs.

## Contribution

[`Extension of existing work`]

We build on ByteTrack [Zhang et al., 2022] for association and Depth Anything V2 [Yang et al., 2024] for monocular depth, and extend the tracker as follows:

* **Ambiguity-triggered depth:** an ambiguity score `A_t = max(second-best / best similarity)` computed from ByteTrack's gated similarity matrix decides, per frame, whether depth is computed. When it is, a depth-difference term (weight 0.5) with per-track depth memory re-ranks the 2D-valid matches.
* **Controlled evaluation:** on MOT17, MOT20 and DanceTrack, on-demand depth is compared with no depth, always-on, fixed-rate, random and pseudo-depth schedules, with the threshold chosen on tuning data, results reported on held-out data, paired bootstrap confidence intervals, and an analysis of when depth helps or hurts.

## Method

```
frame ─► YOLOv8s ─► Kalman predict ─► similarity matrix ─► ambiguity score A_t ─┬─ A_t < τ ──► associate in 2D (fast path)
                                                                                └─ A_t ≥ τ ──► Depth Anything V2
                                                                                               ─► associate with IoU + depth (depth path)
```

1. **Detection and 2D tracking.** YOLOv8s (COCO, conf 0.05, input 1088) detects people. A NumPy re-implementation of ByteTrack (verified against the official code) predicts each track with a Kalman filter and computes `s = IoU × confidence` for every track and every strong detection (confidence ≥ 0.5). Pairs below the gate (0.20; 0.30 on MOT20) are ignored.
2. **Ambiguity score.** For each track, the ratio of its second-best to its best valid similarity (0 if only one candidate passes the gate); the same is computed for each detection. The frame score `A_t` is the largest ratio. A value near 1 means two almost equally good matches, where an ID swap is likely.
3. **Depth only when needed.** If `A_t ≥ τ`, Depth Anything V2 Small runs. Each box gets a nearness value (median over the box centre), each track keeps a depth memory (moving average, forgotten after 30 frames), and the cost becomes `(1 − s) + 0.5 · |depth difference|`, only for pairs that already passed the 2D gate.
4. **Threshold selection.** τ is the only tuned value: swept from 0.30 to 0.95 on tuning data, keeping the highest tuning HOTA. Selected: **0.85 (MOT17), 0.80 (MOT20, DanceTrack)**.

Design rationale: [DESIGN.md](DESIGN.md).

### Datasets and protocol

| Benchmark | Scene type | Tuning split (choose τ) | Held-out split (report) |
|---|---|---|---|
| MOT17 | street scenes | first half of 7 train videos | second half of the same videos |
| MOT20 | very dense crowds | first half of 4 train videos | second half of the same videos |
| DanceTrack | dancers, similar clothing, fast motion | 10 train videos | all 25 validation videos |

* **Strategies compared:** no depth, always-on depth, fixed-rate (every N = 2–50 frames, all start frames), random (5–30% of frames, 5 seeds), pseudo-depth from box position, on-demand depth (ours).
* **Metrics:** HOTA (main), IDF1, AssA, ID switches (TrackEval); latency per frame, FPS, depth activation rate.
* **Fair comparison:** detections and depth maps are computed once and cached, so every strategy sees the same inputs and differs only in *when* depth is used. Latency = detector time + tracking time + depth time on frames that use depth.
* **Statistics:** 95% paired bootstrap confidence intervals (10,000 resamples).

## Results (held-out splits)

| Benchmark | Strategy | HOTA ↑ | IDF1 ↑ | IDSW ↓ | Depth used | ms/frame ↓ | FPS ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| MOT17 | No depth | 46.61 | 54.89 | 143 | 0% | 12.0 | 83.0 |
| MOT17 | Always-on depth | 46.43 | 54.76 | 136 | 100% | 62.4 | 16.0 |
| MOT17 | **On-demand (τ = 0.85)** | **46.64** | **54.91** | **142** | **4.4%** | **14.3** | **69.8** |
| MOT20 | No depth | 26.77 | 36.63 | 616 | 0% | 15.5 | 64.7 |
| MOT20 | Always-on depth | 26.70 | 36.62 | 623 | 100% | 74.9 | 13.4 |
| MOT20 | **On-demand (τ = 0.80)** | **26.74** | **36.66** | **622** | **7.0%** | **19.7** | **50.9** |
| DanceTrack | No depth | 36.57 | 39.62 | 1984 | 0% | 13.8 | 72.3 |
| DanceTrack | Always-on depth | 35.71 | 38.82 | 2027 | 100% | 66.5 | 15.0 |
| DanceTrack | **On-demand (τ = 0.80)** | **36.56** | **39.83** | **1985** | **15.7%** | **22.1** | **45.2** |

![Accuracy vs latency](data/figures/accuracy_vs_latency.png)

* **Depth is rarely needed:** on-demand depth ran on 4.4% / 7.0% / 15.7% of frames, avoiding 84–96% of depth calls.
* **Much faster than always-on depth:** 4.35× / 3.81× / 3.00× faster (latency down 77.0% / 73.7% / 66.7%), adding only 2.3–8.3 ms per frame over no depth.
* **Accuracy is kept:** HOTA within 0.03 of no depth; bootstrap differences vs no depth −0.04 [−0.21, +0.12], −0.02 [−0.07, +0.03], −0.15 [−0.69, +0.42]. Always-on depth significantly lowered HOTA on DanceTrack (−0.90 [−1.90, −0.01]).
* **Why accuracy did not improve:** depth changed a matching decision in only 0.27–1.27% of frames and then hurt about twice as often as it helped. The score finds the right frames (ROC-AUC 0.92–0.99), but overlapping boxes mix their depth values, and on MOT17/MOT20 most errors come from detection rather than association.

**Limitations:** no significant HOTA gain over no depth or over fixed-rate depth at the same budget; the ambiguity score says when matching is uncertain, not whether depth will be correct; thresholds differ by benchmark; the detector was not fine-tuned; latency was rebuilt from cached per-frame timings on a server GPU, not measured end-to-end on an edge device.

**Future work:** predict when depth will *help*; confirm the gentler depth weight (0.25, the only ablation with a significant gain, +0.38 HOTA on DanceTrack) on tuning data; segmentation masks for cleaner per-person depth; combine with appearance (ReID) features; end-to-end tests on an edge device (e.g. Jetson); extend the trigger to radar/mmWave sensing.

## References

All references are in [`references.bib`](references.bib). Main ones: SORT (Bewley et al., 2016), DeepSORT (Wojke et al., 2017), ByteTrack (Zhang et al., 2022), BoT-SORT (Aharon et al., 2022), SparseTrack (Liu et al., 2023), PD-SORT (2025), DepthMOT (Wu & Liu, 2024), GRASPTrack (2025), DepTR-MOT (2025), selective ReID extraction (2024), Depth Anything V2 (Yang et al., 2024), YOLOv8 (Jocher et al., 2023), MOT16/17 (Milan et al., 2016), MOT20 (Dendorfer et al., 2020), DanceTrack (Sun et al., 2022), HOTA (Luiten et al., 2021), TrackEval (Luiten & Hoffhues, 2020).

---

## Dependencies

* Python 3.11 (3.10–3.12 supported)
* Ubuntu 22.04 with an NVIDIA GPU + CUDA for the full experiments (we used a GPU node on Chameleon Cloud); Windows 10/11 CPU-only works for small runs, the tests and `result.py`
* [uv](https://docs.astral.sh/uv/) package manager (`pyproject.toml` and `uv.lock` are in the repo)
* Python packages (installed by `uv sync`): PyTorch, torchvision, NumPy, SciPy, pandas, Matplotlib, PyYAML, OpenCV, psutil, Ultralytics (YOLOv8), Hugging Face Transformers (Depth Anything V2), TrackEval
* Model weights are downloaded automatically on first use: `yolov8s.pt` (~22 MB) and `depth-anything/Depth-Anything-V2-Small-hf` (~100 MB)

## Directory Structure

```
|- data (mandatory)
|   |- results/              # experiment outputs: summaries, significance tests, thresholds, per-run metrics and timings
|   |   |- train_half/, val_half/           # MOT17 tuning / held-out
|   |   |- mot20/train_half/, mot20/val_half/
|   |   |- dancetrack/train/, dancetrack/val/
|   |- figures/              # plots and tables produced by result.py
|   |- MOT17/, MOT20/, DanceTrack/          # datasets go here (downloaded, not in the repo)
|- src (mandatory)
|   |- odmot/
|   |   |- ambiguity.py      # margin / crowd / hybrid ambiguity scores
|   |   |- tracker.py        # ByteTrack with the gated depth term
|   |   |- kalman.py         # ByteTrack's Kalman filter
|   |   |- policies.py       # no / pseudo / always / fixed / random / on-demand depth controllers
|   |   |- models.py         # YOLOv8 + Depth Anything V2 wrappers, box depth, pseudo-depth
|   |   |- cache.py          # run models once, cache outputs + measured timings (resumable)
|   |   |- runner.py         # replay a policy over a split with per-frame cost accounting
|   |   |- evaluate.py       # TrackEval wrapper (HOTA, IDF1, AssA, IDSW, MOTA)
|   |   |- report.py         # summary tables, bootstrap significance, threshold selection
|   |   |- analysis.py       # when does depth change / help / hurt a match?
|   |   |- data.py, plots.py, live.py, cli.py
|- configs/                  # default.yaml (MOT17), mot20.yaml, dancetrack.yaml, ablations.yaml
|- scripts/                  # chameleon_run.sh (full GPU pipeline), run_all.sh/.bat, ByteTrack cross-check
|- tests/                    # unit/integration tests + synthetic-data generator
|- docs/                     # final report PDF, slides PDF, demo GIFs
|- report/                   # LaTeX source and figures of the report
|- run.py (mandatory)        # runs the project
|- result.py (mandatory)     # plots the results into data/figures/
|- references.bib
|- pyproject.toml, uv.lock
|- DESIGN.md
```

## How to Run

**1. Install** (from the repository root):

```bash
pip install uv          # or see https://docs.astral.sh/uv/getting-started/installation/
uv sync                 # creates .venv and installs everything from uv.lock
uv run python tests/test_pipeline.py     # should end with "14 tests passed"
```

**2. Plot the results already in the repo** (no GPU or dataset needed):

```bash
uv run python result.py
```

This reads `data/results/` and writes `main_results.csv`, `savings.csv`, `accuracy_vs_latency.png`, `threshold_sweep.png`, `latency_bars.png` and `significance.png` to `data/figures/`.

**3. Reproduce all experiments** (GPU recommended). Download the datasets into `data/`:

* MOT17: <https://motchallenge.net/data/MOT17/> → `data/MOT17/train/MOT17-02-FRCNN/...`
  ```bash
  wget https://motchallenge.net/data/MOT17.zip && unzip MOT17.zip -d data
  ```
* MOT20: <https://motchallenge.net/data/MOT20/> → `data/MOT20/train/MOT20-01/...`
  ```bash
  wget https://motchallenge.net/data/MOT20.zip && unzip MOT20.zip -d data
  ```
* DanceTrack: <https://dancetrack.github.io> (Hugging Face: `noahcao/dancetrack`, train and val) → `data/DanceTrack/train/...`, `data/DanceTrack/val/...`

Then, for each benchmark (MOT17 shown; use `--config configs/mot20.yaml` or `--config configs/dancetrack.yaml` with splits `train`/`val` for DanceTrack):

```bash
uv run python run.py --gpu check                     # check dataset, write TrackEval ground truth
uv run python run.py --gpu cache-det                 # YOLOv8s on every frame once (cached, resumable)
uv run python run.py --gpu cache-depth               # Depth Anything V2 on every frame once (cached, resumable)
uv run python run.py --gpu sweep --split train_half  # all strategies + threshold sweep on tuning data
uv run python run.py --gpu sweep --split val_half    # same on held-out data
uv run python run.py --gpu select --tune train_half --report val_half   # choose τ on tuning data only
uv run python run.py --gpu analyze --split val_half  # when does depth change / help / hurt?
uv run python run.py --gpu sweep --split val_half --tag ablation --policies configs/ablations.yaml
uv run python result.py                              # plots and tables
```

On a fresh Ubuntu GPU node, `bash scripts/chameleon_run.sh` downloads all three datasets and runs every step above for all benchmarks (several hours). Remove `--gpu` to run on CPU (caching then takes hours per benchmark). `python run.py` with no arguments lists all commands.

**Main outputs** in `data/results/<split>/main/`: `summary_grouped.csv` (HOTA, DetA, AssA, IDF1, IDSW, MOTA, depth rate, latency, FPS for every strategy), `significance.csv` (bootstrap differences vs no depth and vs fixed-rate at the same depth rate), `selected_thresholds.csv`, `per_sequence.csv`, and per-run `metrics.json` / `cost.json`.

## Demo

* 🎥 **Video presentation:** <https://drive.google.com/file/d/1H6ivd22TXiXystUIgB0dwPGyH5ICL6k0/view?usp=drive_link>
* Tracker demos (banner at the top of each frame: frame number, **depth on/off**, ambiguity score `A_t`, time per frame; inset bottom right: Depth Anything V2 map; demo runs at τ = 0.70):

| MOT17-09: depth turns on only when people overlap (4 of 150 frames) | MOT20-05: dense crowd |
|---|---|
| ![MOT17 demo](docs/demo/demo_MOT17-09.gif) | ![MOT20-05 demo](docs/demo/demo_MOT20-05.gif) |
| **MOT20-03: dense crowd** | **DanceTrack: look-alike dancers** |
| ![MOT20-03 demo](docs/demo/demo_MOT20-03.gif) | ![DanceTrack demo](docs/demo/demo_DanceTrack.gif) |

To make your own demo video: `uv run python run.py --gpu demo --seq MOT17-09 --frames 150 --policy od_margin_thr0.85 --video data/results/demo_MOT17-09.mp4`
