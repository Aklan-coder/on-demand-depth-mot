# On-Demand Depth Estimation for Efficient Multi-Object Tracking

**Abdulahi Taiwo** · Department of Computer Science and Engineering, University of South Carolina
CSCE 585: Machine Learning Systems, Final Project (Fall 2026)

📄 [Final report (PDF)](docs/CSCE585_Final_Report.pdf) · 🖥️ [Slides (PDF)](docs/CSCE585_Final_Presentation.pdf) · 🎥 [Video presentation](https://drive.google.com/file/d/1H6ivd22TXiXystUIgB0dwPGyH5ICL6k0/view?usp=drive_link) · 📊 [Results and logs](results/)

![Pipeline overview](report/figs/overview.png)

## Overview

Multi-object tracking (MOT) detects every person in a video and keeps the same ID on each one across frames. Trackers make mistakes (identity switches) when people overlap or cross. Monocular depth can help, because it tells the tracker who is in front, but running a depth network on every frame is expensive: in our setup Depth Anything V2 adds about 50 ms to a frame that otherwise takes 12–16 ms.

Most frames are easy, so depth is not needed on them. This project adds an **ambiguity monitor** to ByteTrack: depth is computed **only on frames where 2D matching is ambiguous**, and every other frame is tracked in 2D only.

**Research question:** When is monocular depth estimation necessary in multi-object tracking, and can ambiguity-triggered depth estimation maintain tracking accuracy while significantly reducing inference latency?

## How it works

```
frame ─► YOLOv8s ─► Kalman predict ─► similarity matrix ─► ambiguity score A_t ─┬─ A_t < τ ──► associate in 2D (fast path)
                                                                                └─ A_t ≥ τ ──► Depth Anything V2
                                                                                               ─► associate with IoU + depth (depth path)
```

1. **Detection and 2D tracking.** YOLOv8s (COCO, conf 0.05, input 1088) detects people. A NumPy re-implementation of ByteTrack predicts each track with a Kalman filter and computes the similarity `s = IoU × confidence` between every track and every strong detection (confidence ≥ 0.5). Pairs below the gate (0.20; 0.30 on MOT20) are ignored.
2. **Ambiguity score.** For each track, the ratio of its second-best to its best similarity (0 if only one candidate passes the gate); the same is computed for each detection. The frame score is the largest ratio: `A_t = max(second best / best)`. A value near 1 means two almost equally good matches, where an ID swap is likely. The score reuses numbers the tracker already computes, so it costs almost nothing.
3. **Depth only when needed.** If `A_t ≥ τ`, Depth Anything V2 Small runs. Each box gets a nearness value (median over the box centre), each track keeps a depth memory (moving average, forgotten after 30 frames), and the cost becomes `(1 − s) + 0.5 · |depth difference|`, applied only to pairs that already passed the 2D gate. Otherwise, the frame is matched in 2D only.
4. **Threshold selection.** τ is the only tuned value. It is swept from 0.30 to 0.95 on tuning data and the value with the highest tuning HOTA is kept: **0.85 for MOT17, 0.80 for MOT20 and DanceTrack**.

The design choices are explained in [DESIGN.md](DESIGN.md).

## Datasets and evaluation protocol

| Benchmark | Scene type | Tuning split (choose τ) | Held-out split (report) |
|---|---|---|---|
| MOT17 | street scenes | first half of 7 train videos | second half of the same videos |
| MOT20 | very dense crowds | first half of 4 train videos | second half of the same videos |
| DanceTrack | dancers, similar clothing, fast motion | 10 train videos | all 25 validation videos |

- **Compared strategies:** no depth (plain ByteTrack), always-on depth, fixed-rate depth every N frames (N = 2–50, all start frames), random depth (5–30% of frames), pseudo-depth from box position (no network), and on-demand depth (ours).
- **Metrics:** HOTA (main), IDF1, AssA, ID switches (TrackEval); latency per frame, FPS and depth activation rate.
- **Fair comparison:** detections and depth maps are computed once and cached, so all strategies see the same inputs and differ only in *when* depth is used. Latency = detector time + tracking time + depth time on frames that use depth.
- **Statistics:** 95% paired bootstrap confidence intervals (10,000 resamples).
- **Hardware:** NVIDIA GPU on Chameleon Cloud.

![Qualitative results](report/figs/qualitative.png)
*Top: MOT17-09, depth off when people are apart (A = 0.00, 14 ms) and on when two people overlap (A = 0.97, 87 ms). Bottom: MOT20-05 dense crowd and DanceTrack, depth on. Demo runs at τ = 0.70, qualitative only.*

## Final results (held-out splits)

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

![Accuracy vs cost](report/figs/acc_vs_cost.png)

### Key findings

- **Depth is rarely needed.** On-demand depth ran on only **4.4% (MOT17), 7.0% (MOT20) and 15.7% (DanceTrack)** of frames, avoiding 84–96% of depth calls.
- **Much faster than always-on depth:** **4.35×, 3.81× and 3.00×** faster (latency down 77.0%, 73.7% and 66.7%). It adds only 2.3–8.3 ms per frame over no depth.
- **Accuracy is kept.** HOTA stays within 0.03 of no depth on all three benchmarks. Bootstrap differences vs no depth: −0.04 [−0.21, +0.12], −0.02 [−0.07, +0.03], −0.15 [−0.69, +0.42].
- **Always-on depth can hurt.** On DanceTrack it significantly lowered HOTA (−0.90 [−1.90, −0.01]); on-demand depth did not.
- **The tuned threshold beats the hand-picked one.** Compared with the original τ = 0.70, the selected thresholds give the same held-out HOTA (within 0.05) with much less depth (11.0% → 4.4% on MOT17, 13.4% → 7.0% on MOT20, 24.6% → 15.7% on DanceTrack).

### Why accuracy did not improve

Depth changed a matching decision in only 0.27–1.27% of frames, and when it did, it hurt about twice as often as it helped. The ambiguity score finds the right frames (ROC-AUC 0.92–0.99), but when two people overlap their boxes share pixels and their depth values mix. On MOT17 and MOT20 most errors come from detection rather than association (DetA 39.1 / 21.2 vs AssA 56.2 / 33.9), which depth cannot fix. In the DanceTrack ablation, a gentler depth weight (0.25) was the only setting with a significant gain over no depth (+0.38 HOTA), a promising direction for future work.

## Limitations

- No statistically significant HOTA gain over no depth, or over fixed-rate depth at the same budget, was established.
- The ambiguity score says when matching is uncertain, not whether depth will be correct.
- Monocular depth is relative and mixes values when boxes overlap.
- Thresholds differ by benchmark (0.80–0.85) and may need retuning for new scenes.
- The detector was not fine-tuned and no appearance features were used; each setting was run once.
- Latency was rebuilt from cached per-frame timings on a server GPU, not measured end-to-end on an edge device.

## Future work

- Predict when depth will *help*, not only when matching is ambiguous.
- Confirm the gentler depth weight on tuning data and measure per-person depth with segmentation masks.
- Combine the trigger with appearance (ReID) features.
- Measure end-to-end latency and energy on an edge device such as a Jetson.
- Extend the trigger to other costly sensors such as radar or mmWave.

## Project materials

| Item | Link |
|---|---|
| Final report (PDF) | [docs/CSCE585_Final_Report.pdf](docs/CSCE585_Final_Report.pdf) (LaTeX source and figure script in [report/](report/)) |
| Presentation slides (PDF) | [docs/CSCE585_Final_Presentation.pdf](docs/CSCE585_Final_Presentation.pdf) |
| Video presentation | https://drive.google.com/file/d/1H6ivd22TXiXystUIgB0dwPGyH5ICL6k0/view?usp=drive_link |
| Experimental data and logs | [results/](results/) (also as [results_small_v3.zip](results_small_v3.zip)): per-run metrics (`*.json`), timings, `summary_grouped.csv`, `significance.csv`, `selected_thresholds.csv` for every benchmark and split |
| Datasets (public) | MOT17 / MOT20: https://motchallenge.net · DanceTrack: https://dancetrack.github.io (downloaded by `scripts/chameleon_run.sh`) |
| Models (downloaded automatically) | `yolov8s.pt` (Ultralytics), `depth-anything/Depth-Anything-V2-Small-hf` (Hugging Face) |

To rebuild the report tables and figures from `results/`: `python report/make_report_figures.py`. The sections below explain how to set up the code and reproduce every experiment.

---

## 0. Final-phase experiments: benchmarks, threshold, ablations

| Benchmark | Why | Config | Tune on | Report on |
|---|---|---|---|---|
| MOT17 | ordinary street scenes; 2D matching mostly works | `configs/default.yaml` | `train_half` | `val_half` |
| MOT20 | very crowded scenes; many more ambiguous frames | `configs/mot20.yaml` | `train_half` | `val_half` |
| DanceTrack | look-alike dancers, heavy overlap, non-linear motion; hardest case for IoU + Kalman | `configs/dancetrack.yaml` | `train` (10 videos) | `val` (all 25) |

On a GPU node, `bash scripts/chameleon_run.sh` runs all three (or e.g. `... mot20`).
Per benchmark it does:

```bash
C="--gpu --config configs/mot20.yaml"
python -m odmot $C check && python -m odmot $C cache-det && python -m odmot $C cache-depth
python -m odmot $C sweep --split train_half            # tuning split
python -m odmot $C sweep --split val_half              # report split
python -m odmot $C select --tune train_half --report val_half   # threshold, chosen on tune only
python -m odmot $C analyze --split val_half            # does the score find the right frames?
python -m odmot $C sweep --split val_half --tag ablation --policies configs/ablations.yaml
```

**Threshold (was a single 0.7).** The main sweep runs the margin score from 0.30 to 0.95
in steps of 0.05, plus the crowd and hybrid scores. `select` picks each design's threshold
on the tuning split, reports that same setting on the report split, and draws
`threshold_sensitivity.png` (HOTA, HOTA minus fixed-rate at the same budget, depth rate
and ID switches vs. threshold, both splits, chosen value marked).

**Ablations** (`configs/ablations.yaml`, one component changed at a time). Set its
threshold to the one `select` chose for that benchmark before the final run.

| Ablation | Question |
|---|---|
| oracle trigger | How much is perfect *timing* worth with this depth and matching rule? (optimistic upper bound) |
| depth weight 0 … 4 (also for always-depth) | Is the weight tuned? (w = 0 must equal no depth: sanity check) |
| depth memory: staleness 1 … 60, momentum 0 / 0.5 / 0.8 | Does the track's stored depth matter? |
| hold 0 … 10 frames after a trigger | Does getting depth *before* a crossing help? |
| depth in second association on / off | Where should depth enter matching? |
| per-box depth vs. depth *rank* in the frame | Is Depth Anything's frame-to-frame scale drift the problem? |
| pseudo-depth on frames without real depth | Can a free cue fill the gaps? |
| crowd / hybrid score at a similar budget | Is the margin score what matters? |
| Depth Anything V2 Base / smaller input (`configs/ablation_depth_model.yaml`) | Depth quality vs. cost |

**Statistics.** Every table carries uncertainty:
* fixed-rate is run from every start frame and random from 5 seeds; `summary_grouped.csv`
  averages them and keeps the min-max ("schedule noise");
* `significance.csv`: for every design, the paired difference to **no depth** and to the
  **fixed-rate curve at the same depth rate**, per evaluation unit, with a 95% bootstrap
  interval and the number of units won. Units are videos (DanceTrack, 25) or, for the
  small benchmarks, each video cut into pieces (`evaluation.ci_unit: chunk`);
* `per_sequence.csv`: every policy on every video;
* `analyze` reports average precision (PR-AUC) next to ROC-AUC, because the frames where
  depth changes a match are rare (~1% on MOT17) and ROC-AUC flatters a score then.

---

## 1. Setup (Windows laptop, CPU only)

Use Python 3.10, 3.11 or 3.12 (3.11 recommended). In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python tests\test_pipeline.py        # should end with "14 tests passed"
```

The YOLOv8 weights (~22 MB) and the Depth Anything V2 Small weights (~100 MB) download
automatically on first use.

## 2. Get the data (MOT17; MOT20 and DanceTrack: see section 0 and their configs)

1. Download **MOT17.zip** (about 5.5 GB) from <https://motchallenge.net/data/MOT17/>.
2. Unzip it so that this file exists: `data\MOT17\train\MOT17-02-FRCNN\seqinfo.ini`.
3. Optional, to save disk space: only the `-FRCNN` folders are used, so you can delete the
   `-DPM` and `-SDP` folders and the `test` folder.

```powershell
python -m odmot check
```

`check` lists the 7 training sequences (5,316 frames) and writes TrackEval ground truth for
each split.

## 3. Run the experiment

All commands are run from the repo root. `scripts\run_all.bat` runs the whole sequence.

| Step | Command | Time on a CPU laptop |
|---|---|---|
| Measure your speed | `python -m odmot estimate` | 2 min |
| Detect every frame once | `python -m odmot cache-det` | about 0.5 to 1 h |
| Depth on every frame once | `python -m odmot cache-depth` | about 2 to 4 h (run overnight) |
| Tune on the first half of each sequence | `python -m odmot sweep --split train_half` | about 5 to 15 min |
| Report on the second half | `python -m odmot sweep --split val_half` | about 5 to 15 min |
| Does the score find the right frames? | `python -m odmot analyze --split val_half` | about 2 min |
| Demo video | `python -m odmot demo --seq MOT17-09 --frames 150 --policy od_margin_thr0.7 --video results\demo.mp4` | about 5 min |

The times are rough guesses for an Intel i5 with no GPU. `estimate` prints the real
projection for your machine.

**Caching is resumable.** Each finished sequence is skipped on the next run, so if the
laptop sleeps or you press Ctrl+C, run the same command again. While caching, keep the
laptop plugged in and set Windows sleep to "Never". With 8 GB of RAM, close the browser:
each model needs about 1 to 1.5 GB.

**If depth caching is too slow**, set `depth.input_size: 392` in `configs/default.yaml`
(about 1.8 times faster). Likewise `detector.imgsz: 640` speeds up detection but misses
small, distant people. Changing either value creates a new cache folder, so old results
stay valid.

### Why it's organised this way

The neural networks run once per frame and their outputs and **measured times** are
cached. Every policy then replays the same frames. When a policy asks for depth on frame
*t*, it gets frame *t*'s cached depth and is charged frame *t*'s measured depth time. The
accuracy is exactly what the live system would get, and the cost is real measured cost.
This turns months of CPU time into minutes. `demo` runs the models live to confirm that
the simulated latency matches reality.

## 4. What you get

`results/<split>/main/`:

* **`summary.csv`**: one row per policy, with `depth_rate`, `HOTA`, `DetA`, `AssA`, `IDF1`,
  `IDSW`, `MOTA`, `latency_mean_ms`, `latency_p95_ms`, `fps`, `depth_compute_s`,
  `model_memory_mb`, and the **budget-matched comparison** `dHOTA_vs_fixed` /
  `dIDF1_vs_fixed`. These measure how far a policy sits above (+) or below (−) the
  fixed-rate curve at the same depth rate. This column answers the research question.
* **`tradeoff_depth_rate.png`**: HOTA, IDF1 and ID switches against the % of frames with
  depth. The gray dashed line is fixed-rate; colored lines are on-demand.
* **`tradeoff_latency.png`**: the same plots against measured mean latency.
* `<policy>/data/*.txt` (MOT-format tracks), `<policy>/cost.json`, and `metrics.json` (per-sequence).

`results/val_half/analysis/`:

* **`score_analysis.json`** and **`score_recall_at_budget.png`**: on every frame the
  tracker solves association with and without depth on the same state, and checks both
  against the ground-truth identities. This shows how often depth changes, helps, or
  hurts a decision. It also shows how well each score ranks those frames (ROC-AUC), and
  what share of the "depth helped" frames a given depth budget catches.

### Protocol (keep it honest)

1. Choose the on-demand threshold, score type and `depth_weight` on **`train_half`**.
2. Report that **same** configuration on **`val_half`**. It's fine to show the full curves
   for `val_half`, but don't pick the best `val_half` point and present it as the result.
3. Report `latency_p95_ms` next to mean FPS. On-demand makes the average faster, but the
   slowest frames are still the ones that compute depth.

## 5. Policies (in `configs/default.yaml`)

| Name | Depth usage |
|---|---|
| `no_depth` | never (plain ByteTrack) |
| `pseudo_depth` | PD-SORT-style pseudo-depth from box bottoms, every frame (free) |
| `always_depth` | Depth Anything on every frame |
| `fixed_N<k>_off<o>` | Depth Anything every k frames, starting at frame o (all offsets are run and averaged) |
| `random_r<p>_s<seed>` | Depth Anything on each frame with probability p (budget-matched control) |
| `oracle` | depth in matching only where it fixes a match vs. ground truth (optimistic upper bound; tracks observe depth every frame) |
| `od_margin_thr<t>` | **ours**: when the margin ambiguity score ≥ t |
| `od_crowd_thr<t>`, `od_hybrid_thr<t>` | alternative ambiguity scores |
| `od_margin_hold_…` | keep depth on for a few frames after a trigger |
| `od_margin_pd_…` | on-demand depth, with pseudo-depth on all other frames |

A list value in the config (for example `threshold: [0.5, 0.7]`, or
`tracker: {depth_weight: [0, 2]}` for a per-policy ablation) expands into a sweep;
`offset: all` runs every start frame of a fixed schedule. Use `--only "no_depth,od_margin*"`
to run a subset, and `--policies file.yaml` to run another policy list (e.g. the ablations).

## 6. Tests and verification

* `python tests/test_pipeline.py` runs unit and integration tests. They don't need PyTorch
  or the dataset.
* `python tests/make_synthetic.py --out synth` builds a small synthetic dataset in MOT17
  layout with ready-made caches. Run it with
  `python -m odmot --config synth/synthetic.yaml sweep`. It exercises the whole pipeline,
  including TrackEval, in about 2 minutes. **The numbers it produces are not results**;
  it is a plumbing test.
* `scripts/compare_bytetrack.py` checks the tracker against the official ByteTrack code.
  The outputs were identical on 100% of frames (instructions are in the file).

## 7. Repository layout

```
odmot/
  data.py        MOT17 reading, half splits, TrackEval GT preparation
  models.py      YOLOv8 + Depth Anything V2 wrappers, depth-to-box helpers, pseudo-depth
  cache.py       run models once, cache outputs + measured timings (resumable)
  kalman.py      ByteTrack's Kalman filter
  tracker.py     ByteTrack with the gated depth term (verified against official code)
  ambiguity.py   margin / crowd / hybrid ambiguity scores
  policies.py    never / pseudo / always / fixed / on-demand controllers
  runner.py      replay a policy over a split, per-frame cost accounting
  evaluate.py    TrackEval wrapper (HOTA, IDF1, AssA, IDSW, MOTA)
  report.py      summary table, Pareto front, budget-matched deltas
  analysis.py    does the score predict the frames where depth helps?
  plots.py       presentation plots
  live.py        live run with real models + annotated demo video
  cli.py         python -m odmot <command>
configs/default.yaml
tests/           tests + synthetic-data generator
scripts/         run_all.bat / run_all.sh, ByteTrack cross-check
```
