"""Main entry point of the project (run from the repository root).

    python run.py <command> [options]          # same commands as `python -m odmot`

Full pipeline for one benchmark (MOT17 by default; add --config configs/mot20.yaml or
configs/dancetrack.yaml for the other benchmarks):

    python run.py check                        # verify dataset, write TrackEval ground truth
    python run.py cache-det                    # YOLOv8s on every frame once (cached)
    python run.py cache-depth                  # Depth Anything V2 on every frame once (cached)
    python run.py sweep --split train_half     # all policies + threshold sweep on tuning data
    python run.py sweep --split val_half       # same on held-out data
    python run.py select --tune train_half --report val_half   # pick tau on tuning data
    python run.py analyze --split val_half     # when does depth change / help / hurt?
    python run.py demo --seq MOT17-09 --frames 150 --policy od_margin_thr0.85 \
                       --video data/results/demo_MOT17-09.mp4

Add --gpu to run both networks on a CUDA GPU. Results are written to data/results/.
Then plot everything with:  python result.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from odmot.cli import main  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(__doc__)
        sys.exit(0)
    sys.exit(main())
