#!/usr/bin/env bash
# GPU run on a Chameleon Cloud node (Ubuntu + CUDA image, user "cc").
#
# On the node, from the folder that contains ondemand-depth-mot.zip:
#   unzip -q ondemand-depth-mot.zip || python3 -m zipfile -e ondemand-depth-mot.zip .
#   bash ondemand-depth-mot/scripts/chameleon_run.sh               # MOT17 + MOT20 + DanceTrack
#   bash ondemand-depth-mot/scripts/chameleon_run.sh mot17         # one benchmark only
#   bash ondemand-depth-mot/scripts/chameleon_run.sh mot20 dancetrack
#
# Run it inside tmux so an SSH disconnect does not stop it:
#   tmux new -s mot      (detach: Ctrl+B then D;  re-attach: tmux attach -t mot)
#
# Every step is resumable: finished caches are skipped, so if it stops, run it again.
# Output: ~/results_gpu.zip (results + plots + configs; caches are left on the node).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
BENCHES=("$@")
[ ${#BENCHES[@]} -eq 0 ] && BENCHES=(mot17 mot20 dancetrack)
echo "== Project: $ROOT   benchmarks: ${BENCHES[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible"; exit 1; }

echo "== System packages"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip unzip zip wget tmux >/dev/null

echo "== Python environment"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
python -m pip install -q --upgrade pip
pip install -q torch torchvision            # Linux PyPI wheels include CUDA
pip install -q -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"
python tests/test_pipeline.py | tail -1
mkdir -p data/results

get_mot17() {
  [ -f data/MOT17/train/MOT17-02-FRCNN/seqinfo.ini ] && return
  wget -q --show-progress -O data/MOT17.zip https://motchallenge.net/data/MOT17.zip
  unzip -q data/MOT17.zip -d data && rm data/MOT17.zip
}
get_mot20() {
  [ -f data/MOT20/train/MOT20-01/seqinfo.ini ] && return
  wget -q --show-progress -O data/MOT20.zip https://motchallenge.net/data/MOT20.zip
  unzip -q data/MOT20.zip -d data && rm data/MOT20.zip
}
get_dancetrack() {
  # Official copy on Hugging Face: https://huggingface.co/datasets/noahcao/dancetrack
  # Needs train/ and val/ (test/ has no public ground truth).
  [ -d data/DanceTrack/val ] && [ -d data/DanceTrack/train ] && return
  pip install -q "huggingface_hub[cli]"
  mkdir -p data/DanceTrack/_zips
  huggingface-cli download noahcao/dancetrack --repo-type dataset \
      --include "train*" "val*" --local-dir data/DanceTrack/_zips
  for z in data/DanceTrack/_zips/*.zip; do unzip -q -o "$z" -d data/DanceTrack; done
  # some archives unpack as train1/ train2/ ... : merge them into train/
  for d in data/DanceTrack/train[0-9]*; do
    [ -d "$d" ] || continue
    mkdir -p data/DanceTrack/train && mv "$d"/* data/DanceTrack/train/ && rmdir "$d"
  done
  ls data/DanceTrack
  [ -d data/DanceTrack/val ] || { echo "DanceTrack layout unexpected - see configs/dancetrack.yaml"; exit 1; }
}

run_bench() {   # $1 = config, $2 = tune split, $3 = report split
  local CFG="--gpu --config $1"
  python run.py $CFG check
  python run.py $CFG estimate
  python run.py $CFG cache-det
  python run.py $CFG cache-depth
  python run.py $CFG sweep --split "$2"
  python run.py $CFG sweep --split "$3"
  python run.py $CFG select --tune "$2" --report "$3"
  python run.py $CFG analyze --split "$3"
  # Ablations use the threshold written in configs/ablations.yaml (0.7). After you have
  # looked at select's output, set it to the chosen value and re-run just this line.
  python run.py $CFG sweep --split "$3" --tag ablation --policies configs/ablations.yaml
}

for b in "${BENCHES[@]}"; do
  echo "================ $b"
  case "$b" in
    mot17)      get_mot17;      run_bench configs/default.yaml    train_half val_half ;;
    mot20)      get_mot20;      run_bench configs/mot20.yaml      train_half val_half ;;
    dancetrack) get_dancetrack; run_bench configs/dancetrack.yaml train      val ;;
    *) echo "unknown benchmark $b (mot17 | mot20 | dancetrack)"; exit 1 ;;
  esac
done

python run.py --gpu demo --seq MOT17-09 --frames 150 --policy od_margin_thr0.7 \
  --video data/results/demo_MOT17-09.mp4 || echo "(demo failed - not critical)"

echo "== Packaging"
nvidia-smi --query-gpu=name --format=csv,noheader > data/results/gpu_used.txt
cd "$ROOT" && zip -qr ~/results_gpu.zip data/results configs -x "data/results/*/_gt/*" "data/results/*/*/_gt/*"
ls -lh ~/results_gpu.zip
echo "DONE. Copy ~/results_gpu.zip to your laptop (scp), then delete the Chameleon lease."
