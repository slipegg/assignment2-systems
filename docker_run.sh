#!/usr/bin/env bash

docker run -it \
  --env WANDB_API_KEY=$WANDB_API_KEY \
  --cpus="8" \
  --memory="32g" \
  --gpus '"device=1"' \
  --network host \
  --mount type=bind,source="$(pwd)",target=/app \
  --mount type=bind,source=/home/ljw/assignment1-basics/data,target=/app/data \
  --mount type=bind,source=/home/ljw/.vscode-server,target=/root/.vscode-server \
  huahuadan/cs336-assignment2:v1 \
  uv run nsys profile --pytorch nvtx \
  -o result \
  --python-backtrace=cuda \
  --force-overwrite=true \
  python scripts/benchmark.py --model_size medium --measure_backward --num_warmups=3

