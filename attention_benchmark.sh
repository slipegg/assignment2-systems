#!/bin/bash

# 参数组合
DMODELS=(16 32 64 128)
SEQ_LENS=(256 1024 4096 8192 16384)

# 公共配置
IMAGE="huahuadan/cs336-assignment2:v2"
DATA_DIR="/home/ljw/assignment1-basics/data"
VSCODE_DIR="/home/ljw/.vscode-server"

# 日志输出目录
LOG_DIR="./logs/attention_benchmark"
mkdir -p "$LOG_DIR"

# 遍历所有组合
for d_model in "${DMODELS[@]}"; do
  for seq_len in "${SEQ_LENS[@]}"; do
    echo ">>> Running benchmark: d_model=$d_model, seq_len=$seq_len"

    docker run -it \
      --env WANDB_API_KEY=$WANDB_API_KEY \
      --cpus="8" \
      --memory="32g" \
      --gpus '"device=1"' \
      --network host \
      --mount type=bind,source="$(pwd)",target=/app \
      --mount type=bind,source="$DATA_DIR",target=/app/data \
      --mount type=bind,source="$VSCODE_DIR",target=/root/.vscode-server \
      $IMAGE \
      uv run python scripts/attention_benchmark.py \
        --d_model $d_model \
        --max_seq_len $seq_len \
        --num_warmups 10 \
        --num_trials 100 \
        2>&1 | tee "$LOG_DIR/bench_d${d_model}_s${seq_len}.log"

    echo ">>> Finished: d_model=$d_model, seq_len=$seq_len"
    echo "----------------------------------------"
  done
done
