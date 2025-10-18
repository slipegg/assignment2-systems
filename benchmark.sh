#!/usr/bin/env bash
set -euo pipefail

# 确保日志目录存在
mkdir -p logs

# 要测试的模型大小
model_sizes=("small" "medium" "large" "xl" "2.7B")

# 是否开启 backward 测量
measure_opts=("" "--measure_backward")

# context_length
context_lengths=(128 256 512 1024)

# Docker 镜像与公共参数
IMAGE="huahuadan/cs336-assignment2:v2"
COMMON_ARGS=(
  --env WANDB_API_KEY="$WANDB_API_KEY"
  --cpus="8"
  --memory="32g"
  --gpus '"device=0"'
  --network host
  --mount type=bind,source="$(pwd)",target=/app
  --mount type=bind,source=/home/ljw/assignment1-basics/data,target=/app/data
  --mount type=bind,source=/home/ljw/.vscode-server,target=/root/.vscode-server
)

# 循环执行所有组合
for size in "${model_sizes[@]}"; do
  for measure in "${measure_opts[@]}"; do
    for context_length in "${context_lengths[@]}"; do
        # 生成唯一的日志文件名
        measure_name="no_backward"
        if [[ -n "$measure" ]]; then
        measure_name="with_backward"
        fi
        log_file="logs/${size}_${measure_name}_${context_length}"

        echo "===== Running: model_size=${size}, ${measure_name}, context_length=${context_length} ====="
        echo "日志输出到: $log_file.log"
 
        # 执行 docker 命令并捕获退出状态
        set +e
        docker run -it "${COMMON_ARGS[@]}" "$IMAGE" \
        uv run nsys profile --pytorch autograd-nvtx   -o "$log_file"   --python-backtrace=cuda   --force-overwrite=true   python scripts/benchmark.py \
        --model_size "$size" --context_length "$context_length" $measure | tee "$log_file.log"
        status=$?
        set -e

        if [[ $status -ne 0 ]]; then
        echo "⚠️  运行失败 (exit code=$status)，跳过该实验。"
        echo "⚠️  日志保存在 $log_file"
        else
        echo "✅  运行成功，日志保存在 $log_file"
        fi

        echo "----------------------------------------"
    done
  done
done

echo "🎯 所有实验执行完成！日志目录: logs/"
