import timeit
import torch
import argparse
from datetime import datetime
import torch.cuda.nvtx as nvtx
from statistics import mean
from typing import Callable
from tqdm import tqdm
from contextlib import nullcontext

import cs336_basics
from cs336_basics.models.model import TransformerLM
from cs336_basics.config.training_config import TrainingConfig
from cs336_basics.training.optimizer import cross_entropy, learning_rate_schedule, gradient_clipping, AdamW
from cs336_basics.training.trainer import training

def init_model(config: TrainingConfig)-> torch.nn.Module:
    model = TransformerLM(
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        num_layers=config.num_layers,
        d_model=config.d_model,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        rope_theta=config.rope_theta,
        device=config.device,
        dtype=config.dtype
    )

    # model搬运到指定设备
    if config.device == 'cuda':
        model = model.cuda()
    elif config.device == 'cpu':
        model = model.cpu()

    if config.is_compile:
        model = torch.compile(model, backend="eager")
        print("Model compiled with torch.compile")
    return model

def random_data(batch_num:int, batch_size: int, context_length: int, vocab_size: int, device: str):
    if device == 'cuda':
        return torch.randint(0, vocab_size, (batch_num, batch_size, context_length), device='cuda')
    else:
        return torch.randint(0, vocab_size, (batch_num, batch_size, context_length), device='cpu')

def trace_handler(prof: torch.profiler.profile):
   # 获取时间用于文件命名
   timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
   file_name = f"visual_mem_{timestamp}"

   # 导出tracing格式的profiling
   prof.export_chrome_trace(f"{file_name}.json")

   # 导出mem消耗可视化数据
   prof.export_memory_timeline(f"{file_name}.html", device="cuda:0")

def one_step_with_backward(model: torch.nn.Module, optimizer: torch.optim.Optimizer, input: torch.Tensor, training_config: TrainingConfig):
    mixed_context = torch.autocast(device_type=training_config.device.type, dtype=training_config.mixed_precision_dtype) if training_config.is_use_mixed_precision else nullcontext()

    with mixed_context:
        model.train()
        with nvtx.range("forward pass"):
            output = model(input)
        with nvtx.range("loss computation"):
            loss = output.sum()
        with nvtx.range("backward pass"):
            loss.backward()
        with nvtx.range("optimizer step"):
            optimizer.step()
        with nvtx.range("zero grad"):
            model.zero_grad()

def one_step_without_backward(model: torch.nn.Module, input: torch.Tensor, training_config: TrainingConfig):
    mixed_context = torch.autocast(device_type=training_config.device.type, dtype=training_config.mixed_precision_dtype) if training_config.is_use_mixed_precision else nullcontext()
    with mixed_context:
        model.eval()
        with torch.no_grad():
            model(input)


# 两种模式，一种只测试forward，一种测试forward+backward
def benchmark_model(training_config: TrainingConfig, prof: torch.profiler.profile, measure_backward: bool = False, num_warmups: int = 2, num_trials: int = 5, profile_memory: bool = False, profile_memory_output: str = "memory_snapshot.pickle") -> tuple[float, float]:
    cs336_basics.models.model.scaled_dot_product_attention = cs336_basics.models.model.annotated_scaled_dot_product_attention
    model = init_model(training_config)
    # optimizer = torch.optim.AdamW(model.parameters(), lr=training_config.learning_rate)
    optimizer = AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        betas = training_config.betas,
        eps = training_config.eps,
        weight_decay = training_config.weight_decay
    )
    print("Model and optimizer initialized for benchmarking.")
    
    input = random_data(num_warmups + num_trials, training_config.batch_size, training_config.context_length, training_config.vocab_size, training_config.device)
    print("Random input data generated.")

    with nvtx.range("Warmup Steps"):
        for i in tqdm(range(num_warmups), desc="Warming up"):
            prof.step()
            with nvtx.range(f"{i}th warmup step"):
                if measure_backward:
                    one_step_with_backward(model, optimizer, input[i], training_config)
                else:
                    one_step_without_backward(model, input[i], training_config)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
    
    times = []
    if profile_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    with nvtx.range("Benchmark Steps"):
        for i in tqdm(range(num_warmups, num_warmups + num_trials), desc="Benchmarking"):
            prof.step()
            with nvtx.range(f"{i - num_warmups}th step"):
                start_time = timeit.default_timer()
                
                if measure_backward:
                    one_step_with_backward(model, optimizer, input[i], training_config)
                else:
                    one_step_without_backward(model, input[i], training_config)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                end_time = timeit.default_timer()
                times.append((end_time - start_time) * 1000)
    if profile_memory:
        torch.cuda.memory._dump_snapshot(profile_memory_output)
        torch.cuda.memory._record_memory_history(enabled=None)
    print(times)
    mean_time = mean(times)
    std_time = torch.std(torch.tensor(times)).item()
    return mean_time, std_time

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark runner with model params")
    parser.add_argument("--model_size", type=str, default="", help="模型类型")
    parser.add_argument("--d_model", type=int, default=512, help="模型维度 d_model")
    parser.add_argument("--d_ff", type=int, default=1344, help="前馈维度 d_ff")
    parser.add_argument("--num_layers", type=int, default=4, help="Transformer 层数")
    parser.add_argument("--num_heads", type=int, default=16, help="注意力头数")
    parser.add_argument("--context_length", type=int, default=256, help="上下文长度")
    parser.add_argument("--measure_backward", action='store_true', help="是否测量 backward")
    parser.add_argument("--num_warmups", type=int, default=5, help="warmup 次数")
    parser.add_argument("--num_trials", type=int, default=10, help="benchmark 试次数")
    parser.add_argument("--use_mixed_precision", action='store_true', help="是否使用混合精度")
    parser.add_argument("--mixed_precision_dtype", type=str, default="bfloat16", help="混合精度数据类型，float16 或 bfloat16")
    parser.add_argument("--profile_memory", action='store_true', help="是否使用内存分析")
    parser.add_argument("--profile_memory_output", type=str, default="memory_snapshot.pickle", help="内存分析输出文件名")
    parser.add_argument("--enable_profiler", action='store_true', help="启用 torch.profiler（默认关闭）")
    args = parser.parse_args()
    # Size d_model d_ff num_layers num_heads small 768 3072 12 12 medium 1024 4096 24 16 large 1280 5120 36 20 xl 1600 6400 48 25 2.7B 2560 10240 32 32
    if args.model_size == "small":
        args.d_model = 768
        args.d_ff = 3072
        args.num_layers = 12
        args.num_heads = 12
    elif args.model_size == "medium":
        args.d_model = 1024
        args.d_ff = 4096
        args.num_layers = 24
        args.num_heads = 16
    elif args.model_size == "large":
        args.d_model = 1280
        args.d_ff = 5120
        args.num_layers = 36
        args.num_heads = 20
    elif args.model_size == "xl":
        args.d_model = 1600
        args.d_ff = 6400
        args.num_layers = 48
        args.num_heads = 25
    elif args.model_size == "2.7B":
        args.d_model = 2560
        args.d_ff = 10240
        args.num_layers = 32
        args.num_heads = 32
    
    training_config = TrainingConfig(
        d_model=args.d_model,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        batch_size=4,
        context_length=args.context_length,
        is_use_mixed_precision=args.use_mixed_precision,
        mixed_precision_dtype=torch.float16 if args.mixed_precision_dtype == "float16" else torch.bfloat16,
        is_compile=False,
    )

    print("Benchmarking with config:", training_config, "measure_backward:", args.measure_backward, "num_warmups:", args.num_warmups, "num_trials:", args.num_trials)
    
    # 根据命令行参数决定是否启用 profiler
    if args.enable_profiler:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=0, warmup=args.num_warmups, active=args.num_trials, repeat=1),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            on_trace_ready=trace_handler,
        ) as prof:
            avg_time, std_time = benchmark_model(training_config, prof=prof, measure_backward=args.measure_backward, num_warmups=args.num_warmups, num_trials=args.num_trials, profile_memory=args.profile_memory, profile_memory_output=args.profile_memory_output)
    else:
        # 提供一个 no-op profiler，保证 benchmark_model 中的 prof.step() 可以安全调用
        class _NoopProf:
            def step(self):
                return None

        prof = _NoopProf()
        avg_time, std_time = benchmark_model(training_config, prof=prof, measure_backward=args.measure_backward, num_warmups=args.num_warmups, num_trials=args.num_trials, profile_memory=args.profile_memory, profile_memory_output=args.profile_memory_output)

    print(f"Average time over {args.num_trials} trials: {avg_time:.2f} ms")
    print(f"Standard deviation: {std_time:.2f} ms")
