import argparse
import timeit
import torch
from statistics import mean
from cs336_basics.models.model import OneHeadSelfAttention

def benchmark(d_model: int, max_seq_len: int, use_compile: bool = False, num_warmups: int = 10, num_trials: int = 100, profile_memory: bool = False, profile_memory_output: str = "memory_snapshot.pickle"):
    attentionModel = OneHeadSelfAttention(d_model=d_model, max_seq_len=max_seq_len, is_use_rope=False).cuda()
    if use_compile:
        attentionModel = torch.compile(attentionModel)
        print("Model compiled with torch.compile")

    random_input = torch.randn(8, max_seq_len, d_model).cuda()

    attentionModel.train()

    out = None

    if profile_memory:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    # warmup forward passes
    for _ in range(num_warmups):
        out = attentionModel(random_input)
        torch.cuda.synchronize()
    # timed forward passes
    times = []
    for _ in range(num_trials):
        start = timeit.default_timer()
        out = attentionModel(random_input)
        torch.cuda.synchronize()
        end = timeit.default_timer()
        times.append((end - start) * 1000)
    
    loss = out.sum()
    # warmup backward passes
    for _ in range(num_warmups):
        attentionModel.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        torch.cuda.synchronize()
    times_backward = []
    # timed backward passes
    for _ in range(num_trials):
        attentionModel.zero_grad(set_to_none=True)
        start = timeit.default_timer()
        loss.backward(retain_graph=True)
        torch.cuda.synchronize()
        end = timeit.default_timer()
        times_backward.append((end - start) * 1000)

    if profile_memory:
        torch.cuda.memory._dump_snapshot(profile_memory_output)
        torch.cuda.memory._record_memory_history(enabled=None)
    print(f"Forward Pass: Mean latency: {mean(times):.2f} ms, std: {torch.std(torch.tensor(times)).item():.2f} ms")
    print(f"Backward Pass: Mean latency: {mean(times_backward):.2f} ms, std: {torch.std(torch.tensor(times_backward)).item():.2f} ms")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark runner with model params")
    parser.add_argument("--d_model", type=int, default=16, help="d_model size of the attention model")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Maximum sequence length for the attention model")
    parser.add_argument("--num_warmups", type=int, default=10, help="warmup 次数")
    parser.add_argument("--num_trials", type=int, default=100, help="benchmark 试次数")
    parser.add_argument("--profile_memory", action='store_true', help="是否使用内存分析")
    parser.add_argument("--profile_memory_output", type=str, default="memory_snapshot.pickle", help="内存分析输出文件名")
    parser.add_argument("--use_compile", action='store_true', help="是否使用compile")
    args = parser.parse_args()
    print("Config: ", args)
    benchmark(d_model=args.d_model, max_seq_len=args.max_seq_len, use_compile=args.use_compile, num_warmups=args.num_warmups, num_trials=args.num_trials, profile_memory=args.profile_memory, profile_memory_output=args.profile_memory_output)
