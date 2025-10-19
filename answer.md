# Problem (benchmarking_script): 4 points

(a) Write a script to perform basic end-to-end benchmarking of the forward and backward passes in your model. Specifically, your script should support the following:  • Given hyperparameters (e.g., number of layers), initialize a model.  • Generate a random batch of data.  • Run w warm-up steps (before you start measuring time), then time the execution of n steps (either only forward, or both forward and backward passes, depending on an argument). For timing, you can use the Python timeit module (e.g., either using the timeit function, or using timeit.default_timer(), which gives you the system’s highest resolution clock, thus a better default for benchmarking than time.time()).  • Call torch.cuda.synchronize() after each step.  Deliverable: A script that will initialize a basics Transformer model with the given hyperparameters, create a random batch of data, and time forward and backward passes.

see `scripts/benchmark.py`

(b) Time the forward and backward passes for the model sizes described in §1.1.2. Use 5 warmup steps and compute the average and standard deviation of timings over 10 measurement steps. How long does a forward pass take? How about a backward pass? Do you see high variability across measurements, or is the standard deviation small?

在一个有22.5GB显存的Tesla P40 GPU上运行。
注意batch_size设置为4，context_length设置为256，取消torch.compile()。xl和2.7B模型由于显存限制，无法运行起带backward的benchmark。
结果如下：
| Model Size | Forward Pass Time (ms) | Standard Deviation (Forward) | Forward + Backward + Optimizer Step Pass Time (ms) | Standard Deviation (Forward + Backward + Optimizer Step) |
|------------|------------------------|----------------------------|----------------------------------|-----------------------------------------|
| Small      | 60.74                  | 0.19                       | 226.00                            | 0.43                                    |
| Medium     | 175.93                  | 0.91                       | 673.29                            | 0.38                                    |
| Large      | 378.62                  | 0.93                     | 1466.52                          |  1.81                                    |
| xl         | 686.80                | 0.36                     | -                         | -                                  |
| 2.7B       | 954.96                 | 0.52                      | -                        |  -                                    |

可以看到经过warmaup后，forward和backward的时间都非常稳定，标准差很小。

(c) One caveat of benchmarking is not performing the warm-up steps. Repeat your analysis without the warm-up steps. How does this affect your results? Why do you think this happens? Also try to run the script with 1 or 2 warm-up steps. Why might the result still be different?

执行命令：
```bash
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
  .venv/bin/python3 scripts/benchmark.py --model_size large --measure_backward --num_warmups 3
```

关注large模型的forward+backward结果，结果如下：
| Warm-up Steps | Forward + Backward + Optimizer Step Pass Time (ms) | Standard Deviation (Forward + Backward + Optimizer Step) |
|---------------|-----------------------------------|-----------------------------------------|
| 0             | 1637.05                           | 538.05                                  | 
| 1             | 1466.10                           | 1.34                                    |
| 2             | 1466.80                           | 1.64                                    |
| 3             | 1467.13                           | 1.30                                    |

如果没有warm-up，forward+backward的时间非常不稳定，标准差非常大，而一旦经过了哪怕一次的warm-up，时间就变得非常稳定，标准差也非常小。
看没有warm-up的结果：[3168.3522099629045, 1463.6202612891793, 1468.282602261752, 1466.5701729245484, 1465.280608739704, 1465.8218882977962, 1467.5397067330778, 1467.6494924351573, 1468.70973194018, 1468.6580197885633]
可以发现由于在第一次运行的时候需要进行一些初始化工作，比如代码运行时编译、GPU内存分配、CUDA内核编译等，这些操作会引入额外的延迟，导致第一次运行的时间显著高于后续运行的时间，在这个场景是接近3倍的差距。

# Problem (nsys_profile): 5 points

Profile your forward pass, backward pass, and optimizer step using nsys with each of the model sizes described in Table 1 and context lengths of 128, 256, 512 and 1024 (you may run out of memory with some of these context lengths for the larger models, in which case just note it in your report).

(a) What is the total time spent on your forward pass? Does it match what we had measured before with the Python standard library?

执行命令见：`./benchmark.sh`

数据太多了，只看**large模型**，统计结果如下：
* 前向传递:
    - Context length 128: 249.71 ms
    - Context length 256: 382.49 ms
    - Context length 512: 815.11 ms
    - Context length 1024:  2110.45 ms
* 前向传递+反向传递+optimizer优化:
    - Context length 128: 1023.83 ms
    - Context length 256: 1474.94 ms
    - Context length 512: OOM
    - Context length 1024: OOM

单看large model，可以看到其前向传递时间从378.62-->382.49，前向传递+反向传递时间从1466.52-->1474.94，和之前的结果相比略有增加，这应该主要是由于nsys profiling引入的开销。

(b) What CUDA kernel takes the most cumulative GPU time during the forward pass? How many times is this kernel invoked during a single forward pass of your model? Is it the same kernel that takes the most runtime when you do both forward and backward passes? (Hint: look at the “CUDA GPU Kernel Summary” under “Stats Systems View”, and filter using NVTX ranges to identify which parts of the model are responsible for which kernels.)

单看large model，然后看其context_length=256的情况：
* 前向传递:
    - 耗费最多时间的CUDA kernel: `sgemm_128*128*8_NT_vec`，占了总时间的46.6%，单step耗时为1.729/10 s。
    - 其次耗费时间的CUDA kernel: `sgemm_128*128*8_NN_vec`，占了总时间的18.1%，单step耗时为0.671/10 s。
* 前向传递+反向传递+optimizer优化:
    - 耗费最多时间的CUDA kernel: `sgemm_128*128*8_TN_vec`，占了总时间的17.2%，单step耗时为2.477/10 s。
    - 其次耗费时间的CUDA kernel: `sgemm_128*128*8_NT_vec`，占了总时间的15.6%，单step耗时为2.250/10 s。
    - 再其次耗费时间的CUDA kernel: `sgemm_128*128*8_NN_vec`，占了总时间的12.9%，单step耗时为1.852/10 s。

(c) Although the vast majority of FLOPs take place in matrix multiplications, you will notice that several other kernels still take a non-trivial amount of the overall runtime. What other kernels besides matrix multiplies do you see accounting for non-trivial CUDA runtime in the forward pass?

单看large model，然后看其context_length=256的情况：
* 前向传递:
    - 除了矩阵乘法的sgemm系列kernel外，耗费时间较多的kernel还有`void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3)`，占了总时间的5.0%，排名第三，单step耗时为185.724/10 ms。
    - 其次是`void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>>(at::TensorIteratorBase &, const T1 &)::[lambda(int) (instance 1)]>(int, T3)`，占了总时间的4.4%，排名第4，单step耗时为163.324/10 ms。
* 前向传递+反向传递+optimizer优化:
    - 除了矩阵乘法的sgemm系列kernel外，耗费时间较多的kernel还有`void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, float, at::native::binary_internal::MulFunctor<float>>, std::array<char *, (unsigned long)3>>(int, T2, T3)`，占了总时间的5.5%，排名第4，单step耗时为792.521/10 ms。
    - 其次是`void at::native::<unnamed>::multi_tensor_apply_kernel<at::native::<unnamed>::TensorListMetadata<(int)1>, at::native::<unnamed>::BinaryOpScalarFunctor<float, (int)1, (int)1, (int)0>, std::multiplies<float>, float>(T1, T2, T3...)`，占了总时间的4.5%，排名第5，单step耗时为683.414/10 ms。这是 PyTorch 内部的 fused multi-tensor kernel，它通常由 优化器（optimizer） 调用，比如：Adam / AdamW / SGD 等中进行权重更新：`param=param−lr×grad`。
    
(d) Profile running one complete training step with your implementation of AdamW (i.e., the forward pass, computing the loss and running a backward pass, and finally an optimizer step, as you’d do during training). How does the fraction of time spent on matrix multiplication change, compared to doing inference (forward pass only)? How about other kernels?

上面比较的一直是带optimizer优化的

(e) Compare the runtime of the softmax operation versus the matrix multiplication operations within the self-attention layer of your model during a forward pass. How does the difference in runtimes compare to the difference in FLOPs?

单看large model，然后看其context_length=256的只有前向传播的情况：
* 一次scaled dot product attention耗费1.326ms，softmax耗费305.400us，计算attention score的QK矩阵乘耗费337.166us，计算attention 448.415us。其余还有点mask的结果。
* 理论上：
    - 单attention head的维度为d_model/num_heads=1280/20=64
    - QK的FLOPS：FLOPs_QK = 2 × batch_size × context_length × (d_model/num_heads) × context_length = 2 × 4 × 256 × 64 × 256 = 33554432
    - AK的FLOPS：FLOPs_AK = 2 × batch_size × context_length × context_length × (d_model/num_heads) = 2 × 4 × 256 × 256 × 64 = 33554432
    - softmax的FLOPS(softmax 涉及若干逐元素操作（减 max、exp、相加求和、除法等）。把 exp 等视作若干 FLOP，保守估计 ~10 FLOPs / 元素，因为exp 比普通加乘要“重”)：FLOPs_softmax = 10 × batch_size × context_length × context_length = 10 × 4 × 256 × 256 = 2621440
* 可以看到softmax的FLOPS大约是QK或AK的0.078倍，但是其运行时间大约是QK或AK的0.9倍，softmax的运行时间相对FLOPS来说更高一些。这可能是因为：
    - softmax涉及指数运算和归一化操作，这些操作在GPU上可能没有矩阵乘法那样高度优化。
    - 由于softmax 需要对每行做 sum（归一化），涉及跨线程块的 reduction 或多步局部归约，带来同步/内存流量开销。
    - softmax 操作常常分成很多小 kernel（或单个 kernel 但并行度/算量相对较低），导致 kernel 启动/调度开销在总时间里占比变大。

# Problem (mixed_precision_accumulation): 1 point

Run the following code and commment on the (accuracy of the) results. 

```python
s = torch.tensor(0,dtype=torch.float32) 
for i in range(1000): 
    s += torch.tensor(0.01,dtype=torch.float32) 
print(s)  

s = torch.tensor(0,dtype=torch.float16) 
for i in range(1000): 
    s += torch.tensor(0.01,dtype=torch.float16) 
print(s)  

s = torch.tensor(0,dtype=torch.float32) 
for i in range(1000): 
    s += torch.tensor(0.01,dtype=torch.float16) 
print(s)

s = torch.tensor(0,dtype=torch.float32) 
for i in range(1000): 
    x = torch.tensor(0.01,dtype=torch.float16) 
    s += x.type(torch.float32)
print(s)
```

运行结果如下：

```bash
tensor(10.0001)
tensor(9.9531, dtype=torch.float16)
tensor(10.0021)
tensor(10.0021)
```

可以看到全float32是精度最高的，而全float16的精度最低，少了0.0469。混合精度的两种写法结果是一样的，精度也比全float16高，和全float32相比少了0.0020。关键在于使用float32进行累加，可以有效减少由于精度不足带来的累积误差，从而提升最终结果的准确性。

# Problem (benchmarking_mixed_precision): 2 points

(a) Consider the following model ToyModel. Suppose we are training the model on a GPU and that the model parameters are originally in FP32. We’d like to use autocasting mixed precision with FP16. What are the data types of:  • the model parameters within the autocast context,  • the output of the first feed-forward layer (ToyModel.fc1),  • the output of layer norm (ToyModel.ln),  • the model’s predicted logits,  • the loss,  • and the model’s gradients?

使用如下的代码进行验证：

```python
class ToyModel(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = torch.nn.Linear(in_features, 10, bias=False)
        self.ln = torch.nn.LayerNorm(10)
        self.fc2 = torch.nn.Linear(10, out_features, bias=False)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x

device = "cuda" if torch.cuda.is_available() else "cpu"

model = ToyModel(16, 4).to(device)
x = torch.randn(2, 16, device=device)

# 打印参数 dtype（参数通常仍为 float32）
print("Parameter dtypes:")
for n, p in model.named_parameters():
    print(f"  {n}: {p.dtype}")

# 注册 leaf-module 的 forward hook，用于打印输出 dtype
hooks = []
def fwd_hook(module, inp, out):
    def fmt(t):
        return f"dtype={getattr(t,'dtype',None)}, device={getattr(t,'device',None)}, shape={getattr(t,'shape',None)}"
    if isinstance(out, (tuple, list)):
        info = ", ".join(fmt(o) for o in out)
    else:
        info = fmt(out)
    print(f"[FWD] {module.__class__.__name__}: {info}")

def bwd_hook(module, grad_input, grad_output):
    def fmt(t):
        return f"dtype={getattr(t,'dtype',None)}, device={getattr(t,'device',None)}, shape={getattr(t,'shape',None)}"
    gin = ", ".join(fmt(g) for g in grad_input) if isinstance(grad_input, (tuple, list)) else fmt(grad_input)
    gout = ", ".join(fmt(g) for g in grad_output) if isinstance(grad_output, (tuple, list)) else fmt(grad_output)
    print(f"[BWD] {module.__class__.__name__}: grad_input=[{gin}] grad_output=[{gout}]")

for name, m in model.named_modules():
    if len(list(m.children())) == 0:
        hooks.append(m.register_forward_hook(fwd_hook))
        hooks.append(m.register_full_backward_hook(bwd_hook))


# 在 autocast 下运行并打印最终输出 dtype
with torch.autocast(device_type="cuda", dtype=torch.float16):
    y = model(x)
    print("Output y dtype:", y.dtype, "device:", y.device)
    print("="*60)
    loss = y.sum()
    print("Loss dtype:", loss.dtype, "device:", loss.device)
    print("="*60)
    loss.backward()
    print("="*60)
    print("Parameter dtypes:")
    for n, p in model.named_parameters():
        print(f"  {n}: {p.dtype}")
    print("Gradient dtypes:")
    for n, p in model.named_parameters():
        print(f"  {n}: {p.grad.dtype}")

# 清理 hooks
for h in hooks:
    h.remove()
```

运行结果如下：

```text
Parameter dtypes:
  fc1.weight: torch.float32
  ln.weight: torch.float32
  ln.bias: torch.float32
  fc2.weight: torch.float32
[FWD] Linear: dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 10])
[FWD] ReLU: dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 10])
[FWD] LayerNorm: dtype=torch.float32, device=cuda:0, shape=torch.Size([2, 10])
[FWD] Linear: dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 4])
Output y dtype: torch.float16 device: cuda:0
============================================================
Loss dtype: torch.float32 device: cuda:0
============================================================
[BWD] Linear: grad_input=[dtype=torch.float32, device=cuda:0, shape=torch.Size([2, 10])] grad_output=[dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 4])]
[BWD] LayerNorm: grad_input=[dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 10])] grad_output=[dtype=torch.float32, device=cuda:0, shape=torch.Size([2, 10])]
[BWD] ReLU: grad_input=[dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 10])] grad_output=[dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 10])]
[BWD] Linear: grad_input=[dtype=None, device=None, shape=None] grad_output=[dtype=torch.float16, device=cuda:0, shape=torch.Size([2, 10])]
============================================================
Parameter dtypes:
  fc1.weight: torch.float32
  ln.weight: torch.float32
  ln.bias: torch.float32
  fc2.weight: torch.float32
Gradient dtypes:
  fc1.weight: torch.float32
  ln.weight: torch.float32
  ln.bias: torch.float32
  fc2.weight: torch.float32
```

可以看到结果如下：
* 模型参数：float32
* 第一层全连接层Linear输出：float16
* 层归一化LayerNorm输出：float32
* 模型预测logits输出：float16
* loss：float32
* 模型梯度计算过程：float16
* 模型梯度最终存储：float32

(b) You should have seen that FP16 mixed precision autocasting treats the layer normalization layer differently than the feed-forward layers. What parts of layer normalization are sensitive to mixed precision? If we use BF16 instead of FP16, do we still need to treat layer normalization differently? Why or why not?

在layer normalization中，计算均值和方差的部分对数值精度比较敏感，因为这些统计量需要较高的精度来避免数值不稳定性，特别是在输入数据范围较大或分布不均匀的情况下。如果使用BF16（bfloat16）代替FP16，由于BF16具有更大的指数范围，可以更好地表示非常大或非常小的数值，因此在某些情况下可能不需要像FP16那样特别处理层归一化。不过实际测试下来，pytorch依然使用了更高精度的数据类型（如float32）。

(c) Modify your benchmarking script to optionally run the model using mixed precision with BF16. Time the forward and backward passes with and without mixed-precision for each language model size described in §1.1.2. Compare the results of using full vs. mixed precision, and comment on any trends as model size changes. You may find the nullcontext no-op context manager to be useful.

由于使用的机器是P40 GPU，不支持bfloat16混合精度训练，所以这里实验发现使用的显存和计算时间反而还都变大了。理论上来说，bfloat16混合精度应该会减少显存使用并加快计算速度，尤其是在较大模型上，因为bfloat16可以更高效地利用GPU的计算资源和内存带宽。

# Problem (memory_profiling): 4 points

查看文档：<https://xeh61jru4u.feishu.cn/docx/SDRQdeSMBoFPjgx4CLHcoslNnTb>

# Problem (pytorch_attention): 2 points

(a) Benchmark your attention implementation at different scales. Write a script that will:  (a) Fix the batch size to 8 and don’t use multihead attention (i.e. remove the head dimension).  (b) Iterate through the cartesian product of [16, 32, 64, 128] for the head embedding dimension dmodel, and [256, 1024, 4096, 8192, 16384] for the sequence length.  (c) Create random inputs Q, K, V for the appropriate size.  (d) Time 100 forward passes through attention using the inputs.  (e) Measure how much memory is in use before the backward pass starts, and time 100 backward passes.  (f) Make sure to warm up, and to call torch.cuda.synchronize() after each forward/backward pass.

运行结果如下：

| d_model | max_seq_len | Forward Mean (ms) | Forward Std (ms) | Backward Mean (ms) | Backward Std (ms) | Backward/Forward |
|:--------:|:------------:|:-----------------:|:----------------:|:------------------:|:-----------------:|:----------------:|
| 16 | 256 | 1.27 | 0.02 | 1.98 | 0.06 | 1.56 |
| 16 | 1024 | 3.46 | 0.04 | 7.10 | 0.04 | 2.05 |
| 16 | 4096 | 42.74 | 0.09 | 100.40 | 0.16 | 2.35 |
| 16 | 8192 | 175.69 | 0.13 | 407.18 | 0.22 | 2.32 |
| 16 | 16384 | OOM (failed) | — | OOM (failed) | — | — |
| 32 | 256 | 1.27 | 0.02 | 2.62 | 0.06 | 2.06 |
| 32 | 1024 | 3.44 | 0.03 | 7.10 | 0.07 | 2.06 |
| 32 | 4096 | 43.16 | 0.10 | 94.86 | 0.14 | 2.20 |
| 32 | 8192 | 177.17 | 0.11 | 381.64 | 0.16 | 2.15 |
| 32 | 16384 | OOM (failed) | — | OOM (failed) | — | — |
| 64 | 256 | 1.26 | 0.02 | 1.73 | 0.05 | 1.37 |
| 64 | 1024 | 3.52 | 0.03 | 7.18 | 0.07 | 2.04 |
| 64 | 4096 | 44.21 | 0.05 | 97.67 | 0.13 | 2.21 |
| 64 | 8192 | 181.58 | 0.17 | 391.02 | 0.22 | 2.15 |
| 64 | 16384 | OOM (failed) | — | OOM (failed) | — | — |
| 128 | 256 | 1.33 | 0.04 | 1.86 | 0.12 | 1.40 |
| 128 | 1024 | 3.82 | 0.03 | 7.79 | 0.07 | 2.04 |
| 128 | 4096 | 46.21 | 0.06 | 102.64 | 0.18 | 2.22 |
| 128 | 8192 | 190.82 | 0.86 | 408.15 | 0.90 | 2.14 |
| 128 | 16384 | OOM (failed) | — | OOM (failed) | — | — |

注意到一个点，大多数context length从4096翻倍变为8192的时候，时间都是直接翻4倍。说明这时上下文长度这一相关维度成为最关键的因素。

显存不足（22.5GB）的最小配置为：d_model=16, seq_len=16384。

观察d_model=64, max_seq_len=8192的条件下，forward最高显存占用是13.2GB，backward最高显存占用是16.6GB。

# Problem (torch_compile): 2 points

因为P40架构太老了，导致torch.compile 的底层编译器（Triton）不支持它，所以先跳过这部分。


