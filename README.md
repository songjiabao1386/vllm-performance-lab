# vLLM Performance Lab：从推理部署到 GPU 性能剖析

> **GitHub 仓库内容**：本仓库保存实验文档、7份基准JSON、分析脚本、派生统计、4组Perfetto SQL输出及4张 Perfetto UI 真实截图。`profiles/`仅提交文本统计。模型权重、原始Trace、Nsight二进制/SQLite和完整云容器日志保留在本地，不包含在Git中。重新执行Trace/SQLite分析前，需要从自己的实验采集中恢复第2节列出的原始文件；仅查看README、基准JSON和派生结果无需GPU或原始Trace。`analysis/input_manifest.json`记录本次本地复核的50个原始输入的大小与SHA256，用于核对数据来源。

> **本地原始数据复核（2026-12-02）**：本页以原有实验 README 为基础，核对了 `benchmarks/` 的 7 份 JSON、4 份并发 GPU Trace、服务日志和 Nsight SQLite。已实际使用 **Perfetto UI v59.1** 分析并发 32，核对真实时间线和 SQL 结果，保留界面截图；另使用 **Perfetto Trace Processor v59.1** 对并发 1/8/16/32 全部运行相同 SQL。新增结果与可复现入口见[第 14 节](#14-本地复核与-perfetto-分析)。这是既有采集数据的重新分析，未重新运行 GPU 压测。

![Perfetto UI：并发32 GPU时间线总览](figures/perfetto/perfetto_ui_overview.jpg)

[查看时间线截图原图](figures/perfetto/perfetto_ui_overview.jpg)

此图直接截取自 Perfetto UI，展示原始 `concurrency_32.pt.trace.json.gz` 的 CPU/GPU 轨道。图中事件由 Perfetto 自身渲染。第14.4节提供选中事件的放大界面和 SQL 查询界面截图。



> 基于 Qwen2.5-1.5B-Instruct、vLLM 0.33.0 与单卡 NVIDIA GPU 的可复现实验记录。通过 Serving Benchmark、PyTorch Profiler、Nsight Systems 和 SQLite 时间线分析，研究 Continuous Batching、GEMV/GEMM、Chunked Prefill、KV Cache、CUDA Graph 及 CPU/GPU 协同机制。

![vLLM](https://img.shields.io/badge/vLLM-0.33.0-blue) ![Python](https://img.shields.io/badge/Python-3.12-blue) ![CUDA](https://img.shields.io/badge/CUDA-cu130-green) ![Nsight](https://img.shields.io/badge/Nsight%20Systems-2026.6.1-green) ![Status](https://img.shields.io/badge/status-in%20progress-orange)

## 1. 项目简介

本项目面向 AI Infra / LLM Serving 的实践学习，目标不仅是成功部署大模型，更是理解推理引擎在请求调度、模型执行、算子选择、GPU 访存和 CPU/GPU 同步方面的真实行为，并建立从系统级性能现象反向定位底层源码的能力。

研究流程：

```mermaid
flowchart TD
    A[环境搭建与模型部署] --> B[Serving Benchmark 性能基线]
    B --> C[PyTorch Profiler 算子热点分析]
    C --> D[并发扩展实验]
    D --> E[GEMV / GEMM 对照与调度行为]
    E --> F[Nsight Systems 系统级追踪]
    F --> G[SQLite GPU 时间线分析]
    G --> H[Idle Gap 与请求边界验证]
    H --> I[后续源码剖析与优化]
```

### 1.1 阶段性成果

- 完成 vLLM 0.33.0 部署。
- 基线实验：并发 4、输入 512、输出 128，实测输出吞吐量 **626.55 tok/s**。
- 并发扩展实验：并发上限由 1 增至 32，吞吐量由 **178.36 增至 3025.43 tok/s（16.96×）**，Mean TPOT 由 5.27 增至 7.98 ms。
- 单请求 Profiler 实验：两组 GEMV Kernel 占 Nsight Systems GPU Kernel 累计时间约 **70.96%**。
- 并发对照实验：纯 Decode 满批迭代由 4.743 ms（B=1）增至 6.330 ms（B=32），单位 Token 阶段时间摊销降至约 0.198 ms。
- 从混合批次标记观察到 **2048 Token 有效调度预算**及 Chunked Prefill 行为。
- Nsight Systems 捕获 11,444 次 GPU Kernel 执行；时间线活动覆盖率 **85.46%**，活动间隙合计 34.193 ms。
- 通过 SQLite 验证最大间隙 17.868 ms 位于两个串行请求的 GPU 执行边界；排除该间隙后，覆盖率重新计算为 92.49%（非优化实测）。

> 本 README 根据实验终端输出整理，并追加本地原始数据和 Perfetto 交叉复核。实测值、计算衍生值和机制推断均作区分。未获得硬件计数器数据，因此不将 Memory Bound、Tensor Core 利用率或具体调度器瓶颈表述为已经证实的结论。

## 2. 实验环境与项目结构

### 2.1 硬件及软件

| 项目 | 实验配置 |
|---|---|
| 平台 | AutoDL Linux 云容器，单卡 |
| GPU | Trace 报告 NVIDIA GeForce RTX 4080 SUPER；云实例为 vGPU-32GB，物理资源映射未独立确认 |
| 显存 | 云环境报告约 32GB；Trace 的 `totalGlobalMem=33796456448`（约 31.48 GiB），属于本实例可见容量，不作为标准零售卡规格 |
| Compute Capability | 8.9 |
| CPU | 云实例配置为 16 vCPU |
| OS | Ubuntu 22.04 |
| Linux Kernel | 5.15.0-78-generic |
| Python | 3.12（实验环境） |
| NVIDIA Driver | 595.71.05 |
| 驱动报告 CUDA 版本 | 13.2 |
| vLLM | 0.33.0，API fingerprint `vllm-0.33.0-d0c31d5c` |
| 安装方式 | `uv pip install ... --torch-backend=cu130` |
| 原始镜像 PyTorch | 2.8.0+cu128（安装 vLLM 前） |
| 实验环境 PyTorch | 最终准确版本未在实验日志中记录，需补测 |
| 模型 | Qwen/Qwen2.5-1.5B-Instruct |
| 模型精度 | FP16 |
| Nsight Systems | 2026.6.1.251-266139333969v0 |
| Nsight Compute | 尚未安装 |

### 2.2 项目目录

完整本地实验目录包含以下产物（GitHub仅保存上述轻量文件）；本次新增 `analysis/`、`figures/perfetto/` 和根目录 README。模型和原始 Trace 体积较大，默认不纳入 Git。

```text
vllm-lab/
├── README.md
├── models/
│   └── Qwen2.5-1.5B-Instruct/
├── benchmarks/
│   ├── baseline.json
│   └── concurrency_{1,2,4,8,16,32}.json
├── logs/
│   ├── server.log
│   ├── benchmark_baseline.log
│   ├── profiling.log
│   ├── concurrency_*.log
│   ├── profile_concurrency_*.log
│   ├── nsight_server.log
│   ├── nsight_bench.log
│   ├── nsight_timeline_analysis.log
│   └── nsight_idle_gap_analysis.log
├── profiles/
│   ├── rank0.profiler_out.txt         # 最近一轮 PyTorch Profiler
│   ├── rank0.*.pt.trace.json.gz
│   ├── concurrency_compare/
│   │   ├── concurrency_{1,8,16,32}.txt
│   │   └── concurrency_*.pt.trace.json.gz
│   └── nsight/
│       ├── test_matmul.nsys-rep
│       ├── test_matmul.sqlite
│       ├── vllm_serving.1.nsys-rep
│       ├── vllm_serving.1.sqlite
│       └── vllm_serving.1_stats.txt
└── scripts/
    ├── analyze_nsys.py
    └── analyze_idle_gap.py
```

### 2.3 实验索引

| 编号 | 实验 | 状态 |
|---|---|---|
| ENV | 环境安装、本地模型部署、API 验证 | 完成 |
| EXP-01 | Serving Benchmark 基线 | 完成 |
| EXP-02 | PyTorch Profiler 单请求算子热点 | 完成 |
| EXP-03 | 并发扩展能力与延迟权衡 | 完成 |
| EXP-04 | 多并发 Kernel 对照、Chunked Prefill 观察 | 完成 |
| EXP-05 | Nsight Systems 安装及 GEMM 微基准验证 | 完成 |
| EXP-06 | vLLM 系统级 CUDA 追踪 | 完成 |
| EXP-07 | SQLite GPU 时间线、Idle Gap 与请求边界 | 完成 |
| EXP-08 | Token Budget 控制变量实验 | 待做 |
| EXP-09 | CUDA Graph 对照实验 | 待做 |
| EXP-10 | Nsight Compute / Roofline 硬件验证 | 待做，权限待确认 |
| EXP-11 | 源码调用链分析与优化 | 待做 |

> 此处重新统一了实验编号，以实际完成的工作为准，不沿用讨论过程中临时变化的编号。

## 3. ENV：环境搭建与推理验证

### 3.1 安装 vLLM

```bash
uv venv --python 3.12 ~/venvs/vllm-cu130
source ~/venvs/vllm-cu130/bin/activate

export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
export UV_HTTP_TIMEOUT=300
export UV_HTTP_RETRIES=5
export UV_CONCURRENT_DOWNLOADS=8
uv pip install 'vllm==0.33.0' --torch-backend=cu130 -v

mkdir -p ~/vllm-lab/{models,logs,profiles,benchmarks,scripts}
cd ~/vllm-lab
```

### 3.2 本地模型下载

第一次通过 Hugging Face 模型 ID 直接启动时，API Server 长时间停留在参数输出阶段，GPU 显存仅 1 MiB、GPU 利用率 0%，HTTP 连接被拒绝。怀疑网络访问阻塞，但未通过网络诊断最终确认。随后改为 ModelScope 下载模型、本地离线加载，服务成功启动。

```bash
uv pip install modelscope --index-url https://pypi.tuna.tsinghua.edu.cn/simple
modelscope download \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --local_dir "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct"
```

### 3.3 启动服务（终端 A）

```bash
source ~/venvs/vllm-cu130/bin/activate
cd ~/vllm-lab
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_LOGGING_LEVEL=DEBUG
set -o pipefail

vllm serve "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct" \
  --served-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --dtype float16 --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$HOME/vllm-lab/profiles\",\"torch_profiler_with_stack\":false}" \
  2>&1 | tee logs/server.log
```

配置说明：最大上下文长度 4096、显存预算比例 0.85、关闭 Prefix Caching、保留默认 CUDA Graph 策略，Torch Profiler 在收到采集请求时启用。

### 3.4 验证推理（终端 B）

```bash
source ~/venvs/vllm-cu130/bin/activate
cd ~/vllm-lab
curl -i http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models

curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-1.5B-Instruct","prompt":"Explain what a GPU is.","max_tokens":64,"temperature":0}'
```

实测 `/health` 返回 `HTTP/1.1 200 OK`。推理成功返回关于 GPU 的英文解释，`finish_reason=length`，输入 7 Tokens，输出 64 Tokens，总计 71 Tokens。

## 4. EXP-01：Serving Benchmark 性能基线

### 4.1 实验命令

```bash
cd ~/vllm-lab
vllm bench serve \
  --backend vllm --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --tokenizer "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct" \
  --dataset-name random --random-input-len 512 --random-output-len 128 \
  --random-range-ratio 0 --num-prompts 32 --num-warmups 2 \
  --max-concurrency 4 --request-rate inf --ignore-eos --seed 42 \
  --save-result --save-detailed --result-dir ./benchmarks \
  --result-filename baseline.json \
  2>&1 | tee logs/benchmark_baseline.log
```

### 4.2 实测数据

| 指标 | 结果 |
|---|---:|
| Successful / Failed Requests | 32 / 0 |
| Benchmark Duration | 6.54 s |
| Total Input Tokens | 16384 |
| Total Generated Tokens | 4096 |
| Request Throughput | 4.89 req/s |
| Output Token Throughput | 626.55 tok/s |
| Peak Output Token Throughput | 644.00 tok/s |
| Total Token Throughput | 3132.73 tok/s |
| Mean / Median / P99 TTFT | 97.40 / 101.33 / 116.61 ms |
| Mean / Median / P99 TPOT | 5.66 / 5.61 / 5.85 ms |
| Mean / Median / P99 ITL | 5.66 / 5.62 / 7.24 ms |
| Peak Concurrent Requests | 12 |

### 4.3 指标定义与分析

- **TTFT（Time to First Token）**：从客户端发起请求到接收到首 Token 的时间，包含排队、输入处理、Prefill 等，不等于纯 Prefill GPU 时间。
- **TPOT（Time per Output Token）**：每个请求首 Token 之后的平均 Token 间隔。
- **ITL（Inter-token Latency）**：相邻输出 Token 的时间间隔统计。
- **Output Throughput**：总输出 Token 数除以 Benchmark 耗时。

根据固定输出长度，平均端到端延迟可近似重建为 `97.40 + 127 × 5.66 = 816.22 ms`，其中首 Token 后约 718.82 ms，占约 88.1%。这是根据舍入后的指标推算，并非独立测得的 GPU 时间。

工具报告的 Peak Concurrent Requests 为 12，而客户端配置为 4，统计口径尚未核实，不将其解释为实际 GPU Batch Size。基线没有显式指定 `--temperature 0`，采样由服务端决定；后续 EXP-03 改为 Greedy Sampling，因此并发 4 被重新测量。

## 5. EXP-02：PyTorch Profiler 算子级剖析

### 5.1 实验命令

保持 Torch Profiler 服务运行。使用短输出、低并发以控制 Trace 体积。

```bash
c
```

首次产生 Rank 0 Trace（约 609 KiB）和算子统计（约 21 KiB），AsyncLLM 前端 Trace 约 841 B，前端统计仅 1 B。后者不足以支持完整的 Scheduler/前端延迟分析。

### 5.2 Serving 与阶段统计

| 指标 | 结果 |
|---|---:|
| 成功 / 失败请求 | 2 / 0 |
| 输入 / 输出 Tokens | 1024 / 32 |
| Benchmark Duration | 0.28 s |
| Request Throughput | 7.18 req/s |
| Output Throughput | 114.88 tok/s |
| Total Token Throughput | 3791.17 tok/s |
| Mean / Median / P99 TTFT | 60.31 / 60.31 / 68.79 ms |
| Mean / Median / P99 TPOT | 5.19 / 5.19 / 5.21 ms |
| Mean / Median / P99 ITL | 5.19 / 5.45 / 6.29 ms |
| Self CPU Time Total | 204.550 ms |
| Self CUDA Time Total | 200.858 ms |

| 阶段标记 | 次数 | CUDA 累计时间 | 平均时间 |
|---|---:|---:|---:|
| `execute_context_1(512)_generation_0(0)` | 2 | 57.368 ms | 28.684 ms |
| `execute_context_0(0)_generation_1(1)` | 30 | 143.633 ms | 4.788 ms |

每个请求一次 Prefill 并产生首 Token，再执行 15 次 Decode；实测 2 次 Prefill、30 次 Decode，与工作负载吻合。两个阶段标记归一化后约为 28.54% / 71.46%。标记和 Kernel 属于不同统计层级，不能叠加；标记累计时间也不等同于互斥 GPU 墙钟时间。

### 5.3 核心 GPU Kernel

| Kernel / Operator | CUDA 累计时间 (ms) | Calls | 平均 (μs) |
|---|---:|---:|---:|
| `internal::gemvx...` ① | 105.939 | 2552 | 41.512 |
| `internal::gemvx...` ② | 35.981 | 840 | 42.835 |
| `aten::mm` | 21.384 | 32 | 668.239 |
| CUTLASS TensorOp GEMM ① | 18.359 | 56 | 327.842 |
| CUTLASS TensorOp GEMM ② | 9.630 | 56 | 171.964 |
| FlashAttention SplitKV Combine | 5.847 | 840 | 6.961 |
| FlashAttention SplitKV Decode | 5.651 | 840 | 6.727 |
| Ampere FP16 GEMM ① | 2.473 | 56 | 44.155 |
| Ampere FP16 GEMM ② | 2.440 | 56 | 43.570 |
| `aten::_softmax` | 1.639 | 32 | 51.230 |
| FlashAttention Prefill | 1.540 | 56 | 27.507 |
| `triton_red_fused_fused_add_rms_norm_2` | 1.503 | 896 | 1.677 |
| `reshape_and_cache_flash_kernel` | 1.479 | 896 | 1.650 |
| `triton_poi_fused_mul_silu_slice_1` | 1.386 | 896 | 1.547 |
| `triton_red_fused_fused_add_rms_norm_0` | 1.358 | 896 | 1.515 |

两组 GEMV 累计 141.920 ms、3392 次调用。Profiler 显示的时间基准下约为 70.66%。PyTorch Operator、CUDA Kernel 与阶段标记有重叠归因，不能对全部行直接求和。底层 Kernel 占比将在 EXP-06 用 Nsight Systems 独立交叉验证。

CPU 侧主要记录：`cudaEventSynchronize` 32 次、56.925 ms（Self CPU 27.83%）；`cudaGraphLaunch` 88 次、17.757 ms；`cudaLaunchKernel` 592 次、7.287 ms。同步等待不等于可优化的 CPU 计算开销。

### 5.4 结合 Qwen 模型结构理解算子

| 参数 | 数值 |
|---|---:|
| Transformer Layers | 28 |
| Hidden Size | 1536 |
| Intermediate Size | 8960 |
| Attention Heads / KV Heads | 12 / 2 |
| Head Dimension | 128 |

28 × 32 = 896：与 KV Cache 写入、Fused RMSNorm、Fused SiLU 的调用次数吻合。28 × 30 = 840：与 Decode SplitKV/Combine 的调用次数吻合。28 × 2 = 56：与 Prefill Attention 次数吻合。说明 Trace 中可以观察到模型层与推理迭代的重复结构。

FP16 KV Cache 每 Token 理论有效数据量（不含对齐、预分配及缓冲区）：

```text
2(K,V) × 28(layers) × 2(KV heads) × 128(head dim) × 2(bytes)
= 28672 bytes = 28 KiB/token
512 tokens = 14 MiB
```

单层 MLP Down Projection 的权重矩阵为 8960 × 1536，FP16 权重约 27.53 MB。Decode B=1 时，计算量约 27.53 MFLOPs；Prefill 512 Tokens 时约 14.09 GFLOPs。仅考虑读取权重一次，理论算术强度分别约 1 与 512 FLOPs/Byte；实际还存在输入/输出、缓存、重复访存和其他计算。

因此，低批量 Decode 可能更受访存限制，而高批量有更好的权重复用潜力。此处是理论解释，并非实测 DRAM 带宽结论。

Trace 可下载至本地，用 [Perfetto](https://ui.perfetto.dev/) 打开。若需要解压，使用 `gzip -dk profiles/rank0.*.pt.trace.json.gz`（存在多个 Trace 时建议指定具体文件）。

## 6. EXP-03：并发扩展能力与延迟权衡

### 6.1 控制变量与命令

固定输入 512、输出 128、请求数 128、随机种子 42、Greedy Sampling、2 个额外 Warmup 请求、无限目标请求速率。仅改变客户端并发上限，不开启 Profiler。

```bash
cd ~/vllm-lab
set -o pipefail
for c in 1 2 4 8 16 32; do
  vllm bench serve \
    --backend vllm --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --model Qwen/Qwen2.5-1.5B-Instruct \
    --tokenizer "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct" \
    --dataset-name random --random-input-len 512 --random-output-len 128 \
    --random-range-ratio 0 --num-prompts 128 --num-warmups 2 \
    --max-concurrency "$c" --request-rate inf --ignore-eos \
    --temperature 0 --seed 42 --save-result --save-detailed \
    --result-dir ./benchmarks --result-filename "concurrency_${c}.json" \
    2>&1 | tee "logs/concurrency_${c}.log" || break
done

for c in 1 2 4 8 16 32; do
  echo "========== Concurrency: $c =========="
  grep -E 'Successful requests|Output token throughput|Mean TTFT|Mean TPOT|P99 TTFT|P99 TPOT' \
    "logs/concurrency_${c}.log"
done
```

### 6.2 实测数据

全部六组均有 128 个成功请求，共 768 个成功请求。

| 并发上限 | 成功请求 | Output Throughput (tok/s) | Mean TTFT (ms) | P99 TTFT (ms) | Mean TPOT (ms) | P99 TPOT (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 178.36 | 48.16 | 58.94 | 5.27 | 5.31 |
| 2 | 128 | 339.26 | 62.21 | 76.52 | 5.45 | 5.50 |
| 4 | 128 | 637.51 | 94.16 | 110.06 | 5.58 | 5.78 |
| 8 | 128 | 1168.60 | 140.31 | 187.90 | 5.78 | 6.25 |
| 16 | 128 | 1993.93 | 210.39 | 297.42 | 6.41 | 7.35 |
| 32 | 128 | 3025.43 | 331.63 | 571.36 | 7.98 | 9.83 |

```mermaid
xychart-beta
    title "Output Throughput vs. Concurrency"
    x-axis "Concurrency" [1, 2, 4, 8, 16, 32]
    y-axis "Tokens/s" 0 --> 6000
    line [178.36, 339.26, 637.51, 1168.60, 1993.93, 3025.43]
    line [178.36, 356.72, 713.44, 1426.88, 2853.76, 5707.52]
```

图中第一条曲线为实测吞吐量，第二条为以并发 1 为基准的理想线性扩展参考值（不是硬件性能上限）。

### 6.3 计算衍生指标

定义加速比 `S(c) = T(c) / T(1)`、扩展效率 `E(c) = S(c) / c × 100%`。

| 并发 | 加速比 | 扩展效率 | 估算 Mean E2E (ms) |
|---:|---:|---:|---:|
| 1 | 1.00× | 100.00% | 717.45 |
| 2 | 1.90× | 95.11% | 754.36 |
| 4 | 3.57× | 89.36% | 802.82 |
| 8 | 6.55× | 81.90% | 874.37 |
| 16 | 11.18× | 69.87% | 1024.46 |
| 32 | 16.96× | 53.01% | 1345.09 |

E2E 根据 `Mean TTFT + 127 × Mean TPOT` 推算，不是直接输出的 E2E 指标；扩展效率不是 GPU 利用率。

### 6.4 结论

- 并发 1→32：吞吐量提高 16.96 倍，Mean TPOT 增加约 51.4%，Mean TTFT 增至约 6.89 倍，P99 TTFT 增至约 9.69 倍。
- 并发 8 相比并发 1：吞吐量提高 6.55 倍，Mean TPOT 仅增加约 9.68%。
- 并发 16→32：吞吐量提高约 51.73%，但 Mean TPOT 增加约 24.49%，P99 TTFT 增加约 92.10%。
- 高并发能够改善批量计算效率，但扩展效率逐渐降低，延迟代价明显；并发 32 仍在增长，尚不能判定吞吐量饱和。

例如，如果仅根据本轮 P99 TTFT ≤ 300 ms、P99 TPOT ≤ 8 ms 的示例 SLO 选择配置，并发 16 是已测试组中吞吐量最高的合格组（1993.93 tok/s）。这不是生产服务长期 SLO 保证。

## 7. EXP-04：GEMV/GEMM 对照与调度行为

### 7.1 实验命令

固定 32 个请求、512 输入、16 输出、Greedy Sampling；分别采集并发 1、8、16、32 的 PyTorch Trace。每组保存独立报告，防止 `rank0.profiler_out.txt` 被下一次采集覆盖。

```bash
cd ~/vllm-lab
mkdir -p profiles/concurrency_compare
set -o pipefail
for c in 1 8 16 32; do
  vllm bench serve \
    --backend vllm --base-url http://127.0.0.1:8000 \
    --endpoint /v1/completions --model Qwen/Qwen2.5-1.5B-Instruct \
    --tokenizer "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct" \
    --dataset-name random --random-input-len 512 --random-output-len 16 \
    --random-range-ratio 0 --num-prompts 32 --num-warmups 2 \
    --max-concurrency "$c" --request-rate inf --ignore-eos \
    --temperature 0 --seed 42 --profile \
    2>&1 | tee "logs/profile_concurrency_${c}.log" || break
  cp profiles/rank0.profiler_out.txt "profiles/concurrency_compare/concurrency_${c}.txt" || break
  TRACE=$(ls -t profiles/rank0.*.pt.trace.json.gz | head -n 1)
  cp "$TRACE" "profiles/concurrency_compare/concurrency_${c}.pt.trace.json.gz" || break
done

for c in 1 8 16 32; do
  echo "========== Concurrency: $c =========="
  grep -Ei 'execute_context|gemv|gemm|cutlass|aten::mm|flash_fwd|cudaGraphLaunch|cudaEventSynchronize|Self CUDA time total' \
    "profiles/concurrency_compare/concurrency_${c}.txt"
done
```

### 7.2 实测 Kernel 数据

| 指标 | C=1 | C=8 | C=16 | C=32 |
|---|---:|---:|---:|---:|
| Self CUDA Time Total (ms) | 3098 | 845.052 | 694.912 | 605.198 |
| 可见 GEMV 累计时间 (ms) | 2259.942 | 2.070 | 1.380 | 0.690 |
| 可见 GEMV 调用次数 | 54272 | 3 | 2 | 1 |
| `aten::mm` CUDA 时间 (ms) | 341.950 | 417.428 | 415.417 | 405.532 |
| 可见 CUTLASS WMMA 时间 (ms) | 未显示 | 296.175 | 149.050 | 41.184 |
| 可见 CUTLASS WMMA 次数 | 未显示 | 6789 | 3398 | 1380 |
| 满批纯 Decode 阶段次数 | 480 | 52 | 22 | 6 |
| 满批纯 Decode CUDA 平均时间 (ms) | 4.743 | 5.136 | 5.531 | 6.330 |

**统计限制：** 表格来自已显示的 Profiler 文本条目，不是对完整 Trace 的穷举归类。`未显示` 不代表没有执行；框架算子可能与底层 Kernel 重复归因。并发 1 的部分累计时间在原报告中仅保留到秒的小数后三位，派生值为近似值。

低并发主要出现 `internal::gemvx`，高并发出现大量 `cutlass_80_wmma_tensorop_f16`，说明矩阵计算路径随负载发生明显变化。具体 Linear 层的 Kernel 选择仍需将完整 GPU Trace 与模型调用关联。

### 7.3 纯 Decode 阶段摊销成本

取 `execute_context_0(0)_generation_B(B)` 标记，计算单轮处理 B 个生成 Token 的阶段时间摊销：`cost = time / B`。

| 实际满批 B | 单轮平均 (ms) | 摊销时间 (ms/token) | 阶段吞吐估算 (tok/s) |
|---:|---:|---:|---:|
| 1 | 4.743 | 4.743 | 210.84 |
| 8 | 5.136 | 0.642 | 1557.63 |
| 16 | 5.531 | 0.346 | 2892.79 |
| 32 | 6.330 | 0.198 | 5055.29 |

并发 32 的累计 Self CUDA Time 较并发 1 减少约 80.47%；满批纯 Decode 单轮时间仅增加约 33.46%，单位 Token 摊销时间下降约 95.83%。这反映了批量处理的效率收益，而不是单用户 Token 延迟下降 95%。C=32 仅有 6 次满批纯 Decode 样本，阶段估算不代表完整 Serving 吞吐或稳定性能上限。

### 7.4 Chunked Prefill 与 Token Budget

并发 32 观察到以下真实阶段标记（表格按 Decode Token 数排列，而非声称是完整时间顺序）：

| 阶段标记 | Prefill Tokens | Decode Tokens | 总 Tokens | CUDA 时间 (ms) |
|---|---:|---:|---:|---:|
| `execute_context_4(2046)_generation_2(2)` | 2046 | 2 | 2048 | 63.746 |
| `execute_context_5(2043)_generation_5(5)` | 2043 | 5 | 2048 | 61.193 |
| `execute_context_5(2039)_generation_9(9)` | 2039 | 9 | 2048 | 61.684 |
| `execute_context_5(2035)_generation_13(13)` | 2035 | 13 | 2048 | 62.044 |
| `execute_context_5(2031)_generation_17(17)` | 2031 | 17 | 2048 | 62.451 |
| `execute_context_5(2027)_generation_21(21)` | 2027 | 21 | 2048 | 62.803 |
| `execute_context_5(2023)_generation_25(25)` | 2023 | 25 | 2048 | 63.268 |
| `execute_context_0(0)_generation_32(32)` | 0 | 32 | 32 | 6.330（6 次平均） |

多次混合批次恰好达到 2048 Tokens，强烈支持当前有效调度预算为 2048 的推断。Prefill Token 数不是 512 的整数倍，也符合分块处理的行为。具体 `max_num_batched_tokens`、`max_num_scheduled_tokens` 等配置值和调度逻辑仍需从日志/源码确认。

约 61–64 ms 的混合批次明显慢于约 6.33 ms 的满批纯 Decode，为 Prefill-Decode Interference 提供了阶段级证据。但尚不能将前一轮 TTFT/ITL 的所有增长归因于这一因素。

## 8. EXP-05：Nsight Systems 工具验证与 GEMM 微基准

### 8.1 工具与权限

```bash
command -v nsys || echo 'nsys not installed'
command -v ncu || echo 'ncu not installed'
nvidia-smi --query-gpu=name,memory.total,clocks.sm,clocks.mem --format=csv
grep -i profiling /proc/driver/nvidia/params 2>/dev/null
```

初始状态：`nsys`、`ncu` 均未在 PATH 中；GPU SM/Memory 时钟分别为 210/405 MHz（空闲时读取，不能当作满载时钟）；`RmProfilingAdminOnly: 1`。

通过 NVIDIA DevTools APT 软件源安装 `nsight-systems-cli`，未重新安装 CUDA 驱动或 PyTorch。安装后版本为 2026.6.1。复现时请按照 [NVIDIA 官方安装说明](https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html) 配置与发行版匹配的软件源和签名密钥，再执行：

```bash
apt update
apt install -y nsight-systems-cli
nsys --version
nsys status -e
```

实测 CPU 性能采样检查：`Linux Kernel Paranoid Level: 4`，`perf_event_open`、process-tree/system-wide CPU profiling 均为 Fail。关闭 CPU Sampling 和 Context Switch 采集后，CUDA API 与 Kernel Trace 仍然正常。容器 root 不保证具有宿主机硬件性能计数器权限；Nsight Compute 是否可用尚未实测。

### 8.2 微基准命令

```bash
cd ~/vllm-lab
mkdir -p profiles/nsight
nsys profile \
  --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --force-overwrite=true --output=profiles/nsight/test_matmul \
  python -c '
import torch
a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
b = torch.randn_like(a)
for _ in range(20):
    c = a @ b
torch.cuda.synchronize()
print("GPU Matmul completed")
'

nsys stats --report cuda_gpu_kern_sum profiles/nsight/test_matmul.nsys-rep
nsys stats --report cuda_api_sum profiles/nsight/test_matmul.nsys-rep
```

### 8.3 实测数据与分析

| Kernel | 调用次数 | 累计 (ms) | 平均 (μs) | 时间占比 |
|---|---:|---:|---:|---:|
| CUTLASS FP16 GEMM | 20 | 4.313324 | 215.6662 | 99.3% |
| 随机数生成 | 2 | 0.031326 | 15.663 | 0.7% |

GEMM Kernel 最小 214.879 μs、最大 217.791 μs、标准差 0.7481 μs。按 `2 × 2048^3 / 215.6662 μs` 计算，实测该形状的 GEMM 算力约 **79.66 TFLOPS**。这不是 GPU 峰值或 vLLM 实际模型 FLOPS。

| CUDA API | 次数 | 累计时间 (ms) |
|---|---:|---:|
| `cuLibraryLoadData` | 15 | 49.044821 |
| `cuKernelGetFunction` | 20 | 5.052409 |
| `cudaDeviceSynchronize` | 1 | 3.347157 |
| `cudaLaunchKernel` | 2 | 0.900457 |
| `cudaMalloc` | 6 | 0.797727 |
| `cuLaunchKernel` | 20 | 0.163991 |

`cuLaunchKernel` 平均 8.1995 μs，中位 6.0765 μs。首次库加载和 Kernel 查找占据较多 CPU API 时间，因此正式性能基准应进行充分预热。本实验用于验证工具能力，未进行独立预热、频率锁定或多轮统计，不能作为严格 GPU 峰值测试。

## 9. EXP-06：vLLM 系统级 CUDA 时间线

### 9.1 服务端采集命令

在原服务终端按 Ctrl+C 正常停止旧 vLLM，释放显存。然后重新启动：

```bash
source ~/venvs/vllm-cu130/bin/activate
cd ~/vllm-lab
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

nsys profile \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --trace-fork-before-exec=true --cuda-graph-trace=node \
  --capture-range=cudaProfilerApi --capture-range-end=repeat \
  --force-overwrite=true --output=profiles/nsight/vllm_serving \
  vllm serve "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct" \
  --served-model-name Qwen/Qwen2.5-1.5B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype float16 \
  --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching --profiler-config.profiler cuda \
  2>&1 | tee logs/nsight_server.log
```

CUDA Profiler API 控制采集范围，尽量避免将模型加载与编译混入正式推理 Trace；`cuda-graph-trace=node` 采集 Graph 内部节点。禁用 CPU 采样是针对当前容器权限的选择。

### 9.2 客户端触发采集

```bash
source ~/venvs/vllm-cu130/bin/activate
cd ~/vllm-lab
curl -i http://127.0.0.1:8000/health
# 确认 HTTP 200 后运行
vllm bench serve \
  --backend vllm --base-url http://127.0.0.1:8000 \
  --endpoint /v1/completions --model Qwen/Qwen2.5-1.5B-Instruct \
  --tokenizer "$HOME/vllm-lab/models/Qwen2.5-1.5B-Instruct" \
  --dataset-name random --random-input-len 512 --random-output-len 16 \
  --random-range-ratio 0 --num-prompts 2 --max-concurrency 1 \
  --request-rate inf --ignore-eos --seed 42 --profile \
  2>&1 | tee logs/nsight_bench.log
```

客户端日志出现 `Profiler started`、`Profiler stopped`。由于使用 repeat 采集模式，第一次检查时没有生成 `.nsys-rep`。在服务端终端 Ctrl+C 正常结束会话后，报告成功生成 `vllm_serving.1.nsys-rep`。不要使用 `kill -9` 强制退出采集进程。

```bash
cd ~/vllm-lab
for rep in profiles/nsight/vllm_serving*.nsys-rep; do
  [ -f "$rep" ] || continue
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
    "$rep" 2>&1 | tee "${rep%.nsys-rep}_stats.txt"
done
```

`nsys stats` 自动生成 `vllm_serving.1.sqlite`。若重新覆盖报告，需要同步更新旧 SQLite 导出（例如使用 `--force-export=true`），防止分析到旧数据。

### 9.3 Benchmark 交叉验证

与 EXP-02 相同的输入/输出长度和并发，未指定 Greedy Sampling。

| 指标 | PyTorch Profiler | Nsight Systems |
|---|---:|---:|
| 成功 / 失败请求 | 2 / 0 | 2 / 0 |
| Benchmark Duration | 0.28 s | 0.28 s |
| 输入 / 输出 Token | 1024 / 32 | 1024 / 32 |
| Request Throughput (req/s) | 7.18 | 7.17 |
| Output Throughput (tok/s) | 114.88 | 114.69 |
| Total Token Throughput (tok/s) | 3791.17 | 3784.87 |
| Mean TTFT (ms) | 60.31 | 59.97 |
| P99 TTFT (ms) | 68.79 | 74.39 |
| Mean TPOT (ms) | 5.19 | 5.22 |
| P99 TPOT (ms) | 5.21 | 5.23 |
| Mean ITL (ms) | 5.19 | 5.22 |
| P99 ITL (ms) | 6.29 | 5.69 |

两轮结果接近，但仅有两个请求，不能据此准确估计两种 Profiler 的开销或尾延迟分布。

### 9.4 GPU Kernel 统计

由 Nsight Systems 报告各行求和：GPU Kernel 累计时间 **200.020448 ms**、**11444 次** Kernel。下表为主要 GPU Kernel，百分比以累计 Kernel 时间为分母，区别于 PyTorch 父算子归因统计。

| Kernel | 时间 (ms) | Calls | Mean (μs) | 占比（报告值） |
|---|---:|---:|---:|---:|
| GEMV ① | 105.949170 | 2552 | 41.5161 | 53.0% |
| GEMV ② | 35.988058 | 840 | 42.8429 | 18.0% |
| CUTLASS GEMM ① | 18.309671 | 56 | 326.9584 | 9.2% |
| CUTLASS GEMM ② | 9.610240 | 56 | 171.6114 | 4.8% |
| FlashAttention Combine | 5.849030 | 840 | 6.9631 | 2.9% |
| FlashAttention SplitKV Decode | 5.657836 | 840 | 6.7355 | 2.8% |
| Ampere GEMM ① | 2.469738 | 56 | 44.1025 | 1.2% |
| Ampere GEMM ② | 2.430982 | 56 | 43.4104 | 1.2% |
| Softmax | 1.635055 | 32 | 51.0955 | 0.8% |
| FlashAttention Prefill | 1.531568 | 56 | 27.3494 | 0.8% |
| Fused RMSNorm ② | 1.505165 | 896 | 1.6799 | 0.8% |
| KV Cache Write | 1.479309 | 896 | 1.6510 | 0.7% |
| Fused SiLU | 1.370415 | 896 | 1.5295 | 0.7% |
| Fused RMSNorm ① | 1.355892 | 896 | 1.5133 | 0.7% |

两类 GEMV 合计 141.937228 ms，占累计 Kernel 时间 **70.96%**。与 EXP-02 的主要 GEMV、GEMM、FlashAttention、KV Cache Write 等对应记录高度一致；例如两类 GEMV 时间分别为 105.939/105.949 ms、35.981/35.988 ms。

GEMV 时间分布：

| 指标 (μs) | GEMV ① | GEMV ② |
|---|---:|---:|
| Mean | 41.5161 | 42.8429 |
| Median | 11.680 | 42.847 |
| Min | 8.320 | 20.992 |
| Max | 689.945 | 45.376 |
| StdDev | 77.9502 | 1.1276 |

GEMV ① 的均值显著高于中位数，可能混合了多种矩阵形状（如不同 Projection 和 LM Head），需要使用完整符号、Grid/Block 及上下文验证，不能从截断的名称唯一确定模型层。

### 9.5 CUDA API 与显式内存操作

CUDA API 累计 **121.599573 ms / 2694 次**（由报告各行求和）。

| API | Calls | 累计时间 (ms) | 平均 (μs) | API 时间占比 |
|---|---:|---:|---:|---:|
| `cudaEventSynchronize` | 32 | 70.198943 | 2193.7170 | 57.7% |
| `cudaGraphLaunch` | 88 | 22.041385 | 250.4703 | 18.1% |
| `cudaMemcpyAsync` | 136 | 15.607806 | 114.7633 | 12.8% |
| `cudaLaunchKernel` | 592 | 7.981530 | 13.4823 | 6.6% |
| `cuLaunchKernelEx` | 236 | 2.865450 | 12.1417 | 2.4% |
| `cudaEventRecordWithFlags` | 200 | 0.730607 | 3.6530 | 0.6% |
| `cudaEventQuery` | 246 | 0.555611 | 2.2586 | 0.5% |

| GPU MemOps | Calls | 累计时间 (μs) | 平均 (μs) |
|---|---:|---:|---:|
| Device-to-Device | 870 | 765.912 | 0.8804 |
| Host-to-Device | 72 | 62.176 | 0.8636 |
| Device-to-Host | 64 | 60.223 | 0.9410 |
| Memset | 56 | 35.712 | 0.6377 |
| 合计 | 1062 | 924.023 | — |

观察：CUDA Graph 已经参与执行；32 次 `cudaEventSynchronize` 与 32 次模型迭代数量吻合，但具体同步对象尚待定位。`cudaMemcpyAsync` 最大耗时为 13.911654 ms、中位 13.056 μs，单个异常调用贡献约 89.1% 的该 API 时间。

API 耗时、GPU Kernel 耗时、显式 MemOps 耗时可重叠。MemOps 仅代表显式复制或初始化，并不包含 GEMV 读权重、Attention 访问 KV Cache 等 Kernel 内访存，故不能据此排除 Memory Bound。

## 10. EXP-07：SQLite GPU 时间线与 Idle Gap 分析

### 10.1 分析方法

读取 Nsight Systems 导出的 SQLite 数据库，提取 Kernel、Memcpy、Memset 的起止时间，排序并合并重叠区间，避免多 Stream 并行造成重复计时。

```text
观察窗口 = 最后一个 GPU 活动的结束时间 - 第一个 GPU 活动的开始时间
活动时间 = 所有 GPU 活动区间的并集长度
活动间隙 = 观察窗口 - 活动时间
活动覆盖率 = 活动时间 / 观察窗口
```

此处的 Idle Gap 指采集范围内没有记录到 GPU 活动的区间，不保证物理 GPU 完全空闲；Active Ratio 不等于 SM、Tensor Core 或 DRAM 利用率。

### 10.2 自动分析脚本

以下为原实验脚本的等价整理版本，可复制至 `scripts/analyze_nsys.py`，并用原实验的 SQLite 文件运行。支持通过命令行传入其他报告路径。

```python
import sqlite3
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else
            'profiles/nsight/vllm_serving.1.sqlite')
conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
tables = {r[0] for r in conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table'")}

events = []
for table in ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY',
              'CUPTI_ACTIVITY_KIND_MEMSET'):
    if table not in tables:
        continue
    rows = conn.execute(f'SELECT start,end FROM "{table}" WHERE end>start').fetchall()
    events.extend(rows)
    print(f'{table}: {len(rows)} events')
if not events:
    raise SystemExit('No GPU events found')

merged = []
for start, end in sorted(events):
    if not merged or start > merged[-1][1]:
        merged.append([start, end])
    else:
        merged[-1][1] = max(merged[-1][1], end)
span = merged[-1][1] - merged[0][0]
active = sum(e-s for s,e in merged)
idle = span-active
gaps = [merged[i+1][0]-merged[i][1] for i in range(len(merged)-1)]

print('\n========== GPU Timeline ==========')
print(f'GPU activity span: {span/1e6:.3f} ms')
print(f'GPU active time:   {active/1e6:.3f} ms')
print(f'GPU idle gaps:     {idle/1e6:.3f} ms')
print(f'GPU active ratio:  {100*active/span:.2f}%')
print(f'\nTotal gaps: {len(gaps)}')
for threshold in (1,5,10,50,100,1000):
    selected = [g for g in gaps if g >= threshold*1000]
    print(f'>= {threshold:4d} us: count={len(selected):5d}, time={sum(selected)/1e6:.3f} ms')
for i,gap in enumerate(sorted(gaps, reverse=True)[:10],1):
    print(f'{i:2d}: {gap/1000:.3f} us')
conn.close()
```

```bash
cd ~/vllm-lab
python scripts/analyze_nsys.py | tee logs/nsight_timeline_analysis.log
```

### 10.3 实测数据

| 事件类型 | 数量 |
|---|---:|
| GPU Kernel | 11444 |
| Memcpy | 1006 |
| Memset | 56 |
| 总 GPU 事件 | 12506 |
| GPU 活动间隙 | 12392 |

| 时间指标 | 实测 |
|---|---:|
| GPU Activity Span | 235.107 ms |
| GPU Active Time | 200.914 ms |
| GPU Idle Gaps | 34.193 ms |
| GPU Active Ratio | 85.46% |
| Gap Ratio | 14.54% |

```mermaid
pie showData
    title GPU Activity Window (ms)
    "Recorded activity" : 200.914
    "Activity gaps" : 34.193
```

GPU 活动覆盖时间略低于累计 Kernel + MemOps 时间（约 200.944 ms），符合存在重叠活动区间的情况。

| 间隙阈值（累计，非互斥） | 数量 | 累计耗时 (ms) |
|---|---:|---:|
| ≥1 μs | 270 | 33.147 |
| ≥5 μs | 71 | 32.793 |
| ≥10 μs | 47 | 32.629 |
| ≥50 μs | 44 | 32.552 |
| ≥100 μs | 40 | 32.258 |
| ≥1000 μs | 2 | 20.524 |

推导：小于 1 μs 的间隙有 12122 个，占间隙数量约 97.82%，但仅耗时约 1.046 ms；≥100 μs 的 40 个间隙却贡献约 94.34% 的间隙时间。最长两个间隙约占 60.02%。优化研究应优先定位长间隙，而非仅减少微小 Kernel 间隔。

| Top Gap | Duration (μs) |
|---:|---:|
| 1 | 17868.236 |
| 2 | 2656.006 |
| 3 | 964.534 |
| 4 | 949.206 |
| 5 | 762.777 |
| 6 | 746.969 |
| 7 | 659.321 |
| 8 | 575.002 |
| 9 | 505.659 |
| 10 | 471.964 |

### 10.4 CUDA API 与 GPU Idle Gap 关联

以下为原 `scripts/analyze_idle_gap.py` 的等价整理版本。对前五个最大间隙查询重叠的 CUDA API 及前后最近的 GPU Kernel。注意，最近的 Kernel 不一定就是间隙边缘的活动，因为边缘也可能是 Memcpy 或 Memset。

```python
import sqlite3
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else
            'profiles/nsight/vllm_serving.1.sqlite')
conn = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
events = []
for table in ('CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY',
              'CUPTI_ACTIVITY_KIND_MEMSET'):
    events.extend(conn.execute(f'SELECT start,end FROM {table} WHERE end>start'))
merged = []
for start,end in sorted(events):
    if not merged or start > merged[-1][1]:
        merged.append([start,end])
    else:
        merged[-1][1] = max(merged[-1][1],end)
gaps = sorted([(merged[i+1][0]-merged[i][1], merged[i][1], merged[i+1][0])
               for i in range(len(merged)-1)], reverse=True)

api_sql = '''
SELECT s.value,r.end-r.start,MIN(r.end,?)-MAX(r.start,?) AS overlap
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id
WHERE r.start < ? AND r.end > ? ORDER BY overlap DESC LIMIT 10
'''
for rank,(duration,start,end) in enumerate(gaps[:5],1):
    print(f'\nGap {rank}: {duration/1e6:.3f} ms')
    print(f'Start: {start/1e6:.6f} ms; End: {end/1e6:.6f} ms')
    for name,dur,overlap in conn.execute(api_sql,(end,start,end,start)):
        print(f'{name}: duration={dur/1000:.3f} us; overlap={overlap/1000:.3f} us')
    for label,condition,ordering,t in (
        ('Previous GPU Kernel','k.end <= ?','k.end DESC',start),
        ('Next GPU Kernel','k.start >= ?','k.start ASC',end),
    ):
        row = conn.execute(f'''SELECT s.value,k.end-k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
        WHERE {condition} ORDER BY {ordering} LIMIT 1''',(t,)).fetchone()
        print(label, ':', row if row else 'None')
conn.close()
```

```bash
python scripts/analyze_idle_gap.py | tee logs/nsight_idle_gap_analysis.log
```

### 10.5 实测长间隙定位

| Gap | Start (ms) | End (ms) | Duration (ms) | 前一个 Kernel | 后一个 Kernel |
|---:|---:|---:|---:|---|---|
| 1 | 410.214313 | 428.082549 | 17.868236 | `_post_update_kernel` | `_apply_write_kernel` |
| 2 | 305.153260 | 307.809266 | 2.656006 | `_compute_slot_mappings_kernel` | Embedding + RMSNorm |
| 3 | 300.362109 | 301.326643 | 0.964534 | `_apply_write_kernel` | `_apply_write_kernel` |
| 4 | 431.399924 | 432.349130 | 0.949206 | `_compute_slot_mappings_kernel` | Embedding + RMSNorm |
| 5 | 299.596548 | 300.359325 | 0.762777 | 未查询到 Kernel | `_apply_write_kernel` |

Gap 1 的主要重叠 API：

| API | 完整调用时间 (μs) | Gap 内重叠时间 (μs) |
|---|---:|---:|
| `cudaEventSynchronize` | 4932.599 | 55.937 |
| `cudaMemcpyAsync` | 42.070 | 35.307 |
| `cudaEventQuery` | 14.440 | 14.440 |
| `cudaStreamIsCapturing` | 4.397 | 4.397 |
| `cudaEventRecordWithFlags` | 4.348 | 4.348 |

此前怀疑 13.912 ms 的 `cudaMemcpyAsync` 异常值直接造成最大 GPU 间隙，但重叠查询不支持这一假设。该长 API 调用未出现在最大间隙的重叠结果中。后续需单独定位该异常值的时间位置。

Gap 2 与 Gap 4 都位于 Slot Mapping 与 Embedding + RMSNorm 之间。`cudaGraphLaunch` 与间隙分别重叠 154.910 μs、71.707 μs，远小于对应间隙长度。因此不能将整个间隙归因于 Graph Launch API；也可能涉及 CPU 执行、Stream 依赖、排队或采集影响。

### 10.6 请求边界假设验证

本轮两个串行请求各生成 16 个 Token。若最大间隙位于两个请求之间，预计间隙前后各有 16 次 `_post_update_kernel` 和 1 次 `_prepare_prefill_inputs_kernel`。

执行以下 SQL 验证：

```bash
cd ~/vllm-lab
python - <<'PY'
import sqlite3
conn = sqlite3.connect('profiles/nsight/vllm_serving.1.sqlite')
gap_start, gap_end = 410214313, 428082549
sql = '''
SELECT s.value,
       SUM(CASE WHEN k.end <= ? THEN 1 ELSE 0 END),
       SUM(CASE WHEN k.start >= ? THEN 1 ELSE 0 END),
       COUNT(*)
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON k.demangledName = s.id
WHERE s.value LIKE '%_post_update_kernel%'
   OR s.value LIKE '%_prepare_prefill_inputs_kernel%'
GROUP BY s.value
'''
print('Kernel | Before Gap | After Gap | Total')
for row in conn.execute(sql,(gap_start,gap_end)):
    print(*row,sep=' | ')
conn.close()
PY
```

> 上面的纳秒时间戳只适用于本次原始 SQLite 文件。重新采集时需用新间隙的实际起止时间替换。

实测输出：

```text
Kernel | Before Gap | After Gap | Total
_post_update_kernel | 16 | 16 | 32
_prepare_prefill_inputs_kernel | 1 | 1 | 2
```

与两个串行请求的计算迭代次数完全吻合，强烈支持最大间隙位于两个请求的 GPU 执行边界。

```mermaid
flowchart LR
    A[Request 1: Prefill 512 Tokens] --> B[15 Decode iterations]
    B --> C[17.868 ms activity gap]
    C --> D[Request 2: Prefill 512 Tokens]
    D --> E[15 Decode iterations]
```

但目前没有完整请求级 CPU 时间线，因此无法拆分客户端请求切换、HTTP 响应、Tokenizer、IPC、Scheduler 等各环节的贡献。这不是证明 vLLM Scheduler 存在 17.868 ms 的可消除瓶颈。

### 10.7 重新划定统计窗口

从同一份 Trace 中排除该请求间隙，重新计算覆盖率：

| 指标 | 原始观测 | 排除请求间隙后（计算值） |
|---|---:|---:|
| 观察时间 | 235.107 ms | 217.239 ms |
| GPU 活动时间 | 200.914 ms | 200.914 ms |
| GPU 活动间隙 | 34.193 ms | 16.325 ms |
| GPU 活动覆盖率 | 85.46% | 92.49% |

**92.49% 是改变统计范围后的派生指标，不是优化后重新测量的性能结果。**

## 11. 阶段性研究结论与限制

| 研究问题 | 当前证据 / 结论 | 状态 |
|---|---|---|
| Decode 是否为主要阶段 | 2 请求、512→16 的 Torch Profiler 中阶段时间约 71.46% | 已观察，仅限工作负载 |
| GEMV 是否为主要热点 | Nsight Kernel 累计时间中两组 GEMV 约占 70.96% | 已验证 |
| Continuous Batching 收益 | C=1→32 吞吐量提高 16.96× | 已验证 |
| GEMV→GEMM 路径变化 | 高并发报告显示大量 WMMA TensorOp Kernel | 已观察，逐层归因待做 |
| 2048 Token Budget | 多个混合批次合计 2048 Tokens | 已观察，配置待核实 |
| Prefill-Decode Interference | 混合批次约 61–64 ms，纯 Decode 满批约 6.33 ms | 已观察 |
| CUDA Graph | Nsight 捕获 88 次 Graph Launch | 已验证存在，收益待对照 |
| GPU 活动覆盖率 | 85.46%，排除请求间隙后计算为 92.49% | 已统计 |
| 最大活动间隙 | 17.868 ms，请求边界计数吻合 | 边界得到强支持，CPU 原因待拆分 |
| Memory Bound | GEMV 热点、低算术强度、批量收益支持该假设 | 缺少 DRAM/Cache 计数器证据 |
| SM/Tensor Core 利用率 | 尚未获得硬件性能计数器 | 未测 |
| CPU Scheduler 性能 | 缺少完整的前端/Engine Core 时间线 | 待分析 |

实验仅使用单模型、单 GPU、合成随机 Token、固定输入输出长度，未进行多轮重复和置信区间统计。部分 P99 数据样本很少。原始权重、依赖完整版本、服务端最终配置及硬件时钟均需补充记录。不能将实验结果直接外推至更大模型、长上下文、多 GPU 或生产请求分布。

## 12. 后续研究路线（尚未执行）

### 12.1 Scheduler 与 GPU Model Runner 源码

下一阶段直接从当前安装的 vLLM 0.33.0 源码切入，避免主分支版本差异。

```bash
source ~/venvs/vllm-cu130/bin/activate
VLLM_ROOT=$(python -c 'import vllm; from pathlib import Path; print(Path(vllm.__file__).parent)')
echo "$VLLM_ROOT"

grep -Rn --include='*.py' -E \
  'def (_post_update_kernel|_apply_write_kernel|_compute_slot_mappings_kernel|_prepare_prefill_inputs_kernel)' \
  "$VLLM_ROOT"

grep -Rn --include='*.py' -E \
  '(_post_update_kernel|_apply_write_kernel|_compute_slot_mappings_kernel|_prepare_prefill_inputs_kernel)\[' \
  "$VLLM_ROOT"

find "$VLLM_ROOT/v1/worker" -name '*runner*.py'
grep -nE 'def schedule|token_budget|num_scheduled_tokens|num_computed_tokens' \
  "$VLLM_ROOT/v1/core/sched/scheduler.py"
```

源码调用链研究目标：API Server → AsyncLLM → Engine Core → Scheduler → KV Cache Manager → GPU Model Runner → Model Forward → Triton/CUDA Kernel → Sampling/Post Update → Response。

### 12.2 计划中的控制变量实验

| 实验 | 控制变量 | 观察指标 |
|---|---|---|
| Token Budget | `--max-num-batched-tokens`：1024/2048/4096/8192 | 吞吐量、TTFT、TPOT、P99 ITL |
| Prefill 长度 | 输入 128/512/1024/2048，固定其他参数 | 首 Token 延迟与 Attention/GEMM 时间 |
| Decode 长度 | 输出 16/64/128/256/512 | TPOT、KV Cache 随序列增长的行为 |
| CUDA Graph | 默认配置与禁用 Graph 的配置 | API 调用数、GPU Gap、吞吐、延迟 |
| GEMV 微基准 | 依据真实 Linear 形状改变 Batch Size | Kernel 类型、带宽、算术强度 |
| Nsight Compute | 先检查计数器权限 | DRAM、L2、SM、Warp Stall、Occupancy |
| Roofline | 实测可持续带宽与计算性能 | 判断访存或计算瓶颈 |

CUDA Graph 对照应尽量保持编译策略一致；若使用 `--enforce-eager`，需明确它可能同时改变编译行为，不能把全部性能差异归因于 Graph。Token Budget 实验每组重启服务后应确认其他有效配置一致，并多轮重复。Nsight Compute 权限不足时，不修改云平台宿主机驱动，改用允许性能计数器访问的 GPU 环境。

## 13. 参考资料

- [vLLM GitHub](https://github.com/vllm-project/vllm)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [Qwen2.5-1.5B-Instruct 模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Qwen 模型配置](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/config.json)
- [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)
- [NVIDIA Nsight Systems 文档](https://docs.nvidia.com/nsight-systems/)
- [NVIDIA Nsight Compute 文档](https://docs.nvidia.com/nsight-compute/)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [Triton](https://triton-lang.org/)
- [Perfetto](https://ui.perfetto.dev/)

---

**Current milestone:** vLLM Serving Benchmark → GPU Kernel Profiling → System Timeline → Request Boundary Analysis completed. Next: source-level execution analysis and controlled optimization experiments.


## 14. 本地复核与 Perfetto 分析

### 14.1 数据来源与实验范围

- 历史背景：已回顾《复现与剖析vLLM》和《AI Infra技术栈解析》。前者中的 MTT S4000 / MUSA 环境探索与本目录的 NVIDIA CUDA 实验分开记录。
- `logs/server.log` 明确记录 vLLM 0.33.0、FP16、TP=1、`max_model_len=4096`、`gpu_memory_utilization=0.85`、关闭 Prefix Cache、开启 Chunked Prefill、`max_num_batched_tokens=2048`、`max_num_seqs=256`，使用 CUDA Graph 和 Inductor 编译路径。
- Trace 元数据报告 CUDA Runtime 13.0、CUDA Driver API 13.2、Compute Capability 8.9、80 SM。这里的 Driver API 版本不等于 NVIDIA 驱动包版本；最终 PyTorch 精确版本仍缺少可核验记录。
- 本地模型目录包含 `model.safetensors`、配置和 tokenizer；分析阶段没有加载模型或访问远程服务器。
- Serving 扩展实验为 **128 请求，512 输入 / 128 输出**；基线为 **32 请求、并发4**；Profiler 对照为 **32 请求，512输入 / 16输出**。Nsight 为 **2请求、并发1、512输入 / 16输出**。不同实验的吞吐量和总时长不能直接混为同一组对照。

### 14.2 从 JSON 重新提取的性能数据

| 并发上限 | 请求数 | 输出 tok/s | Mean TTFT ms | P99 TTFT ms | Mean TPOT ms | 重建 Mean E2E ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 178.36 | 48.16 | 58.94 | 5.27 | 716.83 |
| 2 | 128 | 339.26 | 62.21 | 76.52 | 5.45 | 753.93 |
| 4 | 128 | 637.51 | 94.16 | 110.06 | 5.58 | 802.45 |
| 8 | 128 | 1168.60 | 140.31 | 187.90 | 5.78 | 874.98 |
| 16 | 128 | 1993.93 | 210.39 | 297.42 | 6.41 | 1024.33 |
| 32 | 128 | 3025.43 | 331.63 | 571.36 | 7.98 | 1344.76 |

原始精度的导出表为 [benchmarks.csv](analysis/benchmarks.csv)。E2E 使用 `Mean TTFT + 127 × Mean TPOT` 重建，旧章节的近似数来自舍入后的指标，此处保留原始精度后再统一四舍五入。6 组扩展实验全部完成 128 请求且失败数为 0；基线为 626.55 tok/s。并发32相对并发1吞吐提升约16.96倍，扩展效率约53.0%；同时首Token延迟和每Token延迟升高。单轮合成负载不能确定生产部署的最佳并发。

### 14.3 Perfetto 对照与统计口径

UI 实际导入 `profiles/concurrency_compare/concurrency_32.pt.trace.json.gz`，展开 GPU 的 stream 7 / stream 13，查询 `slice` 和 `stats`。随后对四份原始压缩 Trace 使用相同的 [Perfetto SQL](analysis/perfetto_queries.sql) 运行官方 Trace Processor，输出保存在 `analysis/*.perfetto.txt`。

| 并发 | kernel 次数 | kernel 累计 ms | GPU 阶段标记数 | 满批纯 Decode 次数 | 满批 Decode 平均 ms | 重叠事件导入告警 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 194464 | 3096.172 | 512 | 480 | 4.743492 | 896 |
| 8 | 28641 | 844.459 | 72 | 52 | 5.136077 | 218 |
| 16 | 16374 | 694.422 | 40 | 22 | 5.530642 | 170 |
| 32 | 9849 | 604.735 | 25 | 6 | 6.329867 | 86 |

统计仅使用 `category='kernel'` 的完整事件。GPU 阶段统计仅使用 `gpu_user_annotation`，避免将 CPU 同名标记重复计数。四组 kernel 次数和累计时间均与独立读取原始 JSON 的结果一致（时间差小于 0.001 ms）。跨 stream 的累计时间允许重叠，不等于墙钟时间或 SM 利用率。满批 Decode 样本数随并发变化，不能用全 Trace 总时长直接除以请求数替代 TPOT。

Perfetto 报告的错误均为 `slice_spill_overlapping_complete_event`，并发32为86条；没有查询到其他非零 error/data_loss 类型。该提示涉及重叠完整事件的导入，不能据此保证所有层级、流关联或父子嵌套均完整；本次只对已交叉核对的 kernel 数量、时长和 GPU 标记作结论。

### 14.4 Perfetto UI 真实截图与观察

以下图片均直接截取自 Perfetto UI v59.1；仅调整了时间线缩放、面板布局及截图范围，未重绘事件、坐标或查询结果。保留 Perfetto 标识、Trace 文件名、查询语句和查询结果供核对。

![Perfetto UI：选中的 GPU Decode 标记及原始详情](figures/perfetto/perfetto_ui_decode.jpg)

[查看 Decode 详情截图原图](figures/perfetto/perfetto_ui_decode.jpg)

截图中选中的事件为 `execute_context_0(0)_generation_32(32)`，类别 `gpu_user_annotation`，轨道 `stream 7`，SQL ID 为 `slice[26185]`，该次耗时 **5.692959 ms**。这是一个具体事件的耗时；六次满批 Decode 的平均值 **6.329867 ms** 见下面的真实 SQL 查询结果。

![Perfetto UI：GPU Kernel 热点查询界面](figures/perfetto/perfetto_ui_kernels.jpg)

[查看 Kernel 查询截图原图](figures/perfetto/perfetto_ui_kernels.jpg) · [完整 Kernel 符号与数据](analysis/perfetto_c32_kernels.csv)

| Kernel 路径（符号简写） | 次数 | 累计 ms | 占比 |
|---|---:|---:|---:|
| CUTLASS TensorOp GEMM (256×128) | 464 | 276.917 | 45.79% |
| Ampere FP16 GEMM (256×128) | 280 | 131.157 | 21.69% |
| Ampere FP16 GEMM (256×64) | 336 | 37.205 | 6.15% |
| Triton fused SiLU + multiply | 700 | 33.167 | 5.48% |
| FlashAttention split-KV | 280 | 27.304 | 4.51% |
| CUTLASS WMMA GEMM (16×16) | 453 | 19.837 | 3.28% |
| Ampere FP16 GEMM (128×128) | 196 | 19.418 | 3.21% |
| CUTLASS WMMA GEMM (32×32) | 924 | 19.269 | 3.19% |


并发32中，CUTLASS TensorOp GEMM 的一组 kernel 累计276.917 ms（464次），Ampere FP16 GEMM一组累计131.157 ms（280次），分别占604.735 ms kernel累计时间约45.79%和21.69%。这些是 kernel 符号识别的路径，不代表已测得 Tensor Core 使用率。

![Perfetto UI：GPU 阶段标记查询界面](figures/perfetto/perfetto_ui_phases.jpg)

[查看阶段查询截图原图](figures/perfetto/perfetto_ui_phases.jpg) · [全部 GPU 标记统计](analysis/perfetto_c32_phases.csv)

| GPU 阶段标记 | 次数 | 平均 ms |
|---|---:|---:|
| `execute_context_1(512)_generation_0(0)` | 1 | 26.333560 |
| `execute_context_1(512)_generation_1(1)` | 1 | 29.322603 |
| `execute_context_4(2046)_generation_2(2)` | 1 | 63.746432 |
| `execute_context_5(2023)_generation_25(25)` | 1 | 63.268018 |
| `execute_context_0(0)_generation_32(32)` | 6 | 6.329867 |


并发32中，`execute_context_0(0)_generation_32(32)` 有6次，平均6.329867 ms。混合阶段 `execute_context_4(2046)_generation_2(2)` 为63.746 ms；`2046+2=2048`，其他可见混合阶段亦符合2048有效调度预算。结合服务日志，支持 Chunked Prefill 与 Decode 共批执行的解释。客户端 TTFT 含输入处理和等待，不能当作这些 GPU 标记的耗时。

### 14.5 Nsight 活动并集与 Perfetto 输入

从 `profiles/nsight/vllm_serving.1.sqlite` 以只读模式合并 Kernel、Memcpy、Memset 区间，重算结果：

| 指标 | 本地重算 |
|---|---:|
| Kernel / Memcpy / Memset | 11444 / 1006 / 56 |
| GPU活动窗口 | 235.106719 ms |
| 活动区间并集 | 200.913847 ms |
| 无记录活动间隙合计 | 34.192872 ms |
| 活动覆盖率 | 85.456446% |
| 最大间隙 | 17.868236 ms |

完整派生统计为 [nsight.json](analysis/nsight.json)。GEMV热点支持进一步调查访存开销，但不能替代 DRAM/Cache 硬件计数器；最大间隙的相关 CUDA API 也不能仅凭时间邻接认定为原因。

脚本同时导出 `analysis/nsight_perfetto.json`：保留 GPU stream、CUDA Runtime、correlationId，以及由区间并集计算的前10个 Gap标记。这是从 SQLite 转换的 Perfetto 输入，**不是本节界面截图的数据来源**，不包含 Nsight 原始报告中的全部 CPU调度、NVTX或调用栈信息。可通过 Perfetto 的 Open trace file 打开继续检查；原始 `.nsys-rep` 应使用 Nsight Systems。

### 14.6 本地复现分析

在项目根目录运行（Python 标准库即可；不需要 GPU）：

```powershell
python analysis/analyze_lab.py --root . --out analysis
```

按照 [Perfetto 官方说明](https://perfetto.dev/docs/analysis/trace-processor) 获取 Windows Trace Processor 后，将可执行文件路径传入：

```powershell
python analysis/run_perfetto.py --root . --out analysis --binary C:\tools\trace_processor_shell.exe --sql analysis/perfetto_queries.sql
```

单独在 Perfetto UI 中复查：打开原始 `.pt.trace.json.gz` → Query(SQL) → 分别执行SQL文件里的语句 → Timeline 展开 `VLLM::EngineCore 0` 的GPU stream。SQL中的 `dur` 单位为ns，原始 Chrome JSON的 `dur` 单位为µs；Nsight SQLite 的时间戳单位为ns。本次工具版本为v59.1，下载程序已按官方清单验证SHA256。

新增文件：`analysis/analyze_lab.py`、`analysis/run_perfetto.py`、`analysis/perfetto_queries.sql`、JSON/CSV/Perfetto文本结果、原始数据SHA256清单，以及 `figures/perfetto/` 四张 Perfetto UI 真实截图。原始日志、基准、Trace和模型未修改；原先位于上级目录的 README 保留。


截图来源记录：[perfetto_ui_captures.json](analysis/perfetto_ui_captures.json)。CSV/SQL保留用于复核数据，图片本身来自浏览器对真实 Perfetto 页面的截图。
