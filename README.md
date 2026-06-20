# ZenteiQ AI-Tech ML Engineer Assignment
## High-Performance LLM Scaling via MaxText (CPU / GPU / TPU)

[![JAX Version](https://img.shields.io/badge/JAX-0.10.2-blue.svg)](https://github.com/google/jax)
[![Python Version](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Google_Colab_(Free_Tier)-orange.svg)](https://colab.research.google.com)
[![Framework](https://img.shields.io/badge/Framework-MaxText_(AI--Hypercomputer)-darkred.svg)](https://github.com/AI-Hypercomputer/maxtext)

This repository contains the complete implementation, benchmarking artifacts, and analytical reports for the **ZenteiQ ML Engineer Assignment**. The project evaluates scalability characteristics, TFLOP/s efficiency bounds, and step-latency distributions across dense (`Qwen`) and sparse Mixture-of-Experts (`DeepSeek MoE`) architectures across diverse hardware runtimes.

---

## 📂 Repository Architecture

The physical tree structure is systematically isolated into task-specific evaluation boundaries, mapping configuration matrices cleanly to raw execution dumps:
```

zenteiq-maxtext-assignment/
├── final_summary/
│   └── consolidated_report.md        # Cross-hardware scalability synthesis
├── task1_data_formats/
│   └── task1_data_formats_notes.md  # Comprehensive data serialization analysis
├── task2_dense_qwen/
│   ├── configs/                      # Functional YAML configurations (0.6B/1B)
│   │   ├── qwen_06b_cpu.yml
│   │   ├── qwen_06b_gpu.yml
│   │   ├── qwen_06b_tpu.yml
│   │   ├── qwen_1b_cpu.yml
│   │   ├── qwen_1b_gpu.yml
│   │   └── qwen_1b_tpu.yml
│   ├── logs/                         # Raw standard out telemetry traces
│   │   ├── qwen_06b_cpu_log.txt
│   │   ├── qwen_06b_gpu_log.txt
│   │   ├── qwen_06b_tpu_log.txt
│   │   ├── qwen_1b_cpu_log.txt
│   │   ├── qwen_1b_gpu_log.txt
│   │   └── qwen_1b_tpu_log.txt
│   └── task2_analysis.md             # Model parameter scaling interpretation
├── task3_moe_deepseek/
│   ├── configs/                      # Sparse architecture hyperparameter maps
│   │   ├── deepseek_moe_cpu.yml
│   │   ├── deepseek_moe_gpu.yml
│   │   └── deepseek_moe_tpu.yml
│   ├── logs/                         # Top-k routing and training metrics
│   │   ├── deepseek_moe_cpu_log.txt
│   │   ├── deepseek_moe_gpu_log.txt
│   │   └── deepseek_moe_tpu_log.txt
│   └── task3_analysis.md             # MoE gate balancing & efficiency insights
└── README.md                         # Project Master Manifest

```
---

## 📊 Performance Benchmarks & Empirical Tracking

### 1. Task 1 — Core Data Engineering Serialization
Investigates downstream data serialization patterns (Grain vs. SeqIO, tf.data optimization vectors, and deterministic global shuffling mechanics under multi-host contexts).
* **Documentation Matrix:** [`task1_data_formats/task1_data_formats_notes.md`](task1_data_formats/task1_data_formats_notes.md)

---

### 2. Task 2 — Dense Architectural Scaling (Qwen)
Empirical evaluation tracking scaling laws on synthetic token pipelines. Highlights compute bounds (TFLOP/s) when transitioning scaling factors across standard execution layers.

#### Architecture Variant A: Qwen 0.6B (Baseline Initialization)
* **Active Structural Parameters:** 596M Floating Point Weight Configurations

| Hardware Backend | Target Steps | Mean Latency (Sec/step) | Hardware TFLOP/s / Device | Effective Tokens/s / Device | Boundary Loss (Step 0) | Terminal Loss (Step 49) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CPU** | 50 | ~19.200 | 0.024 | 6.7 | 11.x | 0.000 |
| **GPU** | 50 | ~0.265 | 1.750 | 484.0 | 11.x | 0.000 |
| **TPU** | 50 | ~0.029 | 16.000 | 4400.0 | 205.x | 0.000 |

#### Architecture Variant B: Qwen 1B (Scaled Target Profiling)
* **Active Structural Parameters:** Scale evaluations tracking memory-overhead bottlenecks.

| Hardware Backend | Target Steps | Mean Latency (Sec/step) | Hardware TFLOP/s / Device | Effective Tokens/s / Device | Boundary Loss (Step 0) | Terminal Loss (Step 49) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CPU** | 50 | ~18.900 | 0.025 | 6.8 | 11.x | 0.000 |
| **GPU** | 50 | ~0.275 | 1.680 | 465.0 | 11.x | 0.000 |
| **TPU** | 50 | ~0.029 | 15.900 | 4390.0 | 205.x | 0.000 |
```

[Throughput Comparative Scaling Baseline: CPU Normalized at 1.0x]
CPU  ██ 1.0x
GPU  █████████████████████████████████████ 72.0x
TPU  ████████████████████████████████████████████████████████████ 660.0x

```
* **Analytical Breakdown:** [`task2_dense_qwen/task2_analysis.md`](task2_dense_qwen/task2_analysis.md)

---

### 3. Task 3 — Conditional Sparse Execution (DeepSeek MoE)
Evaluates dynamic top-k load balancing across active expert pathways, contrasting sparse communication primitives with classic dense operations.
* **Target Architecture Variant:** `deepseek3-tiny` (Scaled parameter footprint < 1B; Active Parameters: 34M)

| Hardware Backend | Target Steps | Mean Latency (Sec/step) | Hardware TFLOP/s / Device | Effective Tokens/s / Device | Boundary Loss (Step 0) | Terminal Loss (Step 49) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **CPU** | 50 | ~2.300 | 0.009 | 55.0 | 12.291 | 11.737 |
| **GPU** | 50 | ~0.051 | 0.380 | 2540.0 | 12.293 | 11.738 |
| **TPU** | 50 | ~0.050 | 0.380 | 2580.0 | 12.194 | 11.510 |

* **Analytical Breakdown:** [`task3_moe_deepseek/task3_analysis.md`](task3_moe_deepseek/task3_analysis.md)

---

## 🛠️ Verification & Quickstart Execution

To cleanly replicate these environments within independent runtime nodes without encountering cluster-specific dependency conflicts, provision dependencies and run the execution script using the following sequence:

```bash
# 1. Environment Package Initialization
pip install --upgrade aqtp tiktoken drjax
pip install -e .

# 2. Replicate Task Execution Pipeline (Example: Qwen 0.6B on CPU)
PYTHONPATH=src python src/maxtext/trainers/pre_train/train.py \
  task2_dense_qwen/configs/qwen_06b_cpu.yml \
  steps=50 \
  base_output_directory="/content/workspace/metrics_cpu" \
  run_name="qwen_cpu_run"
```

## 📝 Synthesis Report
For a complete comparative breakdown detailing pipeline hardware scaling metrics, optimization recommendations, and performance bottlenecks, review the master file at:
👉 **[`final_summary/consolidated_report.md`](https://www.google.com/search?q=final_summary/consolidated_report.md)**
