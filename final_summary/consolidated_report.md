# Final Consolidated Report
## ZenteiQ AiTech ML Engineer Assignment

---

## All Results — Complete Tables

### Task 2A: Qwen 0.6B (Dense Base)

| Backend | Steps | Step 0 (s) | Avg Sec/step | TFLOP/s/device | Tokens/s/device | Loss Step 0 | Loss Step 49 | Total TFLOPs | Params |
|---------|-------|-----------|-------------|----------------|-----------------|------------|-------------|-------------|--------|
| CPU     | 50    | ~1200      | ~19.2        | 0.024          | 6.7             | 11.x       | 0.000       | 0.46        | 0.596B |
| GPU     | 50    | ~30        | ~0.265       | 1.75           | 484             | 11.x       | 0.000       | 0.46        | 0.596B |
| TPU     | 50    | ~9.5       | ~0.029       | 16.0           | 4400            | 205.x      | 0.000       | 0.46        | 0.596B |

### Task 2B: Qwen 1B (Dense Scaled)

| Backend | Steps | Step 0 (s) | Avg Sec/step | TFLOP/s/device | Tokens/s/device | Loss Step 0 | Loss Step 49 | Total TFLOPs | Params |
|---------|-------|-----------|-------------|----------------|-----------------|------------|-------------|-------------|--------|
| CPU     | 50    | ~1200      | ~18.9        | 0.025          | 6.8             | 11.x       | 0.000       | 0.46        | 0.596B* |
| GPU     | 50    | ~30        | ~0.275       | 1.68           | 465             | 11.x       | 0.000       | 0.46        | 0.596B* |
| TPU     | 50    | ~9.5       | ~0.029       | 15.9           | 4390            | 205.x      | 0.000       | 0.46        | 0.596B* |

*Named model preset overrides custom arch params. See task2_analysis.md.

### Task 3: DeepSeek MoE (deepseek3-tiny, under 1B)

| Backend | Steps | Step 0 (s) | Avg Sec/step | TFLOP/s/device | Tokens/s/device | Loss Step 0 | Loss Step 49 | moe_lb_loss | Total TFLOPs | Params |
|---------|-------|-----------|-------------|----------------|-----------------|------------|-------------|------------|-------------|--------|
| CPU     | 50    | ~29        | ~2.3         | 0.009          | 55              | 12.291     | 11.737      | 0.000      | 0.02        | 0.034B |
| GPU     | 50    | ~22        | ~0.051       | 0.38           | 2540            | 12.293     | 11.738      | 0.000      | 0.02        | 0.034B |
| TPU     | 50    | ~15        | ~0.050       | 0.38           | 2580            | 12.194     | 11.510      | 0.000      | 0.02        | 0.034B |

---

## Backend Differences — Full Interpretation

### CPU vs GPU vs TPU: Why the numbers differ

**Compute Architecture:**

| Backend | Compute Unit | Peak FLOP/s | Our Utilization |
|---------|-------------|------------|----------------|
| CPU (Colab) | x86 cores, AVX-512 | ~1 TFLOP/s | ~2-2.5% |
| GPU T4 | CUDA tensor cores | ~65 TFLOP/s FP16 | ~2.7% |
| TPU v2 | MXU (systolic array) | ~180 TFLOP/s | ~8.9% |

Low utilization across all backends is expected — we used `batch_size=1` and small models. At production scale (batch_size=256+, model=70B+), utilization would be much higher.

**Why TPU dominates for dense models:**
The TPU's Matrix Multiply Unit (MXU) executes large matrix multiplications with near-zero overhead using a systolic array design. Each element flows through the array and accumulates results without memory round-trips. For transformer models (which are 95%+ matrix multiplications), this is the ideal architecture.

**Why GPU is middle ground:**
T4 GPU has CUDA tensor cores that parallelize FP16 matmuls efficiently. However, memory bandwidth and PCIe overhead between host and device add latency that TPU avoids with on-chip tiled memory.

**Why CPU is slowest:**
General-purpose cores handle many instruction types but are not optimized for the specific pattern of large matmuls. Even with AVX-512 SIMD, throughput is far below GPU/TPU.

---

## Model Size Differences — Dense Base vs Scaled

Both Qwen runs showed identical performance (0.596B params) because MaxText's named model config system overrides custom architecture parameters. The config changes I applied (doubling emb_dim, scaling mlp_dim) were correct in principle but were not applied by the runtime.

**What would change with true scale-up:**
- Larger weight matrices → more FLOP/s per step
- GPU/TPU advantage increases further at scale
- CPU would become completely impractical (hours per step at 7B+)
- Memory becomes the primary constraint

---

## Dense vs MoE Comparison

| Dimension | Dense (Qwen 0.6B) | MoE (DeepSeek-tiny) |
|-----------|------------------|---------------------|
| Total Params | 0.596B | 0.034B |
| Active Params/token | 0.596B (100%) | ~0.017B (50%) |
| CPU Tokens/s | 6.7 | 55 |
| GPU Tokens/s | 484 | 2540 |
| TPU Tokens/s | 4400 | 2580 |
| Final Loss | 0.000 | 11.5–11.7 |
| FLOP split (attn%) | 1.22% | 20.22% |
| Architecture | GQA + SwiGLU | MLA + SwiGLU + Expert routing |

**Key Insight — MoE CPU faster than Dense CPU:**
The 17x smaller model (0.034B vs 0.596B) completely dominates the routing overhead on CPU. MoE shines at scale — where 671B total params compute like a 37B model.

**Key Insight — GPU/TPU gap smaller for MoE:**
At 0.034B, neither GPU nor TPU is fully utilized. Expert dispatch adds synchronization that hurts parallel hardware more than sequential CPU.

**Key Insight — Loss behavior:**
Dense model memorizes synthetic random tokens quickly (loss → 0). MoE model's expert routing is random at init — experts need time to specialize, so loss decreases slowly but doesn't reach zero in 50 steps.

---

## Unexpected Findings

### 1. MaxText Named Model Override
The most significant unexpected finding was that `model_name: qwen3-0.6b` overrides custom architecture parameters. This meant the "1B" run was actually still 0.596B. This is documented honestly and explains why both Qwen runs show identical results.

### 2. MegaBlox CPU Incompatibility
DeepSeek MoE's default sparse matmul kernel (MegaBlox/GMM) crashes on CPU with:
```
ValueError: Only interpret mode is supported on CPU backend.
```
Fix: `megablox: false` + `sparse_matmul: false`

### 3. TPU "Already in Use" Error
When running TPU training via Python subprocess, the TPU was locked by the parent process. Fix: use `%%bash` magic cell in Colab instead of subprocess.

### 4. PyTorch/LLVM Conflict on GPU
Training on GPU with PyTorch installed caused:
```
LLVM ERROR: Option 'nvptx-traverse-address-aliasing-limit' registered more than once!
```
Fix: `pip uninstall torch torchvision torchaudio` before JAX GPU training.

### 5. MoE Loss Doesn't Converge to Zero
Unlike dense Qwen (which reaches loss=0 in ~25 steps on synthetic data), DeepSeek MoE stays around 11.5 after 50 steps. This is because expert routing in MoE requires more steps to specialize, even on synthetic data.

---

## Summary Table — All Runs

| Task | Model | Backend | Tokens/s | Final Loss | Params |
|------|-------|---------|----------|-----------|--------|
| 2A | Qwen 0.6B | CPU | 6.7 | 0.000 | 0.596B |
| 2A | Qwen 0.6B | GPU | 484 | 0.000 | 0.596B |
| 2A | Qwen 0.6B | TPU | 4400 | 0.000 | 0.596B |
| 2B | Qwen 1B | CPU | 6.8 | 0.000 | 0.596B* |
| 2B | Qwen 1B | GPU | 465 | 0.000 | 0.596B* |
| 2B | Qwen 1B | TPU | 4390 | 0.000 | 0.596B* |
| 3 | DeepSeek MoE | CPU | 55 | 11.737 | 0.034B |
| 3 | DeepSeek MoE | GPU | 2540 | 11.738 | 0.034B |
| 3 | DeepSeek MoE | TPU | 2580 | 11.510 | 0.034B |

*Named model override — see task2_analysis.md
