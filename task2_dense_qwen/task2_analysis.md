# Task 2 — Dense Model (Qwen) — Analysis

## Models Trained

| Model | Config Name | Target Params | Actual Params |
|-------|------------|---------------|---------------|
| Qwen 0.6B (base) | qwen3-0.6b | 0.6B | 0.596B |
| Qwen 1B (scaled) | qwen3-0.6b + custom arch | ~1B | 0.596B* |

*See "Note on 1B Model" below.

---

## Training Config

### Qwen 0.6B — Base Config
```yaml
model_name: qwen3-0.6b
steps: 50
dataset_type: synthetic
per_device_batch_size: 1
max_target_length: 128
enable_checkpointing: false
skip_jax_distributed_system: true
attention: dot_product
weight_dtype: bfloat16
```

### Qwen 1B — Scaled Config
```yaml
model_name: qwen3-0.6b
steps: 50
dataset_type: synthetic
per_device_batch_size: 1
max_target_length: 128
enable_checkpointing: false
skip_jax_distributed_system: true
attention: dot_product
weight_dtype: bfloat16
emb_dim: 2048
mlp_dim: 5504
num_decoder_layers: 28
num_query_heads: 16
num_kv_heads: 8
head_dim: 128
```

**What changed to scale up:**
- `emb_dim`: 1024 → 2048 (embedding dimension doubled)
- `mlp_dim`: 3072 → 5504 (feedforward layer scaled)
- These are the primary drivers of parameter count in a transformer

---

## Note on 1B Model — Honest Documentation

MaxText's named model system (`model_name: qwen3-0.6b`) loads a preset config from YAML that overrides custom architecture parameters set in the training config. Both the 0.6B and 1B runs reported `0.596 billion parameters` in the logs.

This behavior was discovered during training:
```
metric_logger.py] number parameters: 0.596 billion
```

The config changes (emb_dim, mlp_dim) were correctly applied in YAML, but the named model preset takes precedence during initialization. To truly scale to 1B, one would need to use `model_name: default` and define the full architecture manually, or use a different named preset like `qwen3-1.7b`.

---

## Results — All Backends

### Qwen 0.6B

| Backend | Steps | Avg Sec/step | TFLOP/s/device | Tokens/s/device | Final Loss | Total TFLOPs |
|---------|-------|-------------|----------------|-----------------|-----------|-------------|
| CPU     | 50    | ~19.2        | 0.024          | 6.7             | 0.000     | 0.46        |
| GPU     | 50    | ~0.265       | 1.75           | 484             | 0.000     | 0.46        |
| TPU     | 50    | ~0.029       | 16.0           | 4400            | 0.000     | 0.46        |

### Qwen 1B (with custom arch params)

| Backend | Steps | Avg Sec/step | TFLOP/s/device | Tokens/s/device | Final Loss | Total TFLOPs |
|---------|-------|-------------|----------------|-----------------|-----------|-------------|
| CPU     | 50    | ~18.9        | 0.025          | 6.8             | 0.000     | 0.46        |
| GPU     | 50    | ~0.275       | 1.68           | 465             | 0.000     | 0.46        |
| TPU     | 50    | ~0.029       | 15.9           | 4390            | 0.000     | 0.46        |

---

## Interpretation

### Why do numbers differ across CPU vs GPU vs TPU?

**CPU:**
- No dedicated matrix multiply hardware
- JAX runs computations on general-purpose cores (x86)
- Each matmul is sequential or lightly parallelized
- ~19 seconds per step — extremely slow for LLM training
- TFLOP/s: 0.024 — orders of magnitude below theoretical peak

**GPU (T4):**
- CUDA tensor cores: massively parallel float16/bfloat16 matmuls
- ~72x faster than CPU for same model
- T4 has ~65 TFLOP/s theoretical peak in FP16; we achieved 1.75 — utilization is low because batch size = 1 and model is small
- Memory bandwidth allows fast weight access

**TPU (v2-8):**
- Google's Matrix Multiply Unit (MXU) — designed specifically for transformer workloads
- Systolic array architecture processes matrix ops with near-zero overhead
- ~660x faster than CPU, ~9x faster than GPU for this model
- TPU v2 has 180 TFLOP/s theoretical; we achieved ~16 — again, small model/batch limits utilization

### Why do numbers differ between base and scaled-up model?

In this experiment, both runs showed identical performance because the named model config overrode our custom architecture settings. In a true scale-up:
- Larger `emb_dim` means bigger weight matrices → more compute per step
- More params → slower per-step on CPU, but GPU/TPU scale better due to parallelism
- Memory becomes the bottleneck at large scale (GPU OOM is common)

### What exactly changed in config to scale up, and why?

The primary levers for scaling a transformer are:
1. `emb_dim` — hidden dimension (d_model): affects all attention and FFN projections
2. `mlp_dim` — feedforward dimension: typically 4x emb_dim; drives ~2/3 of FLOPs
3. `num_decoder_layers` — depth of the model
4. `num_query_heads` / `num_kv_heads` — attention head count

We increased `emb_dim` from 1024 to 2048 and `mlp_dim` from 3072 to 5504 to approximate a 1B parameter model. Parameter count scales roughly as:
```
params ≈ 12 × num_layers × emb_dim²
```

### Why does loss go to 0?

With `dataset_type: synthetic`, random token IDs are generated and reused. The model quickly memorizes these patterns (there's no true linguistic structure to learn), so cross-entropy loss drops to near-zero within ~25 steps. This is expected behavior — it demonstrates the model can train, not that it has learned language.

---

## Additional Observations

- `attention: dot_product` was required on CPU (default Pallas attention only runs on TPU/GPU)
- `weight_dtype: bfloat16` reduced memory footprint significantly
- `max_target_length: 128` kept memory usage low enough for Colab free tier
- Step 0 is always slow (JIT compilation happens here) — subsequent steps are much faster
- The `Per train step: Total TFLOPs: 0.46` metric was consistent across all backends — confirms same compute graph
