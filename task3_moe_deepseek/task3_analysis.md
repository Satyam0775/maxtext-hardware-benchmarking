# Task 3 — MoE Model (DeepSeek) — Analysis

## Model Choice

**Model:** `deepseek3-tiny` (MaxText built-in)

The full DeepSeek-V3 model has 671B total parameters with 256 experts. Running it on Colab is not feasible. I used `deepseek3-tiny` which is MaxText's smallest DeepSeek config — it satisfies the under-1B requirement.

**Why `deepseek3-tiny`?**
- It is a valid named model in MaxText (confirmed from error message listing all valid model names)
- It uses the DeepSeek MoE architecture (DEEPSEEK decoder block, MLA attention)
- Its small size (0.034B) fits on all three backends including CPU
- The MoE structure (16 experts, top-8 routing) is preserved — demonstrating the architecture, not just the scale

---

## Model Architecture

```
model_name: deepseek3-tiny
decoder_block: DEEPSEEK
attention_type: mla (Multi-head Latent Attention)
num_decoder_layers: 61
emb_dim: 64
num_experts: 16
num_experts_per_tok: 8
first_num_dense_layers: 3
shared_experts: 1
Total Parameters: 0.034 billion ✅ (Under 1B)
```

---

## Training Config

```yaml
model_name: deepseek3-tiny
steps: 50
dataset_type: synthetic
base_output_directory: /tmp/deepseek_moe_[backend]
run_name: deepseek_moe_[backend]
per_device_batch_size: 1
max_target_length: 128
enable_checkpointing: false
skip_jax_distributed_system: true
attention: dot_product
weight_dtype: bfloat16
megablox: false
sparse_matmul: false
```

**Key MoE-specific flags:**
- `megablox: false` — MegaBlox is a GPU/TPU-specific sparse matmul kernel; CPU does not support it. Setting false enables fallback to standard matmul.
- `sparse_matmul: false` — Similarly disables sparse ops that are not CPU-compatible.

---

## MoE Concepts Explained

### Expert Count vs Active Parameters

| Concept | Value | Meaning |
|---------|-------|---------|
| `num_experts` | 16 | Total expert FFN networks in each MoE layer |
| `num_experts_per_tok` | 8 | How many experts are activated per token (top-K routing) |
| Active param ratio | 8/16 = 50% | Only half the experts compute on any given token |
| `first_num_dense_layers` | 3 | First 3 layers are dense (no MoE) |
| `shared_experts` | 1 | 1 expert always active regardless of routing |

### How Top-K Routing Works
1. Each token passes through a router (small linear layer)
2. Router outputs a score for each of 16 experts
3. Top-8 experts by score are selected
4. Token is processed by those 8 experts
5. Results are weighted and summed
6. Only 8/16 expert weights are used → compute = 50% of total params

This is DeepSeek's key innovation: 671B total params but only ~37B active per token in the full model.

---

## Results — All Backends

| Backend | Steps | Avg Sec/step | TFLOP/s/device | Tokens/s/device | Loss (Step 0) | Loss (Step 49) | moe_lb_loss | Total TFLOPs |
|---------|-------|-------------|----------------|-----------------|---------------|----------------|------------|-------------|
| CPU     | 50    | ~2.3         | 0.009          | 55              | 12.291        | 11.737         | 0.000      | 0.02        |
| GPU     | 50    | ~0.051       | 0.38           | 2540            | 12.293        | 11.738         | 0.000      | 0.02        |
| TPU     | 50    | ~0.050       | 0.38           | 2580            | 12.194        | 11.510         | 0.000      | 0.02        |

---

## Comparison: MoE (DeepSeek-tiny) vs Dense (Qwen 0.6B)

| Model | Type | Params | CPU Tok/s | GPU Tok/s | TPU Tok/s | Final Loss |
|-------|------|--------|-----------|-----------|-----------|-----------|
| Qwen 0.6B | Dense | 0.596B | 6.7 | 484 | 4400 | 0.000 |
| DeepSeek-tiny | MoE | 0.034B | 55 | 2540 | 2580 | 11.5–11.7 |

---

## Interpretation

### Why does MoE CPU perform better than Dense CPU?

Despite MoE having routing overhead, deepseek3-tiny (0.034B) is 17x smaller than Qwen 0.6B (0.596B). The weight matrices are tiny — each matmul is much cheaper. The speed advantage comes purely from model size, not architecture efficiency on CPU.

### Why is GPU/TPU gap smaller for MoE than Dense?

For Qwen 0.6B on TPU: ~4400 tokens/s (660x faster than CPU)
For DeepSeek-tiny on TPU: ~2580 tokens/s (only ~47x faster than CPU)

This is because:
1. The tiny model (0.034B) under-utilizes both GPU and TPU
2. Expert dispatch (routing) adds synchronization overhead that hurts GPU/TPU more than CPU
3. At 0.034B, the model fits in L1/L2 cache — CPU memory hierarchy advantage

In a real large MoE (e.g., 671B total, 37B active), GPU/TPU would dramatically outperform CPU because the weight matrices are large enough to fully utilize the hardware.

### Why doesn't MoE loss go to 0 like Dense?

Dense Qwen: loss → 0.000 within ~25 steps  
DeepSeek MoE: loss stays around 11.5–11.7 after 50 steps

Reasons:
1. **Expert routing is random at initialization** — experts need more steps to specialize
2. **MLA attention** (Multi-head Latent Attention) is more complex than standard GQA — more parameters to converge
3. **61 decoder layers** — gradient flow through deep networks requires more steps
4. **Synthetic data**: MoE models don't memorize synthetic data as easily as dense models because the routing distributes tokens across experts randomly

### FLOP Split Difference

Dense Qwen: `98.78% learnable weight flops, 1.22% attention flops`
DeepSeek MoE: `79.78% learnable weight flops, 20.22% attention flops`

MLA attention in DeepSeek uses a different projection structure (kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim) that adds more attention-side compute compared to standard GQA.

### What Config Changes Brought the Model Under 1B

The `deepseek3-tiny` preset in MaxText is pre-configured with:
- `emb_dim: 64` (vs 7168 in full DeepSeek-V3)
- `num_experts: 16` (vs 256 in full model)
- Small MLP dimensions throughout

I additionally set:
- `megablox: false` — required for CPU compatibility
- `sparse_matmul: false` — required for CPU compatibility

These two flags were the key to making the MoE model run on CPU at all.

---

## Additional Observations

- `moe_lb_loss: 0.000` throughout — load balancing loss is zero because `load_balance_loss_weight: 0.0` in config. In real training, a small load balance loss encourages equal utilization of all experts.
- MLA attention (`attention_type: mla`) is DeepSeek's compressed KV cache mechanism — it reduces memory by projecting KV to a lower-rank space
- The `routed_score_func: sigmoid` (vs softmax) is a DeepSeek-specific routing choice that allows experts to be selected independently rather than competitively
