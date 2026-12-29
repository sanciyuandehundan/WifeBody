# 02. Multi-Arch CUDA Kernels & True VRAM Compression (`Qwen4-35B-A3B`)

> **Target Hardware**: Multi-architecture CUDA (`sm_86`, `sm_89`, `sm_120` + PTX fallback, dynamic SM count detection). Reference local verification ledger below uses NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SM, `16,376 MiB` GDDR6X, `672 GB/s`).  
> **Formula Parity**: Every operator matches the official `Qwen4-35B-A3B` tensor architecture and Golden Reference suite within `1e-4`–`5e-4`.

---

## 1. Exact 41-Layer Mathematical Operator Specification

### 1.1 Hyper-Connections (`HC-4`) & Final `hyper_connection_mixer`

Qwen4 maintains 4 parallel residual streams `res_hc: [T, 4, 2048]` (flattened `8192`):
1. **Pre-Block Mixing (`qwen4_hc_pre_mix_f16`)** (before every Attention/GDN and MoE block):
   - Grouped RMSNorm (`eps = 1e-6`) across all 4 streams using offline-folded `1 + w` `hc_norm` weights -> `xn [4, 2048]`.
   - Fused projection `[8192 -> 260]`: `lo_raw [256] = (W_down @ xn) / 4.0`, `inject [4] = (W_inject @ xn) / 4.0`.
   - Low-rank gated mean mix (no inter-stream `H_res` matrix):
     $$\text{lo} = \text{SiLU}(\text{lo\_raw}), \quad \text{gate} = W_{\text{up}} \cdot \text{lo} \in \mathbb{R}^{4 \times 2048}, \quad \text{mixed} = \frac{1}{4} \sum_{c=0}^{3} \text{xn}[c] \odot \sigma(\text{gate}[c])$$
   - `mixed` feeds directly into Attention / GDN / MoE (no second RMSNorm after mixing).
2. **Post-Block Scatter (`qwen4_hc_combine_steer_f16`)**:
   - Scatters `block_out [2048]` back into all 4 streams:
     $$\text{res\_hc}[c] \leftarrow \text{res\_hc}[c] + \text{block\_out} \cdot \bigl(2.0 \cdot \sigma(\text{inject}[c])\bigr)$$
   - On MoE blocks in `L12..=L28`, fuses the live 16D emotion vector in registers (`block_out += delta_l`) prior to scatter.
3. **Final Mixer (`model.language_model.hyper_connection_mixer`)**:
   - Applies the same gated mean reduction to Layer 39's `res_hc [4, 2048]` -> `[2048]` directly into `lm_head`.

### 1.2 Layer-1 20.5B PLE & 9-Step Dilated Causal Conv State

- **Lookup**: 2-gram and 3-gram only (no 1-gram), `16 heads x 128 dim = 2048` (`Q8_0`: **`2,176 B = 2.125 KiB`/token**).
- **Hashing**: Exact `uint64` XOR-multiply `mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1])`, `row = mixed_n % vocab[h] + offset[h]`. Any predecessor equal to `ple_eos_token_id (248044)` or sequence start truncates earlier context; image placeholders hash with `image_token_id (248056)`.
- **GPU Fusion Chain (before Layer 1)**:
  1. `key = ple.key_proj(emb) [8192]`, `value = ple.value_proj(emb) [2048]`.
  2. 4-stream Grouped RMSNorm (`norm_key`, `norm_query`, pre-folded `1+w`).
  3. Per-stream dot product + signed square-root sigmoid gate:
     $$s_c = \frac{k_c \cdot q_c}{\sqrt{2048}}, \quad g_c = \sigma\!\Bigl(\text{sign}(s_c)\sqrt{\max(|s_c|, 10^{-6})}\Bigr)$$
  4. `gated[c] = value * g_c` -> `norm_conv` -> depthwise dilated causal conv `conv1d(kernel=4, dilation=3)` across 8192 channels (requires `(4-1)*3 = 9` steps x 8192 FP32 = **`288 KiB`/context** recurrent state).
  5. Three-term residual: **`res_hc = res_hc + gated + SiLU(conv_out)`**.

### 1.3 30-Layer GatedDeltaNet (`sigmoid(z)` + `1/sqrt(128)` + `h_k = h_v >> 1`)

- Parameters: `k_heads=16, d_k=128, v_heads=32, d_v=128, conv_k=4`, FP32 recurrent state, native HF layout `h_k = h_v >> 1`.
- Decode kernel (`qwen4_deltanet_step_f32state`): depthwise `conv1d(k=4)` ring buffer (`96 KiB`/layer) + `SiLU` + `L2-Norm(q, k)`; decay `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`:
  $$S_t = e^{g_t} S_{t-1} + \beta_t \cdot k_t \otimes (v_t - e^{g_t} S_{t-1}^T k_t), \qquad o_t = \frac{1}{\sqrt{128}} S_t^T q_t$$
- Output norm uses **unshifted** `linear_attn.norm.weight` multiplied by **`sigmoid(z)`** (never `silu(z)`), followed by `out_proj`.
- Prefill kernel (`qwen4_deltanet_chunkwise_prefill`, chunk = 64): WY decomposition on Tensor Cores (`max_abs_diff <= 2e-4` vs. step decode).

### 1.4 10-Layer QSA Top-2048 Sparse Attention & Exact FP16 Paged KV

- `q_proj` outputs interleaved `[Q_h (256) | gate_h (256)] x 16`. `Q` and `K` apply pre-folded `q_norm`/`k_norm` then interleaved M-RoPE (first 64 dims, `mrope_section=[11,11,10]`, `theta=1e7`). Attention output multiplies `sigmoid(gate_h)` before `o_proj`.
- **QSA Indexer (No Hardcoded 256 Window / 64 Sink)**: Every 4 contiguous tokens average raw `k_idx [1, 128]` -> `index_k_norm` -> M-RoPE at block's first position -> `pooled_k`. Raw `k_idx` is discarded once a 4-token block closes (retaining only 0..3 tail vectors, saving `~630 MiB` at 144K). ReLU score:
  $$\text{score}(b) = \frac{1}{\sqrt{128}}\sum_{h=0}^{3}\text{ReLU}(q_h \cdot \text{pooled\_k}_b)$$
  Retains exact Top-512 full 4-token blocks (`2048` tokens) plus the partial tail (`L % 4`, 0..3) for FlashAttention-2 over **unquantized FP16 Paged KV** (`PAGE_TOKENS = 16`, `20.625 KiB`/token including `pooled_k`).

### 1.5 Masked Top-8 MoE, Gated Shared Expert & Lossless Stochastic `blk.40` MTP

- **Gated Shared Expert**: Shared expert output is gated by `sigmoid(W_shexp_gate * x)` before summing with Masked Top-8 routed experts.
- **Lossless Stochastic `blk.40` MTP (Enabled in Daily Mode; Disabled in Game Mode)**:
  - Consumes the 4-stream `res_hc [4, 2048]` **prior** to `hyper_connection_mixer`: `hnorm` concatenated with 4x broadcast `enorm(embed(tok))` -> `eh_proj [4096 -> 2048]` -> full Layer 41 (HC-4 + QSA + 11th KV/Indexer + Gated Shared Expert + Masked Top-8) -> `mtp.hyper_connection_mixer` -> shared `lm_head`.
  - **Lossless Stochastic Speculative Rejection Sampling (`temperature > 0`)**: Verifies draft tokens against exact target sampling probabilities so stochastic decoding matches standard single-step sampling distributions losslessly (never forcing greedy-only MTP).
  - **Pending-Replay Rollback**: During `M = 2/3` verification, 30L GDN `S`/`conv1d` and Layer-1 PLE 9-step dilated conv states stay anchored at the last committed step; candidate updates buffer in lightweight scratch and commit strictly for accepted count `k_acc in {1, 2, 3}`.

---

## 2. Register-Fused Compression Kernels (`HuffQ4` & `HuffQ5MagSign`)

- **`HuffQ4` (`L4–L33`, ~3.17–3.75 bpp)**: Package-Merge bounded 7-bit canonical Huffman + 128B SMEM LUT branchless decode + `uint4` streaming reads.
- **`HuffQ5MagSign` (`L0–L3`, `L34–L40`, ~4.26–4.45 bpp)**: 7-bit Huffman stream for 4-bit magnitude `|q| in [0..15]` + parallel 32-bit sign stream consumed only when `|q| != 0` (`val = sign ? -mag : mag`), fused directly into `fma.rn.f32` with FP16 group-128 scales—zero intermediate FP16 materialized in global VRAM.
- **GPU Batch Unpack & Fixed-Width Fused MoE (`FixedQ4` / `BitplaneQ5`)**: `qwen4_unpack_huff_to_fixed_batch` unpacks VRAM-resident Huffman slabs on-GPU into fixed-width `FixedQ4`/`BitplaneQ5` layouts consumed by `qwen4_fixed_moe_fused_ws` and the `M = 2` union-dedup `qwen4_fixed_moe_fused_m2_union_ws` kernel (retired Marlin W4/W5 kernels are permanently removed).

---

## 3. Local Desktop Runtime VRAM Headroom Contract & RTX 4070 Ti SUPER (`16,376 MiB`) Ledger

Unlike dedicated cloud training GPUs (which saturate 100% of VRAM and power), desktop `WifeBody` runs continuously alongside Windows compositing and 3A games. `VramPoolSizing` and `dynamic_game_reserve_bytes()` in [vram_guard.rs](../../crates/wife-infer/src/vram_guard.rs) derive exact VMM pool sizes dynamically from `W4mHeader` geometry and live Windows DXGI `(budget, current_usage)` telemetry—reserving at least **`1 GiB` free VRAM in Daily mode** (`<= 15 GiB` resident on a 16 GiB GPU) and at least **`8 GiB` free VRAM in Game mode** (`<= 8 GiB` resident on a 16 GiB GPU) while maximizing retained experts and per-layer/per-task mass inside that ceiling. `embed_tokens` stays 100% in Pinned Host RAM (`0 MiB` VRAM), Zero-Copy Prefix Branching eliminates duplicate auxiliary KV pools, and `wife-ui` offloads WebView2 compositing to the hardware iGPU via `--use-adapter-luid`.

### 3.1 Daily Mode (144K Context, `blk.40` MTP Enabled)

| Allocation | Specification | Measured / Budgeted |
|---|---|---:|
| 40L Dense / GDN / QSA / Shared / HC-4 / Router / `final_mixer` / PLE proj | `Q6K` + `FP16` norms/routers | `1,440 MiB` |
| `lm_head` (`398 MiB`) + `blk.40` MTP Dense (`42 MiB`) + MTP Masked Experts (~112e) | Full 41st layer (`HuffQ5MagSign`) | `620 MiB` |
| Pure-Japanese 40L Union Expert Pool (100% VRAM resident) | ~4,040 experts (`HuffQ4` / `HuffQ5MagSign`) | `5,220 MiB` |
| Exact FP16 Paged KV (11L incl. MTP: 131,072 main + 4,096 branch tail) + `pooled_k` | Zero-copy shared prefix, full-group raw `k_idx` dropped | `2,995 MiB` |
| Recurrent State (main + transient branch: `63.09 MiB x 2`) | 30L GDN FP32 + conv1d + L1 PLE 9-step conv | `126 MiB` |
| Runtime Multi-LoRA (`ActiveLoraSlots[4]`) + 16D `.w4cv` | Permanent VRAM resident | `85 MiB` |
| 27L Qwen4 ViT + Spatial Merger (resident) | `Q6K` + FP16 LayerNorm | `350 MiB` |
| CUDA Context + `cuBLASLt` + Scratch + CUDA Graphs (`M=1,2,3`) | Real WDDM driver overhead included | `700 MiB` |
| **Total Daily Mode Footprint** | Contract: `>= 1 GiB` desktop headroom (target `<= 13.0 GiB`) | **`11,536 MiB` (`11.27 GiB`)** |

### 3.2 Game Coexistence Mode (40K Context, `blk.40` MTP Auto-Disabled)

Disabling `blk.40` MTP in Game mode avoids doubling per-layer cold-expert PCIe miss unions while freeing `~320 MiB` VRAM immediately.

| Allocation | Specification | Measured / Budgeted |
|---|---|---:|
| 40L Dense / GDN / QSA / Shared / HC-4 / Router / `final_mixer` / PLE proj | `Q6K` resident | `1,440 MiB` |
| `lm_head` (`blk.40` MTP disabled: `0 MiB`) | `Q6K` resident | `398 MiB` |
| Exact FP16 Paged KV (10L, 32,768 main + 2,048 branch tail) + `pooled_k` | Zero-copy shared prefix | `702 MiB` |
| Recurrent State (main resident; idle branch paged to Pinned RAM) | `63.09 MiB x 1` | `63 MiB` |
| Runtime Multi-LoRA (`ActiveLoraSlots[4]`) + 16D `.w4cv` | Permanent VRAM resident | `85 MiB` |
| Static Hot Expert Core + Fixed-Slot GPU LRU Cache | ~1,400 hot experts | `1,810 MiB` |
| 27L Qwen4 ViT | Offloaded to Pinned RAM (`0 MiB`; 15 ms temporary DMA on demand) | `0 MiB` |
| CUDA Context + `cuBLASLt` + Scratch + DMA Buffers + Graph | Real WDDM driver overhead included | `550 MiB` |
| **Total Game Mode Footprint** | Contract: `>= 8 GiB` game headroom (target `<= 5,500 MiB`, `>= 10 GiB` free) | **`5,048 MiB` (`4.93 GiB`)** |

---

## 4. Windows WDDM `cuMem` VMM (~80 ms Physical Switch & `>32K` KV Spill)

- Expert pools, Paged KV physical pages, and temporary ViT workspaces allocate via CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap` / `cuMemUnmap` / `cuMemRelease` at 2 MiB granularity in [vmm.rs](../../crates/wife-infer/src/vmm.rs)) so releasing VRAM in Daily -> Game mode immediately returns physical memory to Windows WDDM / DXGI (never trapped in `cudaFree` driver caches).
- **Zero-Amnesia `>32K` Spill**: If active context exceeds 32,768 tokens (`GAME_MAX_ACTIVE_TOKENS`) on entering Game mode, pages above 32K spill rapidly to Pinned RAM (`KvOverflowSpill`) before `cuMemRelease` completes (~80 ms measured switch on RTX 4070 Ti SUPER), while `episodic_bridge` archives asynchronously in the background before any Epoch Bump discards spilled pages.
