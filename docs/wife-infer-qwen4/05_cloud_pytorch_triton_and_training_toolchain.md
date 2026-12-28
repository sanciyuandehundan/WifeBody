# 05. Cloud PyTorch/Triton Toolchain & Mask-Aware Training Specification

> **Cloud Hardware**: Dedicated server GPU — NVIDIA RTX PRO 6000 Blackwell Server Edition (**`95 GiB` VRAM**, `sm_120`, `600W` physical `power.limit`) + persistent `/mnt/work` disk.  
> **Code Location**: `WifeBrain/tools/qwen4_engine/` (stateless reusable engineering library—never store version-specific corpora, character cards, prompts, or masks here).  
> **Core Laws**: (1) Native Triton kernels replace fragile C++ `causal_conv1d` builds on `sm_120` with zero slow fallback; (2) enforce `sigmoid` GDN forward + backward parity; (3) enforce physical `GpuPowerLock` across all dedicated cloud compute phases without static VRAM safety pads or pre-enabled `gradient_checkpointing`; (4) train `.w4lora` **Mask-Aware** so adapters directly absorb pruning residuals.

---

## 1. Blackwell `sm_120` Triton Fused Kernels (`setup_cloud_kernels.py`)

- **Persistent Kernel Cache**: `export TRITON_CACHE_DIR=/mnt/work/kernel_cache/triton` eliminates cross-boot recompilation (`< 30 s` startup).
- **Native Triton `conv1d(k=4) + silu` (`triton_causal_conv1d_k4.py`)**: Dedicated forward + backward `torch.autograd.Function` tailored to Qwen4's `kernel_size=4, width=8192`, saturating `sm_120` bandwidth with zero C++ ABI issues.
- **GatedDeltaNet `sigmoid` Enforcement (`triton_rmsnorm_sigmoid_gate.py`)**: Runs `fla.ops.gated_delta_rule.chunk_gated_delta_rule` and strictly enforces `activation="sigmoid"` (never `silu`), falling back to our own fused Triton kernel whenever upstream `fla` lacks `sigmoid`.
- **Fused Grouped MoE & HC Kernels**: `triton_grouped_moe.py` and `triton_hc_fused.py` eliminate Python per-expert loops and CPU-GPU syncs on hot paths.
- **QSA Sparse Attention**: Locks `torch.nn.attention.sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)` to support QSA's non-contiguous 2D boolean sparse masks cleanly.
- **Mandatory Startup Parity Gate (`assert_fused_kernels_active()`)**: Runs a 5-second check against eager FP32 before burning GPU time: verifies zero slow reference fallback, forward `max_abs_diff <= 5e-4`, and backward gradients (`dQ/dK/dV/dW/dg/dbeta`) `max_abs_diff <= 2e-3`.
- **Physical Power Saturation (`power_lock.py`)**: Queries real `nvidia-smi` `power.limit` (600W on B6000) and enforces steady-state saturation across SFT, DPO, Stage gates, Ridge, calibration, cvec, and distillation with zero starvation exemptions.

---

## 2. `.w4m` v2 Packer & Golden Reference Exporter

### 2.1 `pack_w4m.py`
- Streams official BF16 `Qwen4-35B-A3B` (or approved open-weight purity variants) directly on `/mnt/work`.
- Enforces all 4 offline normalizations from [01_w4m_format_and_task_masks.md](01_w4m_format_and_task_masks.md): Gemma `1+w` folding (excluding `linear_attn.norm.weight`), native HF GDN `h_k = h_v >> 1`, exact `uint64` PLE hash tables, and 4096B aligned slabs with 64B `ExpertSlabHeader`, 16B `uint4` guards, and `layer_max_slab_bytes[41]`.
- Supports `--codec marlin` (uncompressed 4/5-bit reference) and `--codec huff` (production `HuffQ5MagSign` on `L0–3`/`L34–40` + `HuffQ4` on `L4–33`, optional `imatrix` scale optimization).
- Built-in self-check: 0-bit per-slab round-trip verification, `header_blake3` + `slab_crc32`, and live probe parity (`e2e_logits_cos >= 0.992`, `JS_div <= 0.02 nats` vs. BF16).

### 2.2 `export_golden_refs.py` (~20 MB Permanent Unit-Test Suite)
Exports official reference tensors for `crates/wife-infer` parity testing:
- `golden_l0_gdn.safetensors` (Decode + 64-token Prefill)
- `golden_l1_ple.safetensors` (EOS truncation, image placeholder `248056`, 12-step dilated conv continuity)
- `golden_l3_qsa.safetensors` (short `< 2048` + long `> 2048` Top-512 blocks + `L % 4` tail + `[Q|gate]`)
- `golden_blk40_mtp.safetensors` (4-stream wide residual input + draft verification)
- `golden_vit_27l.safetensors` (real `768x512` screenshot -> 27L ViT + Spatial Merger)
- `golden_e2e_16tok.safetensors` (40L end-to-end 16-token logits and Top-10 probabilities)

---

## 3. 41-Layer Per-Task Mask Calibration (`calibrate_masks.py`)

- Consumes pure-Japanese (`her_lang = ja`) companion probes and `(ja, his_lang)` auxiliary probes rendered strictly through the active round's frozen `wife-render.exe`, covering the **full adult companion spectrum (`S0–S4`, `L0–L3`, daily, sleep ASMR, `audio_intimate`, `spatial_intimate`, explicit `aroused`/lust, climax, and warm aftercare)**.
- Computes energy-weighted importance `Score(l, e) = sum_t p(e | x_t) * ||out_e(x_t)||_2` and normalized `expert_mass(l, e)` across all 41 layers (including `blk.40` MTP).
- Uses adaptive per-layer binary search (`K_l in [16..144]`, never uniform flat pruning) to meet target energy retention (`speech_ja >= 99.5%`, `aux >= 99.0%`) verified by `KL(P_256e || P_masked)` without starving edge layers (`L0..L3`, `L34..L40`) or auxiliary tasks (`calculator`, `listen`, `profile`, `subtitle`).

---

## 4. Mask-Aware Differential-LR Training & Control Vectors (`train_w4lora.py`, `extract_cvec.py`)

1. **Mask-Aware `.w4lora` Training**: Mounts the calibrated 256-bit task mask directly during SFT and preference forward/backward passes (renormalizing routing Softmax over kept experts) to eliminate train-inference mismatch.
2. **Qwen4 Hybrid Differential LR**:
   - GatedDeltaNet (`in_proj_qkv`, `in_proj_z`, `out_proj`): `lr = 4e-5 ~ 5e-5` (3x lower to protect recurrent dynamics);
   - QSA Full Attention (`q/k/v/o`) + `shared_expert`: `lr = 1.5e-4`;
   - Freeze `mlp.gate` (Router), 256 routed experts, and PLE; compact rank `r = 16 ~ 32`.
3. **Runtime FP16/FP32 `.w4lora` + Analytical `lm_head` Purity (`LPFchan`)**: Never offline-merge LoRAs into low-precision weights (any required merge must pass `e2e_logits_cos >= 0.990` and `top1_match >= 98%`). Includes Ridge-regression analytical `lm_head` Japanese-purity LoRA extraction (`r = 32..64`, ~18–32 MiB) for zero-recapture hot-stacking in `ActiveLoraSlots[4]`.
4. **Four-Guardrail Preference Optimization**:
   - Compute log-probabilities strictly on visible natural-language spans (excluding JSON syntax);
   - Controlled length normalization `logp / sqrt(n_vis)`;
   - `DPOP` positive-margin penalty + `APO-zero`;
   - Low LR (`2e-6 ~ 4e-6`) with live `chosen_nll_drift <= 0.05` abort/rollback.
5. **16D Emotion Control Vectors (`extract_cvec.py`)**: Extracts normalized mean-centered contrast directions for Japanese companion speech across all 16 canonical emotions at the exact `L12..=L28` `ffn_out` site matching `qwen4_hc_combine_steer_f16`, exporting single-file `.w4cv`.
