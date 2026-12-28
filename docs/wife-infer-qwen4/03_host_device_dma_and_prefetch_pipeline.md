# 03. Host-to-Device Memory Transport & Dual-Track Async Prefetch Pipeline

> **First Principle**: Every weight residing in host memory (the 20.5B Layer-1 PLE N-gram table, `embed_tokens`, and Game-mode cold experts spilled to keep `8–10+ GiB` VRAM free for 3A games) is engineered around real Windows WDDM + PCIe Gen4 x16 (`23–25 GB/s` unidirectional) hardware physics—zero WDDM batch-submission deadlocks, zero LRU scan pollution, and zero per-layer main-thread CPU stalls.

Implementation: [dma_pipeline.rs](../../crates/wife-infer/src/dma_pipeline.rs) and [qwen4_dma_kernels.cu](../../crates/wife-infer/cuda/qwen4_dma_kernels.cu).

---

## 1. Host-Resident Bandwidth Profile

| Object | Host Residency | Per-Token Payload | Bottleneck | Transport Strategy |
|---|---|---|---|---|
| `embed_tokens` + Layer-1 PLE (20.5B) | Read-only `mmap` warmed into OS Page Cache + `64 KiB` Pinned Staging Ring | `embed`: `4 KiB`; `PLE (16x128 Q8_0)`: **`2.125 KiB`** | Negligible (`< 0.7 MB/s` @ 100 tok/s) | CPU `uint64` hash gather into Pinned Ring + `1.5 us` Copy-Stream H2D overlapped completely with Layer 0 (`~350 us`) -> **`0.00 ms` stall** |
| Game-mode Cold Experts (~2,890e, ~4.1 GiB) | 100% `cudaHostAllocMapped` Pinned RAM (256B-aligned `HuffQ4`/`HuffQ5MagSign`) | Misses only (`1.19–1.67 MiB/e`, ~4.3x smaller than BF16) | PCIe bandwidth + WDDM dispatch latency | **Dual-Track**: (A) Mapped `MissDoorbell` + WDDM-flushed DMA Feeder promoting recurring cold misses into GPU LRU; (B) UVA Zero-Copy `uint4` direct streaming for one-shot cold misses (zero CPU involvement, zero LRU pollution) |

---

## 2. Pipeline A: Zero-Stall Layer-1 PLE (`16 x 128`) Lookup

1. **OS Page Cache Over Giant Pinned Locks**: Because 2-gram/3-gram hashes spread uniformly across the 21.76 GB companion PLE table, locking a contiguous 2 GB pinned slice is wasteful. Instead, map the PLE file read-only and warm it sequentially into OS Page Cache on a low-priority background thread so Windows can reclaim cold pages painlessly whenever a 3A game requests extra RAM.
2. **Minimal Pinned Staging Ring (`0 MiB` VRAM)**: Allocate a 4-slot `cudaHostAlloc` staging ring (`4 KiB`/slot for Decode, `4 MiB`/slot for 512-token Prefill). Prior to Layer 0, a lightweight worker hashes 16 N-gram rows (truncating predecessors at `ple_eos_token_id = 248044`), gathers `2,176 B` into the Pinned slot, submits `cudaMemcpyAsync` (~1.5 us) on an independent Copy Stream, and records `Event_PLE_Ready`. Compute Stream waits on `Event_PLE_Ready` before Layer 1 with **`0.00 ms` stall**.

---

## 3. Pipeline B: Game-Mode Dual-Track Cold Expert Transport

Because CUDA Graph `MemcpyNode` pointers are fixed at capture time, dynamic `(expert_id -> lru_slot)` copies cannot be rewritten inside a captured graph. The dual-track architecture keeps the entire Compute Stream inside a **single continuous CUDA Graph with zero main-thread syncs**:

### 3.1 Fixed-Stride Dual-Partition VRAM Pool (Graph-Stable Addresses)
For each layer `l in [0..39]` (MTP disabled in Game mode):
- **Static Hot Core**: Locks the top ~26% highest-`layer_weighted_mass` experts permanently in VRAM, absorbing ~65–72% of routing hits.
- **Fixed-Slot Dynamic GPU LRU**: `GAME_LRU_SLOTS = 4` (`k_lru = 4`) fixed slots per layer (stride = 256B-aligned `layer_max_slab_bytes[l]`), tracked on-device via `Qwen4GameCacheState` (`table`, `owners`, `counters` [LRU ticks + pending seq], and second-chance admission counter `streak`).

### 3.2 Non-Blocking Route Resolution & Async Promotion Workflow

```text
Layer l (Compute Stream — inside single CUDA Graph, zero GPU spin-wait):
  [HC-Pre + GDN/QSA (~100 us)]
      -> [Router Masked Top-8 (~6 us)]
      -> [game_resolve_routes_kernel]:
            1. Non-blocking check: if ld_acquire_sys_u32(&done->done_seq) == pending (status == 0),
               publish previous launch's promoted (expert_id -> hot + lru_slot) entries;
               otherwise check read_globaltimer_ns() - submitted > DEFAULT_DMA_TIMEOUT_NS (no spin).
            2. Resolve selected experts: VRAM hits -> slots[slot]; current-step cold misses ->
               original[e] (UVA mapped Pinned RAM direct read, zero stall).
            3. Recurring misses (streak >= 2) select LRU victims and ring Qwen4MissDoorbellEntry
               (__threadfence_system() + st_release_sys_u32(&request->seq_no, next)) for next launch.
      -> [Compute Gated Shared + resolved experts]    <== Async Overlap ==>   DMA Copy Engine:
                                                                              [DmaFeeder sees seq_no (<0.5 us)
                                                                               -> cudaMemcpyAsync H2D slab (~55 us)
                                                                               -> DmaDoneEntry + cudaStreamQuery!]
```

- **Track A (Mapped `Qwen4MissDoorbellEntry` + WDDM-Flushed `DmaFeeder`)**:
  - `game_resolve_routes_kernel` ([qwen4_moe_kernels.cu](../../crates/wife-infer/cuda/qwen4_moe_kernels.cu)) writes promoted `(expert_id, lru_slot)` pairs for recurring misses (`streak >= 2`) to 64B-aligned `cudaHostAllocMapped` `Qwen4MissDoorbellEntry` with `__threadfence_system()` and `st_release_sys_u32(&request->seq_no, next)`.
  - Dedicated `DmaFeeder` thread (sleeping at 0% CPU outside Game-mode Decode) detects `seq_no` advance in `< 0.5 us`, queues `cudaMemcpyAsync` of the compressed slab + `Qwen4DmaDoneEntry` (`done_seq`, `status`) onto `copy_stream`, and **immediately calls `cudaStreamQuery(copy_stream)`** to flush Windows WDDM's user-mode batch queue directly to the Copy Engine (preventing WDDM 2 s TDR stalls).
  - Promotions become visible on subsequent launches with **zero GPU spin-wait**: Thread 0 checks `done->done_seq` non-blockingly and guards stalled transfers via `read_globaltimer_ns()` vs. `DEFAULT_DMA_TIMEOUT_NS`.
- **Track B (Zero-Stall Current-Step & One-Shot Cold UVA Zero-Copy)**:
  - Every current-step miss (including one-shot misses with `streak < 2`, which bypass LRU completely) resolves straight to `original[e]` (`cudaHostGetDevicePointer` Pinned RAM) and streams via coalesced 128-bit `uint4` loads (`18–21 GB/s`, ~68 us/slab), fused directly into register decompression + GEMV—zero GPU spin-wait, zero WDDM blocking, and zero LRU eviction thrashing.

---

## 4. High-Speed NVMe Disk-to-Memory Loader

- **4096B Interval Coalescing (`DEFAULT_GAP_MERGE_BYTES = 64 KiB`)**: Merges ~4,150 union expert slabs into < 300 large sequential reads (4–16 MiB chunks), saturating NVMe bandwidth (`3.5–7.0 GB/s`).
- **4-Thread Double-Buffered Pipeline (`load_expert_slabs_parallel_4t`)**: Streams 16 MiB Pinned chunks directly into `cuMem` VMM pools (retaining compressed copies in `cudaHostAllocMapped` Pinned RAM so subsequent Daily <-> Game switches perform **zero disk I/O**). Target cold boot `<= 2.5 s`; atomic mask/adapter diff-reload `<= 1.2 s`.
