//! High-speed DMA & async prefetch pipelines (doc 03):
//!   - Pipeline 1: Layer-1 PLE read-only `mmap` + low-priority OS Page Cache warmup + 4-slot Pinned Staging Ring
//!   - Pipeline 2: Unified 3-Tier ProMoE+HOBBIT clean Pinned-RAM async PCIe 4.0 DMA offload
//!   - Pipeline 3: 4-thread NVMe interval-coalesced slab loader + diff loader

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use memmap2::Mmap;

use crate::codec::Q8_0_BLOCK_BYTES;
use crate::w4m::{align_up_u64, ActiveUnionPlan, UnionDiff, W4mFile, PAGE_ALIGN};

#[cfg(not(cpu_only))]
use crate::cuda_ffi::{
    check_rt, cudaMemcpyAsync, CudaEvent, CudaStream, DeviceBuffer,
    PinnedMappedBuffer, CUDA_MEMCPY_HOST_TO_DEVICE,
};

pub const PLE_RING_SLOTS: usize = 4;
pub const PLE_DECODE_SLOT_BYTES: usize = 4 * 1024; // 4 KiB (16x128 Q8_0 = 2,176 B)
pub const PLE_PREFILL_SLOT_BYTES: usize = 4 * 1024 * 1024; // 4 MiB (512-token batch)
pub const DEFAULT_GAP_MERGE_BYTES: u64 = 64 * 1024;

/// Zero-copy GGUF v2/v3 header scanner locating `per_layer_token_embd.weight` or
/// `blk.1.ple_embd.weight` (must be `ggml_type == 8` Q8_0). Returns `(data_start, byte_len)`.
fn locate_gguf_ple_q8_0(bytes: &[u8], path: &Path) -> Result<(usize, usize)> {
    struct Cur<'a> {
        b: &'a [u8],
        p: usize,
    }
    impl<'a> Cur<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8]> {
            let end = self.p.checked_add(n).context("GGUF header offset overflow")?;
            if end > self.b.len() {
                bail!("GGUF header unexpected EOF at {} (need {n}, len {})", self.p, self.b.len());
            }
            let s = &self.b[self.p..end];
            self.p = end;
            Ok(s)
        }
        fn u32(&mut self) -> Result<u32> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
        }
        fn u64(&mut self) -> Result<u64> {
            Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
        }
        fn str(&mut self) -> Result<&'a str> {
            let l = usize::try_from(self.u64()?).context("GGUF string length overflow")?;
            std::str::from_utf8(self.take(l)?).context("GGUF string is not valid UTF-8")
        }
        fn skip_value(&mut self, vtype: u32) -> Result<Option<usize>> {
            match vtype {
                0 => {
                    let v = self.take(1)?[0] as usize;
                    Ok(Some(v))
                }
                1 | 7 => {
                    self.take(1)?;
                    Ok(None)
                }
                2 => {
                    let v = u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as usize;
                    Ok(Some(v))
                }
                3 => {
                    self.take(2)?;
                    Ok(None)
                }
                4 => Ok(Some(self.u32()? as usize)),
                5 => {
                    let v = i32::from_le_bytes(self.take(4)?.try_into().unwrap());
                    Ok((v >= 0).then_some(v as usize))
                }
                6 => {
                    self.take(4)?;
                    Ok(None)
                }
                8 => {
                    let l = usize::try_from(self.u64()?)?;
                    self.take(l)?;
                    Ok(None)
                }
                10 => Ok(usize::try_from(self.u64()?).ok()),
                11 => {
                    let v = i64::from_le_bytes(self.take(8)?.try_into().unwrap());
                    Ok((v >= 0).then_some(usize::try_from(v as u64).ok()).flatten())
                }
                12 => {
                    self.take(8)?;
                    Ok(None)
                }
                9 => {
                    let et = self.u32()?;
                    let cnt = usize::try_from(self.u64()?)?;
                    match et {
                        0 | 1 | 7 => {
                            self.take(cnt)?;
                        }
                        2 | 3 => {
                            self.take(cnt.checked_mul(2).context("GGUF array overflow")?)?;
                        }
                        4 | 5 | 6 => {
                            self.take(cnt.checked_mul(4).context("GGUF array overflow")?)?;
                        }
                        10 | 11 | 12 => {
                            self.take(cnt.checked_mul(8).context("GGUF array overflow")?)?;
                        }
                        8 => {
                            for _ in 0..cnt {
                                let l = usize::try_from(self.u64()?)?;
                                self.take(l)?;
                            }
                        }
                        other => bail!("unsupported GGUF array element type {other}"),
                    }
                    Ok(None)
                }
                other => bail!("unsupported GGUF metadata value type {other}"),
            }
        }
    }

    let mut cur = Cur { b: bytes, p: 4 };
    let version = cur.u32()?;
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version} in {}", path.display());
    }
    let n_tensors = usize::try_from(cur.u64()?).context("GGUF tensor count overflow")?;
    let n_kv = usize::try_from(cur.u64()?).context("GGUF kv count overflow")?;
    let mut alignment = 32usize;
    for _ in 0..n_kv {
        let key = cur.str()?;
        let vtype = cur.u32()?;
        let val = cur.skip_value(vtype)?;
        if key == "general.alignment" {
            if let Some(a) = val {
                if a > 0 && a.is_power_of_two() {
                    alignment = a;
                }
            }
        }
    }

    let mut found: Option<(Vec<usize>, u32, usize)> = None;
    for _ in 0..n_tensors {
        let name = cur.str()?;
        let n_dims = cur.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(usize::try_from(cur.u64()?).context("GGUF tensor dim overflow")?);
        }
        let ggml_type = cur.u32()?;
        let rel_off = usize::try_from(cur.u64()?).context("GGUF tensor offset overflow")?;
        if name == "per_layer_token_embd.weight" || name == "blk.1.ple_embd.weight" {
            found = Some((dims, ggml_type, rel_off));
        }
    }

    let Some((dims, ggml_type, rel_off)) = found else {
        bail!(
            "GGUF PLE companion {} missing tensor per_layer_token_embd.weight / blk.1.ple_embd.weight",
            path.display()
        );
    };
    if ggml_type != 8 {
        bail!(
            "GGUF PLE tensor in {} has ggml_type={ggml_type}, expected 8 (Q8_0)",
            path.display()
        );
    }
    if dims.len() != 2 || dims[0] == 0 || dims[0] % 32 != 0 {
        bail!(
            "GGUF PLE tensor in {} has invalid Q8_0 dims {:?} (expected 2D with cols % 32 == 0)",
            path.display(),
            dims
        );
    }
    let cols = dims[0];
    let rows = dims[1];
    let row_bytes = (cols / 32)
        .checked_mul(Q8_0_BLOCK_BYTES)
        .context("GGUF PLE row bytes overflow")?;
    let data_bytes = rows
        .checked_mul(row_bytes)
        .context("GGUF PLE byte_len overflow")?;
    let data_start = (cur.p + (alignment - 1)) & !(alignment - 1);
    let tensor_start = data_start
        .checked_add(rel_off)
        .context("GGUF PLE tensor start overflow")?;
    let tensor_end = tensor_start
        .checked_add(data_bytes)
        .context("GGUF PLE tensor end overflow")?;
    if tensor_end > bytes.len() {
        bail!(
            "GGUF PLE tensor out of bounds in {}: {tensor_start}..{tensor_end} > {}",
            path.display(),
            bytes.len()
        );
    }
    Ok((tensor_start, data_bytes))
}

// ===========================================================================
// Pipeline 1: Layer-1 PLE read-only mmap + background warmup + 4-slot Ring
// ===========================================================================

/// Read-only `mmap` view of either a companion `.w4ple` file or an inline PLE region
/// inside `.w4m`. Never locks OS pages (Windows can reclaim cold pages for games).
pub struct PleMmapSource {
    mmap: Mmap,
    base_offset: usize,
    ple_bytes: usize,
    warmup_stop: Arc<AtomicBool>,
    warmup_progress_bytes: Arc<AtomicU64>,
    warmup_thread: Option<JoinHandle<()>>,
}

impl PleMmapSource {
    pub fn open_companion(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("failed to open PLE companion: {}", path_ref.display()))?;
        let len = file.metadata()?.len() as usize;
        let mmap = unsafe { Mmap::map(&file)? };
        let (base_offset, ple_bytes) = if mmap.len() >= 24 && &mmap[0..4] == b"GGUF" {
            locate_gguf_ple_q8_0(&mmap, path_ref)?
        } else {
            (0, len)
        };
        Ok(Self {
            mmap,
            base_offset,
            ple_bytes,
            warmup_stop: Arc::new(AtomicBool::new(false)),
            warmup_progress_bytes: Arc::new(AtomicU64::new(0)),
            warmup_thread: None,
        })
    }

    pub fn open_inline(w4m_path: impl AsRef<Path>, ple_offset: u64, ple_bytes: u64) -> Result<Self> {
        let file = File::open(w4m_path.as_ref())?;
        let mmap = unsafe { Mmap::map(&file)? };
        let start = ple_offset as usize;
        let len = ple_bytes as usize;
        if start.checked_add(len).is_none_or(|end|end > mmap.len()) {
            bail!("inline PLE region out of bounds: {start}..{} > {}", start.saturating_add(len), mmap.len());
        }
        Ok(Self {
            mmap,
            base_offset: start,
            ple_bytes: len,
            warmup_stop: Arc::new(AtomicBool::new(false)),
            warmup_progress_bytes: Arc::new(AtomicU64::new(0)),
            warmup_thread: None,
        })
    }

    pub fn base_offset(&self) -> usize {
        self.base_offset
    }

    pub fn byte_len(&self) -> usize {
        self.ple_bytes
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap[self.base_offset..self.base_offset + self.ple_bytes]
    }

    pub fn warmup_progress_bytes(&self) -> u64 {
        self.warmup_progress_bytes.load(Ordering::Relaxed)
    }

    /// Spawn a low-priority sequential page-touch thread to warm the OS Page Cache
    /// without pinning pages or starving foreground games.
    pub fn start_background_warmup(&mut self) {
        if self.warmup_thread.is_some() || self.ple_bytes == 0 {
            return;
        }
        let stop = Arc::clone(&self.warmup_stop);
        let prog = Arc::clone(&self.warmup_progress_bytes);
        let start_addr = unsafe { self.mmap.as_ptr().add(self.base_offset) as usize };
        let total = self.ple_bytes;
        // Keep the mmap alive? Actually thread holds a pointer, so we MUST join in Drop!
        let handle = thread::Builder::new()
            .name("wife-ple-warmup".to_string())
            .spawn(move || {
                #[cfg(windows)]
                {
                    #[repr(C)]
                    struct Win32MemoryRangeEntry {
                        virtual_address: *mut std::ffi::c_void,
                        number_of_bytes: usize,
                    }
                    #[link(name = "kernel32")]
                    extern "system" {
                        fn GetCurrentProcess() -> *mut std::ffi::c_void;
                        fn PrefetchVirtualMemory(
                            h_process: *mut std::ffi::c_void,
                            number_of_entries: usize,
                            virtual_addresses: *const Win32MemoryRangeEntry,
                            flags: u32,
                        ) -> i32;
                    }
                    // High queue-depth asynchronous OS readahead (non-pinning, OS can reclaim for games).
                    let chunk = 64 * 1024 * 1024usize;
                    let mut off = 0usize;
                    while off < total && !stop.load(Ordering::Relaxed) {
                        let len = (total - off).min(chunk);
                        let entry = Win32MemoryRangeEntry {
                            virtual_address: (start_addr + off) as *mut std::ffi::c_void,
                            number_of_bytes: len,
                        };
                        let ok = unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) };
                        if ok == 0 {
                            // Fallback page touch if OS refuses prefetch hint
                            let mut acc = 0u8;
                            let mut p = off;
                            let end = off + len;
                            while p < end && !stop.load(Ordering::Relaxed) {
                                acc = acc.wrapping_add(unsafe {
                                    std::ptr::read_volatile((start_addr + p) as *const u8)
                                });
                                p += 4096;
                            }
                            std::hint::black_box(acc);
                        }
                        off += len;
                        prog.store(off.min(total) as u64, Ordering::Relaxed);
                        thread::yield_now();
                    }
                }
                #[cfg(not(windows))]
                {
                    let mut acc = 0u8;
                    let mut off = 0usize;
                    let stride = 4096usize;
                    let yield_every = 16 * 1024 * 1024;
                    let mut next_yield = yield_every;
                    while off < total && !stop.load(Ordering::Relaxed) {
                        let b = unsafe { std::ptr::read_volatile((start_addr + off) as *const u8) };
                        acc = acc.wrapping_add(b);
                        off += stride;
                        if off >= next_yield {
                            prog.store(off.min(total) as u64, Ordering::Relaxed);
                            next_yield += yield_every;
                            thread::yield_now();
                        }
                    }
                    prog.store(off.min(total) as u64, Ordering::Relaxed);
                    std::hint::black_box(acc);
                }
            })
            .ok();
        self.warmup_thread = handle;
    }

    /// Gather Q8_0 rows (`head_dim / 32 * 34` bytes per row) into `dst`.
    pub fn gather_q8_rows(&self, row_ids: &[u64], head_dim: usize, dst: &mut [u8]) -> Result<usize> {
        if head_dim==0 || head_dim%32!=0 {bail!("invalid Q8 row width");}
        let row_bytes=(head_dim/32).checked_mul(Q8_0_BLOCK_BYTES).context("row size overflow")?;
        let needed=row_ids.len().checked_mul(row_bytes).context("gather size overflow")?;
        if dst.len() < needed {
            bail!("PLE gather dst overflow: need {needed}, got {}", dst.len());
        }
        let table = self.as_bytes();
        for (i, &rid) in row_ids.iter().enumerate() {
            let src_off = (rid as usize)
                .checked_mul(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("PLE row offset overflow"))?;
            let src_end = src_off.checked_add(row_bytes).context("PLE row end overflow")?;
            if src_end > table.len() {
                bail!("PLE row {rid} out of bounds ({src_end} > {})", table.len());
            }
            dst[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(&table[src_off..src_end]);
        }
        Ok(needed)
    }
}

impl Drop for PleMmapSource {
    fn drop(&mut self) {
        self.warmup_stop.store(true, Ordering::Release);
        if let Some(t) = self.warmup_thread.take() {
            let _ = t.join();
        }
    }
}

/// 4-slot Pinned Staging Ring overlapping Layer-0 compute with Layer-1 PLE H2D copy.
#[cfg(not(cpu_only))]
pub struct PleStagingRing {
    source: Option<PleMmapSource>,
    slots_pinned: Vec<PinnedMappedBuffer<u8>>,
    slots_dev: Vec<DeviceBuffer<u8>>,
    ready_events: Vec<CudaEvent>,
    consumed_events: Vec<CudaEvent>,
    copy_stream: CudaStream,
    next_slot: usize,
    slot_bytes: usize,
    pub total_h2d_bytes: u64,
    pub total_submits: u64,
}

#[cfg(not(cpu_only))]
impl PleStagingRing {
    pub fn new(source: Option<PleMmapSource>, slot_bytes: usize) -> Result<Self> {
        let sb = slot_bytes.max(PLE_DECODE_SLOT_BYTES);
        let mut slots_pinned = Vec::with_capacity(PLE_RING_SLOTS);
        let mut slots_dev = Vec::with_capacity(PLE_RING_SLOTS);
        let mut ready_events = Vec::with_capacity(PLE_RING_SLOTS);
        let mut consumed_events = Vec::with_capacity(PLE_RING_SLOTS);
        for _ in 0..PLE_RING_SLOTS {
            slots_pinned.push(PinnedMappedBuffer::alloc(sb)?);
            slots_dev.push(DeviceBuffer::alloc(sb)?);
            ready_events.push(CudaEvent::new_disable_timing()?);
            consumed_events.push(CudaEvent::new_disable_timing()?);
        }
        let copy_stream = CudaStream::new_non_blocking()?;
        Ok(Self {
            source,
            slots_pinned,
            slots_dev,
            ready_events,
            consumed_events,
            copy_stream,
            next_slot: 0,
            slot_bytes: sb,
            total_h2d_bytes: 0,
            total_submits: 0,
        })
    }

    pub fn start_warmup(&mut self) {
        if let Some(src) = self.source.as_mut() {
            src.start_background_warmup();
        }
    }

    pub fn has_source(&self) -> bool {
        self.source.is_some()
    }

    pub fn source_ref(&self) -> Option<&PleMmapSource> {
        self.source.as_ref()
    }

    /// CPU gather exact Q8_0 rows into next Pinned Ring slot, issue `cudaMemcpyAsync` H2D
    /// on independent `copy_stream`, record `ready_event`, and flush WDDM queue.
    pub fn submit_gather_async(
        &mut self,
        row_ids: &[u64],
        head_dim: usize,
    ) -> Result<(*const u8, usize)> {
        let src = self
            .source
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("PleStagingRing has no PLE source loaded"))?;
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % PLE_RING_SLOTS;

        // CPU overwrites the pinned source only after the previous H2D.
        // The device destination may still be in use, so defer its reuse
        // to the copy stream without blocking the next host gather.
        self.ready_events[slot].sync()?;
        self.copy_stream.wait_event(&self.consumed_events[slot])?;
        let nbytes = src.gather_q8_rows(row_ids, head_dim, self.slots_pinned[slot].as_mut_slice())?;
        if nbytes > self.slot_bytes {
            bail!("PLE gather bytes {nbytes} > slot_bytes {}", self.slot_bytes);
        }
        check_rt(
            unsafe {
                cudaMemcpyAsync(
                    self.slots_dev[slot].as_ptr() as *mut std::ffi::c_void,
                    self.slots_pinned[slot].host_ptr() as *const std::ffi::c_void,
                    nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.copy_stream.raw(),
                )
            },
            "PleStagingRing H2D",
        )?;
        self.ready_events[slot].record(&self.copy_stream)?;
        // Flush WDDM copy queue immediately so Copy Engine starts during Layer 0.
        let _ = self.copy_stream.query()?;
        self.total_h2d_bytes += nbytes as u64;
        self.total_submits += 1;
        Ok((self.slots_dev[slot].as_ptr(), slot))
    }

    /// Enqueue GPU-side wait on the compute stream before Layer 1 PLE consumes the buffer.
    pub fn wait_on_stream(&self, compute_stream: &CudaStream, slot: usize) -> Result<()> {
        compute_stream.wait_event(&self.ready_events[slot])
    }

    /// Record compute-stream completion after the last kernel reading `slot` so `copy_stream`
    /// never overwrites an in-flight PLE ring buffer slot.
    pub fn record_consumed(&self, compute_stream: &CudaStream, slot: usize) -> Result<()> {
        self.consumed_events[slot].record(compute_stream)
    }

    pub fn sync_copy_stream(&self) -> Result<()> {
        self.copy_stream.sync()
    }
}

/// CPU-only fallback ring for `--features cpu_only`.
#[cfg(cpu_only)]
pub struct PleStagingRing {
    source: Option<PleMmapSource>,
    slots: Vec<Vec<u8>>,
    next_slot: usize,
    pub total_h2d_bytes: u64,
    pub total_submits: u64,
}

#[cfg(cpu_only)]
impl PleStagingRing {
    pub fn new(source: Option<PleMmapSource>, slot_bytes: usize) -> Result<Self> {
        let sb = slot_bytes.max(PLE_DECODE_SLOT_BYTES);
        Ok(Self {
            source,
            slots: (0..PLE_RING_SLOTS).map(|_| vec![0u8; sb]).collect(),
            next_slot: 0,
            total_h2d_bytes: 0,
            total_submits: 0,
        })
    }

    pub fn start_warmup(&mut self) {
        if let Some(src) = self.source.as_mut() {
            src.start_background_warmup();
        }
    }

    pub fn gather_cpu(&mut self, row_ids: &[u64], head_dim: usize) -> Result<&[u8]> {
        let src = self
            .source
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("PleStagingRing has no PLE source loaded"))?;
        let slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % PLE_RING_SLOTS;
        let nbytes = src.gather_q8_rows(row_ids, head_dim, &mut self.slots[slot])?;
        self.total_h2d_bytes += nbytes as u64;
        self.total_submits += 1;
        Ok(&self.slots[slot][..nbytes])
    }
}

// ===========================================================================
// Pipeline 3: 4-thread NVMe Interval-Coalesced Loader & Atomic Hot-Switch
// ===========================================================================

#[derive(Clone, Debug)]
pub struct HotSwitchReport {
    pub kept_count: usize,
    pub evicted_count: usize,
    pub loaded_count: usize,
    pub bytes_read: u64,
    pub elapsed_ms: f64,
    pub diff: UnionDiff,
}

#[derive(Clone)]
struct ReadSpan {
    start: u64,
    end: u64,
    members: Vec<(usize, u64, u64)>, // (orig_idx, file_offset, byte_len)
}

/// 4-thread interval-coalesced NVMe reader merging adjacent 4096B-aligned slabs
/// separated by `<= gap_merge_bytes` (default `64 KiB`).
pub fn load_expert_slabs_parallel_4t(
    w4m_path: &Path,
    w4m: &W4mFile,
    requests: &[(u16, u16)],
    gap_merge_bytes: u64,
) -> Result<(Vec<Vec<u8>>, u64)> {
    if requests.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let file_len = File::open(w4m_path)?.metadata()?.len();
    let mut items: Vec<(usize, u64, u64)> = requests
        .iter()
        .enumerate()
        .map(|(i, &(l, e))| {
            if w4m.is_expert_pruned_dead(l as usize, e as usize) {
                bail!(
                    "HARD INVARIANT VIOLATION: refusing parallel NVMe load of Tier-0 pruned dead expert ({l}, {e})"
                );
            }
            let entry = w4m
                .expert_entry(l as usize, e as usize)
                .with_context(|| format!("missing expert ({l}, {e})"))?;
            if entry.codec == crate::w4m::WeightCodec::PrunedDead as u16 {
                bail!(
                    "HARD INVARIANT VIOLATION: refusing parallel NVMe load of PrunedDead slab ({l}, {e})"
                );
            }
            let off = entry.file_offset;
            let len = entry.byte_len as u64;
            let end = off
                .checked_add(len)
                .ok_or_else(|| anyhow::anyhow!("expert ({l}, {e}) offset overflow: off={off} len={len}"))?;
            if end > file_len {
                bail!("truncated w4m file for expert ({l}, {e}): end={end} > file_len={file_len}");
            }
            Ok((i, off, len))
        })
        .collect::<Result<_>>()?;
    items.sort_by_key(|x| x.1);

    let mut spans: Vec<ReadSpan> = Vec::new();
    for (orig_idx, off, len) in items {
        let member_end = off.checked_add(len).context("expert span end overflow")?;
        let aligned_end = align_up_u64(member_end, PAGE_ALIGN);
        if let Some(last) = spans.last_mut() {
            if off <= last.end.saturating_add(gap_merge_bytes) {
                last.end = last.end.max(aligned_end);
                last.members.push((orig_idx, off, len));
                continue;
            }
        }
        spans.push(ReadSpan {
            start: off,
            end: aligned_end,
            members: vec![(orig_idx, off, len)],
        });
    }

    let n_workers = 4usize.min(spans.len());
    let results: Vec<Mutex<Option<Vec<u8>>>> = (0..requests.len()).map(|_| Mutex::new(None)).collect();
    let bytes_read = AtomicU64::new(0);
    let next_span = AtomicU32::new(0);
    let spans_ref = &spans;
    let results_ref = &results;
    let bytes_ref = &bytes_read;
    let next_ref = &next_span;
    let path_buf: PathBuf = w4m_path.to_path_buf();

    thread::scope(|s| -> Result<()> {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let p = path_buf.clone();
            handles.push(s.spawn(move || -> Result<()> {
                let mut f = File::open(&p)?;
                let mut scratch = Vec::with_capacity(4 * 1024 * 1024);
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed) as usize;
                    if idx >= spans_ref.len() {
                        break;
                    }
                    let span = &spans_ref[idx];
                    let read_end = span.end.min(file_len);
                    let read_len_u64 = read_end
                        .checked_sub(span.start)
                        .ok_or_else(|| anyhow::anyhow!("invalid NVMe read span start={} > read_end={read_end}", span.start))?;
                    let read_len = read_len_u64 as usize;
                    scratch.resize(read_len, 0);
                    f.seek(SeekFrom::Start(span.start))?;
                    f.read_exact(&mut scratch)?;
                    bytes_ref.fetch_add(read_len as u64, Ordering::Relaxed);
                    for &(orig_idx, off, len) in &span.members {
                        let (l, e) = requests[orig_idx];
                        let rel_u64 = off
                            .checked_sub(span.start)
                            .ok_or_else(|| anyhow::anyhow!("expert ({l}, {e}) offset {off} < span.start {}", span.start))?;
                        let rel = usize::try_from(rel_u64)
                            .map_err(|_| anyhow::anyhow!("expert ({l}, {e}) rel offset overflow"))?;
                        let end = rel
                            .checked_add(len as usize)
                            .ok_or_else(|| anyhow::anyhow!("expert ({l}, {e}) slice end overflow"))?;
                        let slice = scratch.get(rel..end).ok_or_else(|| {
                            anyhow::anyhow!(
                                "truncated NVMe read for expert ({l}, {e}): need {rel}..{end}, got {}",
                                scratch.len()
                            )
                        })?;
                        *results_ref[orig_idx].lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(slice.to_vec());
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("NVMe loader worker panicked"))??;
        }
        Ok(())
    })?;

    let out = results
        .into_iter()
        .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap_or_default())
        .collect();
    Ok((out, bytes_read.load(Ordering::Relaxed)))
}

/// Helper implementing step 3-4 of doc 01 section 4.2 atomic language hot-switch:
/// keeps `old intersection new` experts in place (zero copy), evicts `diff_evict`, and loads `diff_load`
/// in parallel with 4-thread interval-coalesced NVMe reads.
pub fn execute_diff_reload(
    w4m_path: &Path,
    w4m: &W4mFile,
    old_plan: &ActiveUnionPlan,
    new_plan: &ActiveUnionPlan,
) -> Result<(Vec<((u16, u16), Vec<u8>)>, HotSwitchReport)> {
    let t0 = Instant::now();
    let diff = old_plan.diff_against(new_plan);
    let (blobs, bytes_read) =
        load_expert_slabs_parallel_4t(w4m_path, w4m, &diff.load, DEFAULT_GAP_MERGE_BYTES)?;
    let loaded = diff.load.iter().copied().zip(blobs).collect();
    let report = HotSwitchReport {
        kept_count: diff.kept_count,
        evicted_count: diff.evict.len(),
        loaded_count: diff.load.len(),
        bytes_read,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        diff,
    };
    Ok((loaded, report))
}

// ===========================================================================
// Pipeline 4: ProMoE Out-of-Order Overlap + HOBBIT Clean Pinned-RAM Offload
//             + blk.40 MTP Lookahead Prefetch (CPU + CUDA)
// ===========================================================================

/// Telemetry counters for ProMoE out-of-order overlap and MTP prefetching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProMoEOverlapStats {
    pub vram_hits: u64,
    pub pinned_dma_fetches: u64,
    pub mtp_prefetch_hits: u64,
    pub mtp_prefetch_issued: u64,
    pub tier0_rejected: u64,
    pub overlap_layers: u64,
    pub dma_bytes: u64,
}

/// Deterministic execution phase order for a ProMoE overlapped MoE layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProMoEExecutionPhase {
    /// Phase 1 (Copy Stream): async PCIe 4.0 H2D DMA of Tier-2 HuffQ3 slabs into staging bank.
    AsyncTier2Dma,
    /// Phase 2 (Compute Stream): immediately run all Tier-1 VRAM-resident + Shared Expert work.
    ComputeTier1AndShared,
    /// Phase 3 (Compute Stream): wait on copy_stream event, unpack & accumulate Tier-2 experts.
    WaitAndComputeTier2,
}

/// Concrete staging address of one Tier-2 clean expert inside the 2-bank VRAM staging pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedExpertSlot {
    pub layer: usize,
    pub expert_id: u16,
    pub bank: usize,
    pub staging_slot: usize,
}

/// Concrete Top-K slot binding to an exact `(bank, staging_slot)` inside `ProMoECleanOffloadEngine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedSlotTransfer {
    pub topk_slot: usize,
    pub expert_id: u16,
    pub bank: usize,
    pub staging_slot: usize,
}

/// Per-layer out-of-order overlap schedule produced by `ProMoEDoubleBufferPlanner`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProMoELayerSchedule {
    pub layer: usize,
    pub bank: usize,
    pub vram_resident_slots: Vec<(usize, u16)>,
    pub pinned_dma_slots: Vec<PlannedSlotTransfer>,
    pub prefetched_hit_slots: Vec<PlannedSlotTransfer>,
    /// Deduplicated staging banks that ComputeStream MUST wait on (`dma_ready_events`) and mark consumed.
    pub wait_banks: Vec<usize>,
    pub vram_slot_mask: u32,
    pub offload_slot_mask: u32,
    pub phases: Vec<ProMoEExecutionPhase>,
}

/// Cross-platform deterministic ProMoE + HOBBIT double-buffer & MTP prefetch state machine.
/// Enforces hard Tier-0 (`PrunedDead`) isolation on both route scheduling and MTP prefetch,
/// and guarantees non-colliding `(bank, staging_slot)` addressing across multi-bank hits.
#[derive(Clone, Debug)]
pub struct ProMoEDoubleBufferPlanner {
    max_slots_per_bank: usize,
    active_bank: usize,
    /// Staged `(layer, expert_id, bank, staging_slot)` entries currently resident in each bank.
    bank_contents: [Vec<StagedExpertSlot>; 2],
    /// Monotonic next-free staging slot per bank so repeated MTP prefetches never overwrite slot 0.
    bank_next_slot: [usize; 2],
    pub stats: ProMoEOverlapStats,
}

impl ProMoEDoubleBufferPlanner {
    pub fn new(max_slots_per_bank: usize) -> Self {
        Self {
            max_slots_per_bank: max_slots_per_bank.max(1),
            active_bank: 0,
            bank_contents: [Vec::new(), Vec::new()],
            bank_next_slot: [0, 0],
            stats: ProMoEOverlapStats::default(),
        }
    }

    pub fn active_bank(&self) -> usize {
        self.active_bank
    }

    pub fn standby_bank(&self) -> usize {
        self.active_bank ^ 1
    }

    pub fn clear_banks(&mut self) {
        self.bank_contents[0].clear();
        self.bank_contents[1].clear();
        self.bank_next_slot = [0, 0];
    }

    fn find_staged_in_bank(&self, bank: usize, layer: usize, eid: u16) -> Option<StagedExpertSlot> {
        self.bank_contents[bank]
            .iter()
            .copied()
            .find(|s| s.layer == layer && s.expert_id == eid)
    }

    /// Schedule one MoE layer using ProMoE out-of-order overlap:
    /// 1. Rejects any Tier-0 (`PrunedDead`) expert immediately.
    /// 2. Reuses any Tier-2 expert already staged by `blk.40` MTP lookahead (0 DMA) with its exact
    ///    `(bank, staging_slot)` and records its bank in `wait_banks`.
    /// 3. Issues `AsyncTier2Dma` FIRST into non-colliding slots of `bank` (never overwriting live hits
    ///    in `bank`!), overlaps `ComputeTier1AndShared`, and finishes with `WaitAndComputeTier2`.
    pub fn plan_layer_overlap(
        &mut self,
        layer: usize,
        top_experts: &[i32],
        plan: &crate::w4m::ThreeTierExpertPlan,
        slab_bytes_per_expert: usize,
    ) -> Result<ProMoELayerSchedule> {
        let partition = match plan.partition_topk(layer, top_experts) {
            Ok(p) => p,
            Err(e) => {
                self.stats.tier0_rejected += 1;
                return Err(e);
            }
        };

        let bank = self.active_bank;
        let standby = bank ^ 1;
        let mut prefetched_hit_slots = Vec::new();
        let mut raw_misses = Vec::new();

        for &(topk_slot, eid) in &partition.pinned_offload_slots {
            if let Some(hit) = self
                .find_staged_in_bank(bank, layer, eid)
                .or_else(|| self.find_staged_in_bank(standby, layer, eid))
            {
                prefetched_hit_slots.push(PlannedSlotTransfer {
                    topk_slot,
                    expert_id: eid,
                    bank: hit.bank,
                    staging_slot: hit.staging_slot,
                });
            } else {
                raw_misses.push((topk_slot, eid));
            }
        }

        // Preserve any live hits residing in `bank`; only allocate misses into free slots of `bank`.
        let mut reserved_in_bank = vec![false; self.max_slots_per_bank];
        let mut preserved_entries = Vec::new();
        for hit in &prefetched_hit_slots {
            if hit.bank == bank && hit.staging_slot < self.max_slots_per_bank {
                reserved_in_bank[hit.staging_slot] = true;
                preserved_entries.push(StagedExpertSlot {
                    layer,
                    expert_id: hit.expert_id,
                    bank,
                    staging_slot: hit.staging_slot,
                });
            }
        }

        let mut pinned_dma_slots = Vec::with_capacity(raw_misses.len());
        let mut next_free = 0usize;
        for (topk_slot, eid) in raw_misses {
            while next_free < self.max_slots_per_bank && reserved_in_bank[next_free] {
                next_free += 1;
            }
            if next_free >= self.max_slots_per_bank {
                bail!(
                    "ProMoEDoubleBufferPlanner bank {bank} staging overflow at layer {layer}: capacity={}",
                    self.max_slots_per_bank
                );
            }
            reserved_in_bank[next_free] = true;
            pinned_dma_slots.push(PlannedSlotTransfer {
                topk_slot,
                expert_id: eid,
                bank,
                staging_slot: next_free,
            });
            preserved_entries.push(StagedExpertSlot {
                layer,
                expert_id: eid,
                bank,
                staging_slot: next_free,
            });
            next_free += 1;
        }

        let mut wait_banks = Vec::with_capacity(2);
        for item in prefetched_hit_slots.iter().chain(pinned_dma_slots.iter()) {
            if !wait_banks.contains(&item.bank) {
                wait_banks.push(item.bank);
            }
        }
        wait_banks.sort_unstable();

        let mut phases = Vec::with_capacity(3);
        if !pinned_dma_slots.is_empty() {
            phases.push(ProMoEExecutionPhase::AsyncTier2Dma);
        }
        phases.push(ProMoEExecutionPhase::ComputeTier1AndShared);
        if !partition.pinned_offload_slots.is_empty() {
            phases.push(ProMoEExecutionPhase::WaitAndComputeTier2);
        }

        if !pinned_dma_slots.is_empty() && !partition.vram_resident_slots.is_empty() {
            self.stats.overlap_layers += 1;
        }
        self.stats.vram_hits += partition.vram_resident_slots.len() as u64;
        self.stats.mtp_prefetch_hits += prefetched_hit_slots.len() as u64;
        self.stats.pinned_dma_fetches += pinned_dma_slots.len() as u64;
        self.stats.dma_bytes += (pinned_dma_slots.len() * slab_bytes_per_expert) as u64;

        // Update `bank` to reflect exact live slots and flip active bank to `standby` for next layer.
        self.bank_contents[bank] = preserved_entries;
        self.bank_next_slot[bank] = self.bank_contents[bank]
            .iter()
            .map(|s| s.staging_slot + 1)
            .max()
            .unwrap_or(0);
        self.active_bank = standby;

        Ok(ProMoELayerSchedule {
            layer,
            bank,
            vram_resident_slots: partition.vram_resident_slots,
            pinned_dma_slots,
            prefetched_hit_slots,
            wait_banks,
            vram_slot_mask: partition.vram_slot_mask,
            offload_slot_mask: partition.offload_slot_mask,
            phases,
        })
    }

    /// Filter `blk.40` MTP lookahead predictions into Tier-2 clean prefetch candidates
    /// staged into monotonic free slots of `standby_bank`. Never overwrites existing prefetches,
    /// and NEVER prefetches or resurrects Tier-0 (`PrunedDead`) experts!
    pub fn enqueue_mtp_lookahead(
        &mut self,
        layer: usize,
        predicted_experts: &[i32],
        plan: &crate::w4m::ThreeTierExpertPlan,
    ) -> Result<Vec<StagedExpertSlot>> {
        if layer >= plan.num_layers {
            bail!("MTP prefetch layer {layer} out of bounds");
        }
        let target_bank = self.standby_bank();
        let mut issued = Vec::new();
        for &eid_i32 in predicted_experts {
            if eid_i32 < 0 {
                continue;
            }
            let eid = eid_i32 as usize;
            let Some(tier) = plan.tier_of(layer, eid) else {
                continue;
            };
            match tier {
                crate::w4m::ExpertTier::PrunedDead => {
                    // Hard invariant: Tier-0 dead experts are NEVER prefetched or resurrected.
                    self.stats.tier0_rejected += 1;
                }
                crate::w4m::ExpertTier::VramResident => {
                    // Already resident in VRAM; zero DMA needed.
                }
                crate::w4m::ExpertTier::PinnedRamCleanOffload => {
                    let already = self.find_staged_in_bank(target_bank, layer, eid as u16).is_some()
                        || self.find_staged_in_bank(self.active_bank, layer, eid as u16).is_some();
                    if !already && self.bank_next_slot[target_bank] < self.max_slots_per_bank {
                        let staging_slot = self.bank_next_slot[target_bank];
                        self.bank_next_slot[target_bank] += 1;
                        let entry = StagedExpertSlot {
                            layer,
                            expert_id: eid as u16,
                            bank: target_bank,
                            staging_slot,
                        };
                        self.bank_contents[target_bank].push(entry);
                        issued.push(entry);
                    }
                }
            }
        }
        self.stats.mtp_prefetch_issued += issued.len() as u64;
        Ok(issued)
    }
}

/// Per-layer clean Pinned-RAM offload pointers bound to `ProMoECleanOffloadEngine`.
#[cfg(not(cpu_only))]
#[derive(Clone)]
pub struct ProMoELayerOffloadBinding {
    pub pinned_host_ptrs: Vec<usize>,
    pub slab_byte_lens: Vec<usize>,
    pub clean_offload_allowed: [u64; 4],
}

/// GPU-side HOBBIT + ProMoE double-buffered asynchronous PCIe 4.0 H2D offload engine.
/// Uses an independent non-blocking CUDA copy stream and 2 fixed small VRAM staging banks
/// so Tier-2 clean `HuffQ3` slabs transfer concurrently with Tier-1 + Shared Expert compute.
#[cfg(not(cpu_only))]
pub struct ProMoECleanOffloadEngine {
    copy_stream: CudaStream,
    staging_banks: [DeviceBuffer<u8>; 2],
    dma_ready_events: [CudaEvent; 2],
    compute_done_events: [CudaEvent; 2],
    bank_stride: usize,
    max_slots_per_bank: usize,
    bindings: Vec<ProMoELayerOffloadBinding>,
    pub total_h2d_bytes: u64,
    pub total_h2d_slabs: u64,
}

#[cfg(not(cpu_only))]
impl ProMoECleanOffloadEngine {
    pub fn new(
        max_slots_per_bank: usize,
        bank_stride: usize,
        bindings: Vec<ProMoELayerOffloadBinding>,
    ) -> Result<Self> {
        let slots = max_slots_per_bank.max(1);
        let stride = crate::w4m::align_up_usize(bank_stride.max(256), 256);
        let bank_bytes = slots
            .checked_mul(stride)
            .context("ProMoECleanOffloadEngine bank size overflow")?;
        let copy_stream = CudaStream::new_non_blocking()?;
        let staging_banks = [
            DeviceBuffer::alloc(bank_bytes)?,
            DeviceBuffer::alloc(bank_bytes)?,
        ];
        let dma_ready_events = [
            CudaEvent::new_disable_timing()?,
            CudaEvent::new_disable_timing()?,
        ];
        let compute_done_events = [
            CudaEvent::new_disable_timing()?,
            CudaEvent::new_disable_timing()?,
        ];
        Ok(Self {
            copy_stream,
            staging_banks,
            dma_ready_events,
            compute_done_events,
            bank_stride: stride,
            max_slots_per_bank: slots,
            bindings,
            total_h2d_bytes: 0,
            total_h2d_slabs: 0,
        })
    }

    pub fn bank_stride(&self) -> usize {
        self.bank_stride
    }

    /// Exact total VRAM bytes held by the 2 double-buffered staging banks.
    pub fn staging_vram_bytes(&self) -> usize {
        2 * self.max_slots_per_bank * self.bank_stride
    }

    /// Resolve the device pointer of an already-staged Tier-2 slab at `(bank, staging_slot)`.
    pub fn staged_slot_ptr(&self, bank: usize, staging_slot: usize) -> Result<*const u8> {
        if bank >= 2 || staging_slot >= self.max_slots_per_bank {
            bail!(
                "invalid ProMoE staged slot (bank={bank}, slot={staging_slot}, max={})",
                self.max_slots_per_bank
            );
        }
        Ok(unsafe { self.staging_banks[bank].as_ptr().add(staging_slot * self.bank_stride) })
    }

    /// Issue asynchronous PCIe 4.0 H2D DMA for Tier-2 clean offload experts into `staging_banks[bank]`.
    /// Immediately rejects any Tier-0 (`PrunedDead`) or disallowed expert ID before touching DMA.
    pub fn submit_tier2_async_h2d(
        &mut self,
        layer: usize,
        bank: usize,
        slot_experts: &[(usize, u16)],
    ) -> Result<Vec<(usize, *const u8)>> {
        if bank >= 2 || layer >= self.bindings.len() {
            bail!("ProMoECleanOffloadEngine invalid bank={bank} or layer={layer}");
        }
        self.copy_stream.wait_event(&self.compute_done_events[bank])?;
        let b = &self.bindings[layer];
        let bank_base = self.staging_banks[bank].as_ptr();
        let mut staged = Vec::with_capacity(slot_experts.len());

        for &(slot, eid) in slot_experts {
            if slot >= self.max_slots_per_bank {
                bail!("staging slot {slot} >= max_slots_per_bank {}", self.max_slots_per_bank);
            }
            let e_idx = eid as usize;
            let word = e_idx >> 6;
            if word >= 4 || ((b.clean_offload_allowed[word] >> (e_idx & 63)) & 1) == 0 {
                bail!(
                    "HARD INVARIANT VIOLATION: refusing Tier-0/disallowed DMA for expert ({layer}, {eid})"
                );
            }
            if e_idx >= b.pinned_host_ptrs.len() || e_idx >= b.slab_byte_lens.len() {
                bail!("expert ({layer}, {eid}) out of offload binding bounds");
            }
            let src = b.pinned_host_ptrs[e_idx] as *const std::ffi::c_void;
            let len = b.slab_byte_lens[e_idx];
            if src.is_null() || len == 0 || len > self.bank_stride {
                bail!(
                    "invalid Pinned-RAM offload slab for ({layer}, {eid}): ptr_null={}, len={len}, stride={}",
                    src.is_null(),
                    self.bank_stride
                );
            }
            let dst_ptr = unsafe { bank_base.add(slot * self.bank_stride) };
            check_rt(
                unsafe {
                    cudaMemcpyAsync(
                        dst_ptr as *mut std::ffi::c_void,
                        src,
                        len,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.copy_stream.raw(),
                    )
                },
                "ProMoECleanOffloadEngine H2D",
            )?;
            self.total_h2d_bytes += len as u64;
            self.total_h2d_slabs += 1;
            staged.push((slot, dst_ptr as *const u8));
        }

        self.dma_ready_events[bank].record(&self.copy_stream)?;
        // Mandatory Windows WDDM flush so Copy Engine starts immediately while Compute Stream runs Tier-1.
        let _ = self.copy_stream.query()?;
        Ok(staged)
    }

    pub fn wait_bank_on_compute(&self, bank: usize, compute_stream: &CudaStream) -> Result<()> {
        if bank >= 2 {
            bail!("invalid staging bank {bank}");
        }
        compute_stream.wait_event(&self.dma_ready_events[bank])
    }

    pub fn record_bank_consumed(&self, bank: usize, compute_stream: &CudaStream) -> Result<()> {
        if bank >= 2 {
            bail!("invalid staging bank {bank}");
        }
        self.compute_done_events[bank].record(compute_stream)
    }

    pub fn sync_copy_stream(&self) -> Result<()> {
        self.copy_stream.sync()
    }
}

#[cfg(all(test, not(cpu_only)))]
mod gpu_tests {
    use super::*;
    use crate::cuda_ffi::{check_rt, init_cuda_device, qwen4_any_codec_moe_fused_ws};

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u - 0.5) * 0.6
    }

    #[test]
    fn cuda_huff_q3_fixed_q3_and_promoe_async_overlap_match_reference() {
        use crate::codec::{
            f32_to_f16, fixed_uniform_huff_q3_lut, pack_huff_q3_expert_slab, HuffQ3SlabMeta,
        };
        use crate::cuda_ffi::{
            qwen4_fixed_slab_bytes, qwen4_huff_decode_matrix_i8, qwen4_promoe_compute_subset_ws,
            qwen4_unpack_huff_to_fixed_single, Qwen4MoeWorkspace, Qwen4ProMoESubsetIo,
            Qwen4ProMoESubsetParams,
        };
        use crate::w4m::{
            ExpertTier, ThreeTierExpertPlan, WeightCodec, GROUP_SIZE, TIER_PINNED_RAM_CLEAN_OFFLOAD,
            TIER_VRAM_RESIDENT,
        };

        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _dev = init_cuda_device(0).expect("CUDA device 0");
        let stream = CudaStream::new_non_blocking().unwrap();

        let hidden = 128usize;
        let inter = 128usize;
        let top_k = 4usize;
        let lut = fixed_uniform_huff_q3_lut();
        let d_lut = DeviceBuffer::from_slice(&lut).unwrap();

        let mut seed = 0x5656_1234_9999u64;
        let make_slab = |s: &mut u64, tier: u8| -> (Vec<i8>, Vec<u16>, Vec<i8>, Vec<u16>, Vec<u8>) {
            let gu_q: Vec<i8> = (0..2 * inter * hidden)
                .map(|_| ((lcg(s) * 10.0).round() as i8).clamp(-3, 3))
                .collect();
            let dn_q: Vec<i8> = (0..hidden * inter)
                .map(|_| ((lcg(s) * 10.0).round() as i8).clamp(-3, 3))
                .collect();
            let gu_sc: Vec<u16> = (0..2 * inter * (hidden / GROUP_SIZE))
                .map(|_| f32_to_f16(0.08 + lcg(s).abs() * 0.05))
                .collect();
            let dn_sc: Vec<u16> = (0..hidden * (inter / GROUP_SIZE))
                .map(|_| f32_to_f16(0.08 + lcg(s).abs() * 0.05))
                .collect();
            let slab = pack_huff_q3_expert_slab(
                &gu_q,
                &gu_sc,
                &dn_q,
                &dn_sc,
                HuffQ3SlabMeta {
                    hidden,
                    inter,
                    codebook_id: 0,
                    residence_tier: tier,
                },
            )
            .unwrap();
            (gu_q, gu_sc, dn_q, dn_sc, slab)
        };

        // Expert 0 = Tier-0 PrunedDead, Experts 1 & 2 = Tier-1 VRAM (FixedQ3),
        // Experts 3 & 4 = Tier-2 Pinned-RAM Clean Offload (HuffQ3).
        let (gu1, _, _, _, slab1) = make_slab(&mut seed, TIER_VRAM_RESIDENT);
        let (_, _, _, _, slab2) = make_slab(&mut seed, TIER_VRAM_RESIDENT);
        let (_, _, _, _, slab3) = make_slab(&mut seed, TIER_PINNED_RAM_CLEAN_OFFLOAD);
        let (_, _, _, _, slab4) = make_slab(&mut seed, TIER_PINNED_RAM_CLEAN_OFFLOAD);

        // 1. Verify GPU HuffQ3 (codec=32) matrix decode is 0-bit exact vs CPU.
        let hdr1: crate::w4m::ExpertSlabHeader = bytemuck::pod_read_unaligned(&slab1[..64]);
        let d_huff = DeviceBuffer::from_slice(
            &slab1[hdr1.gate_up_huff_off as usize..hdr1.gate_up_huff_off as usize + hdr1.gate_up_words as usize * 4],
        )
        .unwrap();
        let gu_offs_u32: Vec<u32> = (0..2 * inter)
            .map(|i| {
                let s = hdr1.gate_up_tile_offs_off as usize + i * 4;
                u32::from_le_bytes(slab1[s..s + 4].try_into().unwrap())
            })
            .collect();
        let d_offs = DeviceBuffer::from_slice(&gu_offs_u32).unwrap();
        let mut d_i8 = DeviceBuffer::<i8>::alloc(2 * inter * hidden).unwrap();
        check_rt(
            unsafe {
                qwen4_huff_decode_matrix_i8(
                    d_huff.as_ptr(),
                    std::ptr::null(),
                    d_lut.as_ptr(),
                    d_offs.as_ptr(),
                    std::ptr::null(),
                    d_i8.as_mut_ptr(),
                    (2 * inter) as i32,
                    hidden as i32,
                    WeightCodec::HuffQ3 as i32,
                    stream.raw(),
                )
            },
            "qwen4_huff_decode_matrix_i8(HuffQ3)",
        )
        .unwrap();
        stream.sync().unwrap();
        assert_eq!(d_i8.to_vec().unwrap(), gu1, "GPU HuffQ3 int8 decode must be 0-bit exact");

        // 2. Unpack Tier-1 experts 1 & 2 into VRAM FixedQ3 (codec=42).
        let fixed_q3_bytes = unsafe { qwen4_fixed_slab_bytes(42, hidden as i32, inter as i32) };
        assert_eq!(
            fixed_q3_bytes,
            crate::vram_guard::fixed_expert_slab_bytes(WeightCodec::FixedQ3, hidden, inter)
        );
        let d_src1 = DeviceBuffer::from_slice(&slab1).unwrap();
        let d_src2 = DeviceBuffer::from_slice(&slab2).unwrap();
        let mut d_fix1 = DeviceBuffer::<u8>::alloc(fixed_q3_bytes).unwrap();
        let mut d_fix2 = DeviceBuffer::<u8>::alloc(fixed_q3_bytes).unwrap();
        for (src, dst) in [(&d_src1, &mut d_fix1), (&d_src2, &mut d_fix2)] {
            check_rt(
                unsafe {
                    qwen4_unpack_huff_to_fixed_single(
                        src.as_ptr(),
                        dst.as_mut_ptr(),
                        d_lut.as_ptr(),
                        hidden as i32,
                        inter as i32,
                        stream.raw(),
                    )
                },
                "unpack HuffQ3 -> FixedQ3",
            )
            .unwrap();
        }
        stream.sync().unwrap();

        // 3. Place Tier-2 experts 3 & 4 in Pinned Host RAM ONLY (Tier-0 expert 0 is null & blocked).
        let max_huff = slab3.len().max(slab4.len());
        let stride = crate::w4m::align_up_usize(max_huff, 256);
        let mut pinned_pool = PinnedMappedBuffer::<u8>::alloc(2 * stride).unwrap();
        pinned_pool.as_mut_slice()[..slab3.len()].copy_from_slice(&slab3);
        pinned_pool.as_mut_slice()[stride..stride + slab4.len()].copy_from_slice(&slab4);
        let host_base = pinned_pool.host_ptr() as usize;

        let plan = ThreeTierExpertPlan::from_grids(
            vec![vec![
                ExpertTier::PrunedDead,
                ExpertTier::VramResident,
                ExpertTier::VramResident,
                ExpertTier::PinnedRamCleanOffload,
                ExpertTier::PinnedRamCleanOffload,
            ]],
            vec![vec![
                WeightCodec::PrunedDead,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
            ]],
        )
        .unwrap();

        let binding = ProMoELayerOffloadBinding {
            pinned_host_ptrs: vec![0, 0, 0, host_base, host_base + stride],
            slab_byte_lens: vec![0, 0, 0, slab3.len(), slab4.len()],
            clean_offload_allowed: plan.pinned_ram_offload_masks[0],
        };
        let mut offload = ProMoECleanOffloadEngine::new(top_k, stride, vec![binding]).unwrap();
        // Hard invariant: Tier-0 dead expert 0 MUST fail async H2D DMA submission!
        assert!(offload.submit_tier2_async_h2d(0, 0, &[(0, 0)]).is_err());

        // 4. Execute ProMoE Out-of-Order Overlap:
        //    top_experts = [1 (Tier1), 3 (Tier2), 2 (Tier1), 4 (Tier2)]
        let top_experts = [1i32, 3, 2, 4];
        let weights = [0.35f32, 0.25, 0.20, 0.20];
        let mut planner = ProMoEDoubleBufferPlanner::new(top_k);
        let sched = planner.plan_layer_overlap(0, &top_experts, &plan, stride).unwrap();
        assert_eq!(
            sched.phases,
            vec![
                ProMoEExecutionPhase::AsyncTier2Dma,
                ProMoEExecutionPhase::ComputeTier1AndShared,
                ProMoEExecutionPhase::WaitAndComputeTier2,
            ]
        );

        let x_host: Vec<f32> = (0..hidden).map(|_| lcg(&mut seed)).collect();
        let d_x = DeviceBuffer::from_slice(&x_host).unwrap();
        let d_w = DeviceBuffer::from_slice(&weights).unwrap();
        let mut d_y_overlap = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        let d_x_q8 = DeviceBuffer::<u8>::alloc((hidden / 32) * 40).unwrap();
        let d_h_q8 = DeviceBuffer::<u8>::alloc(top_k * (inter / 32) * 40).unwrap();
        let d_unpack = DeviceBuffer::<u8>::alloc(top_k * fixed_q3_bytes).unwrap();

        let ws = Qwen4MoeWorkspace {
            h_act: std::ptr::null_mut(),
            y_tmp: std::ptr::null_mut(),
            sh_gate: std::ptr::null_mut(),
            sh_up: std::ptr::null_mut(),
            sh_scale: std::ptr::null_mut(),
            router_logits: std::ptr::null_mut(),
            staging_base: std::ptr::null_mut(),
            staging_stride: 0,
            host_base: 0,
            host_end: 0,
            all_slab_sizes: std::ptr::null(),
            effective_ptrs: std::ptr::null_mut(),
            num_experts: 5,
            x_q8: d_x_q8.as_ptr() as *mut std::ffi::c_void,
            h_q8: d_h_q8.as_ptr() as *mut std::ffi::c_void,
            unpack_scratch: d_unpack.as_ptr() as *mut u8,
            unpack_stride: fixed_q3_bytes,
        };

        // Phase 1: Initiate async Tier-2 H2D DMA on independent copy_stream FIRST.
        let dma_pairs: Vec<(usize, u16)> = sched
            .pinned_dma_slots
            .iter()
            .map(|t| (t.staging_slot, t.expert_id))
            .collect();
        let _ = offload
            .submit_tier2_async_h2d(0, sched.bank, &dma_pairs)
            .unwrap();
        let mut eff_ptrs_host = [0u64; 4];
        eff_ptrs_host[0] = d_fix1.as_ptr() as u64;
        eff_ptrs_host[2] = d_fix2.as_ptr() as u64;
        for t in sched.prefetched_hit_slots.iter().chain(sched.pinned_dma_slots.iter()) {
            eff_ptrs_host[t.topk_slot] = offload.staged_slot_ptr(t.bank, t.staging_slot).unwrap() as u64;
        }
        let d_eff_ptrs = DeviceBuffer::from_slice(&eff_ptrs_host).unwrap();
        // Ensure legacy-default-stream H2D copies (`DeviceBuffer::from_slice`) complete before
        // non-blocking `stream` reads `d_x`/`d_w`/`d_eff_ptrs` under concurrent GPU test load.
        check_rt(
            unsafe { crate::cuda_ffi::cudaStreamSynchronize(std::ptr::null_mut()) },
            "sync default stream before ProMoE overlap",
        )
        .unwrap();

        let io = Qwen4ProMoESubsetIo {
            x: d_x.as_ptr(),
            top_weights: d_w.as_ptr(),
            eff_ptrs: d_eff_ptrs.as_ptr().cast(),
            codebooks_lut: d_lut.as_ptr(),
            y_out: d_y_overlap.as_mut_ptr(),
        };

        // Phase 2: Compute Tier-1 VRAM experts immediately on compute stream while DMA runs.
        check_rt(
            unsafe {
                qwen4_promoe_compute_subset_ws(
                    io,
                    ws,
                    Qwen4ProMoESubsetParams {
                        slot_mask: sched.vram_slot_mask,
                        unpack_first: 0,
                        overwrite: 1,
                        quantize_x: 1,
                        hidden: hidden as i32,
                        inter: inter as i32,
                        top_k: top_k as i32,
                    },
                    stream.raw(),
                )
            },
            "ProMoE Phase 2 Tier-1 compute",
        )
        .unwrap();

        // Phase 3: Wait for copy_stream events on ALL referenced banks, unpack & accumulate Tier-2.
        for &bank in &sched.wait_banks {
            offload.wait_bank_on_compute(bank, &stream).unwrap();
        }
        check_rt(
            unsafe {
                qwen4_promoe_compute_subset_ws(
                    io,
                    ws,
                    Qwen4ProMoESubsetParams {
                        slot_mask: sched.offload_slot_mask,
                        unpack_first: 1,
                        overwrite: 0,
                        quantize_x: 0,
                        hidden: hidden as i32,
                        inter: inter as i32,
                        top_k: top_k as i32,
                    },
                    stream.raw(),
                )
            },
            "ProMoE Phase 3 Tier-2 accumulate",
        )
        .unwrap();
        for &bank in &sched.wait_banks {
            offload.record_bank_consumed(bank, &stream).unwrap();
        }
        stream.sync().unwrap();
        let y_overlap = d_y_overlap.to_vec().unwrap();

        // Compare against reference single-pass HuffQ3 fused MoE on GPU.
        let d_s3 = DeviceBuffer::from_slice(&slab3).unwrap();
        let d_s4 = DeviceBuffer::from_slice(&slab4).unwrap();
        let all_ref_ptrs = [
            0u64,
            d_src1.as_ptr() as u64,
            d_src2.as_ptr() as u64,
            d_s3.as_ptr() as u64,
            d_s4.as_ptr() as u64,
        ];
        let d_ref_ptrs = DeviceBuffer::from_slice(&all_ref_ptrs).unwrap();
        let d_top_ids = DeviceBuffer::from_slice(&top_experts).unwrap();
        check_rt(
            unsafe { crate::cuda_ffi::cudaStreamSynchronize(std::ptr::null_mut()) },
            "sync default stream before reference HuffQ3 MoE",
        )
        .unwrap();
        let mut d_y_ref = DeviceBuffer::<f32>::alloc(hidden).unwrap();
        let d_h_act_ref = DeviceBuffer::<f32>::alloc(top_k * inter).unwrap();
        let d_y_tmp_ref = DeviceBuffer::<f32>::alloc(top_k * hidden).unwrap();
        let ref_ws = Qwen4MoeWorkspace {
            h_act: d_h_act_ref.as_ptr().cast_mut(),
            y_tmp: d_y_tmp_ref.as_ptr().cast_mut(),
            sh_gate: std::ptr::null_mut(),
            sh_up: std::ptr::null_mut(),
            sh_scale: std::ptr::null_mut(),
            staging_base: std::ptr::null_mut(),
            staging_stride: 0,
            all_slab_sizes: std::ptr::null(),
            effective_ptrs: std::ptr::null_mut(),
            host_base: 0,
            host_end: 0,
            num_experts: 5,
            x_q8: std::ptr::null_mut(),
            h_q8: std::ptr::null_mut(),
            unpack_scratch: std::ptr::null_mut(),
            unpack_stride: 0,
            router_logits: std::ptr::null_mut(),
        };
        check_rt(
            unsafe {
                qwen4_any_codec_moe_fused_ws(
                    d_x.as_ptr(),
                    d_top_ids.as_ptr(),
                    d_w.as_ptr(),
                    d_ref_ptrs.as_ptr().cast(),
                    d_lut.as_ptr(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    d_y_ref.as_mut_ptr(),
                    ref_ws,
                    0,
                    1,
                    hidden as i32,
                    inter as i32,
                    top_k as i32,
                    stream.raw(),
                )
            },
            "reference HuffQ3 MoE",
        )
        .unwrap();
        stream.sync().unwrap();
        let y_ref = d_y_ref.to_vec().unwrap();

        // BlockQ8_1 __dp4a vs FP32 reference has tiny activation-quantization error (~1e-2 relative).
        let mut max_diff = 0.0f32;
        let mut max_ref = 1e-6f32;
        for (&a, &b) in y_overlap.iter().zip(&y_ref) {
            assert!(a.is_finite() && b.is_finite());
            max_diff = max_diff.max((a - b).abs());
            max_ref = max_ref.max(b.abs());
        }
        let rel_err = max_diff / max_ref;
        assert!(
            rel_err < 0.03,
            "ProMoE overlapped FixedQ3+HuffQ3 diverged from reference: max_diff={max_diff}, rel_err={rel_err}"
        );
        assert_eq!(offload.total_h2d_slabs, 2);
        assert_eq!(planner.stats.overlap_layers, 1);
        assert_eq!(planner.stats.vram_hits, 2);
        assert_eq!(planner.stats.pinned_dma_fetches, 2);
        println!(
            "[Arch56 ProMoE+HOBBIT CUDA] rel_err={rel_err:.5} h2d_slabs={} h2d_bytes={}",
            offload.total_h2d_slabs, offload.total_h2d_bytes
        );
    }
}

#[cfg(test)]
mod promoe_cpu_tests {
    use super::*;
    use crate::w4m::{ExpertTier, ThreeTierExpertPlan, WeightCodec};

    fn sample_three_tier_plan() -> ThreeTierExpertPlan {
        // 2 layers x 9 experts:
        //   0, 1 = Tier-0 PrunedDead (behavioral refusal/drift pruned - NEVER load or fetch!)
        //   2, 3, 4 = Tier-1 VRAM Resident (mixed Q5/Q4/Q3)
        //   5, 6, 7, 8 = Tier-2 Pinned-RAM Clean Offload (HuffQ3)
        let tiers = vec![
            vec![
                ExpertTier::PrunedDead,
                ExpertTier::PrunedDead,
                ExpertTier::VramResident,
                ExpertTier::VramResident,
                ExpertTier::VramResident,
                ExpertTier::PinnedRamCleanOffload,
                ExpertTier::PinnedRamCleanOffload,
                ExpertTier::PinnedRamCleanOffload,
                ExpertTier::PinnedRamCleanOffload,
            ];
            2
        ];
        let codecs = vec![
            vec![
                WeightCodec::PrunedDead,
                WeightCodec::PrunedDead,
                WeightCodec::HuffQ5MagSign,
                WeightCodec::HuffQ4,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
                WeightCodec::HuffQ3,
            ];
            2
        ];
        ThreeTierExpertPlan::from_grids(tiers, codecs).unwrap()
    }

    #[test]
    fn cpu_promoe_out_of_order_overlap_double_buffer_and_mtp_prefetch() {
        let plan = sample_three_tier_plan();
        let mut planner = ProMoEDoubleBufferPlanner::new(4);

        // Step 1: Layer 0 hits mixed Tier-1 (2, 3) + Tier-2 (5, 6) -> async DMA before Tier-1 compute!
        let s0 = planner.plan_layer_overlap(0, &[2, 5, 3, 6], &plan, 840_000).unwrap();
        assert_eq!(s0.bank, 0);
        assert_eq!(planner.active_bank(), 1);
        assert_eq!(
            s0.phases,
            vec![
                ProMoEExecutionPhase::AsyncTier2Dma,
                ProMoEExecutionPhase::ComputeTier1AndShared,
                ProMoEExecutionPhase::WaitAndComputeTier2,
            ]
        );
        assert_eq!(s0.vram_slot_mask, 0b0101);
        assert_eq!(s0.offload_slot_mask, 0b1010);
        assert_eq!(
            s0.pinned_dma_slots,
            vec![
                PlannedSlotTransfer { topk_slot: 1, expert_id: 5, bank: 0, staging_slot: 0 },
                PlannedSlotTransfer { topk_slot: 3, expert_id: 6, bank: 0, staging_slot: 1 },
            ]
        );
        assert_eq!(s0.wait_banks, vec![0]);

        // Step 2: Repeated blk.40 MTP lookahead into standby bank 0 allocates monotonic slots (never overwrites slot 0!).
        // First prefetch expert 7 for layer 1, then prefetch expert 5 for layer 1 -> distinct slots!
        let prefetched_a = planner.enqueue_mtp_lookahead(1, &[0, 4, 7], &plan).unwrap();
        assert_eq!(
            prefetched_a,
            vec![StagedExpertSlot { layer: 1, expert_id: 7, bank: 0, staging_slot: 2 }]
        );
        let prefetched_b = planner.enqueue_mtp_lookahead(1, &[5], &plan).unwrap();
        assert_eq!(
            prefetched_b,
            vec![StagedExpertSlot { layer: 1, expert_id: 5, bank: 0, staging_slot: 3 }]
        );
        assert_eq!(planner.stats.tier0_rejected, 1);
        assert_eq!(planner.stats.mtp_prefetch_issued, 2);

        // Step 3: Layer 1 executes on active bank 1 with [4 (Tier-1), 7 (hit in standby bank 0!), 6 (miss -> bank 1)].
        // wait_banks MUST include BOTH bank 0 (for prefetched hit 7) AND bank 1 (for new DMA miss 6)!
        let s1 = planner.plan_layer_overlap(1, &[4, 7, 6], &plan, 840_000).unwrap();
        assert_eq!(s1.bank, 1);
        assert_eq!(
            s1.prefetched_hit_slots,
            vec![PlannedSlotTransfer { topk_slot: 1, expert_id: 7, bank: 0, staging_slot: 2 }]
        );
        assert_eq!(
            s1.pinned_dma_slots,
            vec![PlannedSlotTransfer { topk_slot: 2, expert_id: 6, bank: 1, staging_slot: 0 }]
        );
        assert_eq!(s1.wait_banks, vec![0, 1]);
        assert_eq!(planner.stats.mtp_prefetch_hits, 1);

        // Step 4: Layer 1 runs on active bank 0 where expert 5 is staged at slot 3,
        // plus true miss expert 8 -> slot 3 MUST be preserved and miss 8 placed at slot 0 (zero collision!).
        let s2 = planner.plan_layer_overlap(1, &[5, 8], &plan, 840_000).unwrap();
        assert_eq!(s2.bank, 0);
        assert_eq!(
            s2.prefetched_hit_slots,
            vec![PlannedSlotTransfer { topk_slot: 0, expert_id: 5, bank: 0, staging_slot: 3 }]
        );
        assert_eq!(
            s2.pinned_dma_slots,
            vec![PlannedSlotTransfer { topk_slot: 1, expert_id: 8, bank: 0, staging_slot: 0 }]
        );
        assert_eq!(s2.wait_banks, vec![0]);

        // Step 5: Hard Tier-0 never-resurrect invariant: routing to pruned expert 1 MUST fail!
        assert!(planner.plan_layer_overlap(0, &[2, 1], &plan, 840_000).is_err());
        assert_eq!(planner.stats.tier0_rejected, 2);
    }

    #[test]
    fn parallel_4t_nvme_loader_rejects_tier0_pruned_dead_experts() {
        use crate::w4m::{
            build_synthetic_three_tier_w4m_bytes, W4mFile,
        };
        let bytes = build_synthetic_three_tier_w4m_bytes().unwrap();
        let tmp = std::env::temp_dir().join("wife_test_tier0_4t_loader.w4m");
        std::fs::write(&tmp, &bytes).unwrap();
        let w4m = W4mFile::open(&tmp).unwrap();

        // Expert (0, 0) is Tier-0 PrunedDead -> MUST be rejected!
        let err = load_expert_slabs_parallel_4t(&tmp, &w4m, &[(0, 0)], DEFAULT_GAP_MERGE_BYTES);
        assert!(err.is_err(), "Tier-0 PrunedDead expert MUST be rejected by load_expert_slabs_parallel_4t");

        // Mixed request containing Tier-1 (0, 1) and Tier-0 (0, 0) -> MUST be rejected!
        let err_mix = load_expert_slabs_parallel_4t(&tmp, &w4m, &[(0, 1), (0, 0)], DEFAULT_GAP_MERGE_BYTES);
        assert!(err_mix.is_err());

        // Tier-1 (0, 1) and Tier-2 (0, 2) clean experts -> MUST succeed!
        let (slabs, bytes_read) =
            load_expert_slabs_parallel_4t(&tmp, &w4m, &[(0, 1), (0, 2)], DEFAULT_GAP_MERGE_BYTES).unwrap();
        assert_eq!(slabs.len(), 2);
        assert!(!slabs[0].is_empty() && !slabs[1].is_empty());
        assert!(bytes_read > 0);
        let _ = std::fs::remove_file(&tmp);
    }
}
