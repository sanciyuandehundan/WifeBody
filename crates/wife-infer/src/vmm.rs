//! CUDA `cuMem` Virtual Memory Management (VMM) 2 MiB physical chunk pool.
//!
//! Replaces `cudaMalloc/cudaFree` so Windows WDDM immediately returns released
//! physical VRAM pages to the OS / 3A games on `Daily -> Game` mode switch.

#[cfg(not(cpu_only))]
use anyhow::{bail, Result};
#[cfg(not(cpu_only))]
use parking_lot::Mutex;

#[cfg(not(cpu_only))]
use crate::cuda_ffi::{
    check_cu, cuMemAddressFree, cuMemAddressReserve, cuMemCreate, cuMemGetAllocationGranularity,
    cuMemGetInfo_v2, cuMemMap, cuMemRelease, cuMemSetAccess, cuMemUnmap, init_cuda_device,
    CUdeviceptr, CUmemAccessDesc, CUmemAllocFlags, CUmemAllocationProp,
    CUmemGenericAllocationHandle, CUmemLocation,
};

pub const VMM_CHUNK_BYTES: usize = 2 * 1024 * 1024; // 2 MiB granularity

#[inline]
pub fn align_up_chunk(bytes: usize, granularity: usize) -> usize {
    let g = granularity.max(VMM_CHUNK_BYTES);
    bytes.div_ceil(g).saturating_mul(g)
}

#[cfg(not(cpu_only))]
#[inline]
fn checked_align_up_chunk(bytes: usize, granularity: usize) -> Result<usize> {
    let g = granularity.max(VMM_CHUNK_BYTES);
    bytes
        .div_ceil(g)
        .checked_mul(g)
        .ok_or_else(|| anyhow::anyhow!("VMM size overflow aligning {bytes} to {g}"))
}

#[cfg(not(cpu_only))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkState {
    Unmapped,
    MappedNoAccess,
    Active,
}

/// Low-level VMM driver operations abstracted for deterministic failure injection tests.
#[cfg(not(cpu_only))]
pub trait VmmOps: Send + Sync {
    fn init_device(&self, device: i32) -> Result<()>;
    fn create(&self, size: usize, device: i32) -> Result<CUmemGenericAllocationHandle>;
    fn map(
        &self,
        addr: CUdeviceptr,
        size: usize,
        handle: CUmemGenericAllocationHandle,
    ) -> Result<()>;
    fn set_access(&self, addr: CUdeviceptr, size: usize, device: i32) -> Result<()>;
    fn unmap(&self, addr: CUdeviceptr, size: usize) -> Result<()>;
    fn release(&self, handle: CUmemGenericAllocationHandle) -> Result<()>;
    fn address_free(&self, addr: CUdeviceptr, size: usize) -> Result<()>;
}

#[cfg(not(cpu_only))]
pub struct CudaVmmOps;

#[cfg(not(cpu_only))]
impl VmmOps for CudaVmmOps {
    fn init_device(&self, device: i32) -> Result<()> {
        init_cuda_device(device).map(|_| ())
    }

    fn create(&self, size: usize, device: i32) -> Result<CUmemGenericAllocationHandle> {
        let prop = CUmemAllocationProp {
            type_: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
            requested_handle_types: 0,
            location: CUmemLocation {
                type_: 1,
                id: device,
            },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: CUmemAllocFlags::default(),
        };
        let mut handle: CUmemGenericAllocationHandle = 0;
        check_cu(unsafe { cuMemCreate(&mut handle, size, &prop, 0) }, "cuMemCreate")?;
        Ok(handle)
    }

    fn map(
        &self,
        addr: CUdeviceptr,
        size: usize,
        handle: CUmemGenericAllocationHandle,
    ) -> Result<()> {
        check_cu(unsafe { cuMemMap(addr, size, 0, handle, 0) }, "cuMemMap")
    }

    fn set_access(&self, addr: CUdeviceptr, size: usize, device: i32) -> Result<()> {
        let access = CUmemAccessDesc {
            location: CUmemLocation {
                type_: 1,
                id: device,
            },
            flags: 3, // PROT_READWRITE
        };
        check_cu(
            unsafe { cuMemSetAccess(addr, size, &access, 1) },
            "cuMemSetAccess",
        )
    }

    fn unmap(&self, addr: CUdeviceptr, size: usize) -> Result<()> {
        check_cu(unsafe { cuMemUnmap(addr, size) }, "cuMemUnmap")
    }

    fn release(&self, handle: CUmemGenericAllocationHandle) -> Result<()> {
        check_cu(unsafe { cuMemRelease(handle) }, "cuMemRelease")
    }

    fn address_free(&self, addr: CUdeviceptr, size: usize) -> Result<()> {
        check_cu(unsafe { cuMemAddressFree(addr, size) }, "cuMemAddressFree")
    }
}

/// Residual VMM resources preserved when `Drop` encounters driver cleanup failures.
#[cfg(not(cpu_only))]
#[derive(Clone, Debug)]
pub struct ResidualVmmResource {
    pub device: i32,
    pub va_base: CUdeviceptr,
    pub va_reserved_bytes: usize,
    pub granularity: usize,
    pub mapped_chunk_indices: Vec<usize>,
    pub pending_handles: Vec<CUmemGenericAllocationHandle>,
    pub last_error: String,
}

#[cfg(not(cpu_only))]
static RESIDUAL_VMM_CLEANUP: Mutex<Vec<ResidualVmmResource>> = Mutex::new(Vec::new());

/// Drain any residual VMM cleanup records deferred by failed `Drop::drop` calls.
#[cfg(not(cpu_only))]
pub fn take_residual_vmm_cleanup() -> Vec<ResidualVmmResource> {
    std::mem::take(&mut *RESIDUAL_VMM_CLEANUP.lock())
}

#[cfg(not(cpu_only))]
pub struct VmmPool {
    device: i32,
    granularity: usize,
    va_base: CUdeviceptr,
    va_reserved_bytes: usize,
    chunks: Vec<ChunkState>,
    // Nested expert pools release the entire Daily-only range together.
    tier_boundary: Option<usize>,
    mapped_tail: Option<std::ops::Range<usize>>,
    pending_release: Vec<CUmemGenericAllocationHandle>,
    mapped_bytes: usize,
    ops: Box<dyn VmmOps>,
}

#[cfg(not(cpu_only))]
unsafe impl Send for VmmPool {}
#[cfg(not(cpu_only))]
unsafe impl Sync for VmmPool {}

#[cfg(not(cpu_only))]
impl VmmPool {
    pub fn reserve(device_ordinal: i32, max_bytes: usize) -> Result<Self> {
        Self::reserve_with_chunk(device_ordinal, max_bytes, VMM_CHUNK_BYTES)
    }

    /// Reserve a VMM virtual address range using at least `min_chunk_bytes` physical granularity.
    /// Larger chunks (e.g., 64 MiB for multi-GiB expert pools) drastically cut Windows WDDM
    /// `cuMemCreate`/`cuMemUnmap` kernel overhead during `Daily <-> Game` switches.
    pub fn reserve_with_chunk(
        device_ordinal: i32,
        max_bytes: usize,
        min_chunk_bytes: usize,
    ) -> Result<Self> {
        let device = init_cuda_device(device_ordinal)?;
        let prop = CUmemAllocationProp {
            type_: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
            requested_handle_types: 0,
            location: CUmemLocation {
                type_: 1,
                id: device,
            },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: CUmemAllocFlags::default(),
        };
        let mut granularity = 0usize;
        check_cu(
            unsafe { cuMemGetAllocationGranularity(&mut granularity, &prop, 1) },
            "cuMemGetAllocationGranularity",
        )?;
        let min_g = granularity.max(VMM_CHUNK_BYTES);
        let req = min_chunk_bytes.max(min_g);
        let gran = checked_align_up_chunk(req, min_g)?;
        let va_reserved_bytes = checked_align_up_chunk(max_bytes, gran)?;
        if va_reserved_bytes == 0 {
            bail!("invalid VMM reservation: 0 bytes");
        }
        // Pass alignment = 0 so CUDA chooses the default VA alignment (a physical chunk size
        // such as 6 MiB need not be a power of two and is invalid as VA alignment).
        let mut va_base: CUdeviceptr = 0;
        check_cu(
            unsafe { cuMemAddressReserve(&mut va_base, va_reserved_bytes, 0, 0, 0) },
            "cuMemAddressReserve",
        )?;
        let n_chunks = va_reserved_bytes / gran;
        Ok(Self {
            device,
            granularity: gran,
            va_base,
            va_reserved_bytes,
            chunks: vec![ChunkState::Unmapped; n_chunks],
            tier_boundary: None,
            mapped_tail: None,
            pending_release: Vec::new(),
            mapped_bytes: 0,
            ops: Box::new(CudaVmmOps),
        })
    }

    /// Construct a `VmmPool` over an existing VA range with a custom `VmmOps` backend.
    pub fn from_raw_with_ops(
        device: i32,
        granularity: usize,
        va_base: CUdeviceptr,
        va_reserved_bytes: usize,
        ops: Box<dyn VmmOps>,
    ) -> Result<Self> {
        if granularity == 0 || va_reserved_bytes == 0 || va_reserved_bytes % granularity != 0 {
            bail!(
                "invalid raw VmmPool geometry: gran={granularity}, reserved={va_reserved_bytes}"
            );
        }
        let n_chunks = va_reserved_bytes / granularity;
        Ok(Self {
            device,
            granularity,
            va_base,
            va_reserved_bytes,
            chunks: vec![ChunkState::Unmapped; n_chunks],
            tier_boundary: None,
            mapped_tail: None,
            pending_release: Vec::new(),
            mapped_bytes: 0,
            ops,
        })
    }

    #[cfg(test)]
    pub(crate) fn plan_nested_tail(&mut self, game_bytes: usize) {
        debug_assert_eq!(self.mapped_bytes, 0);
        debug_assert_eq!(game_bytes % self.granularity, 0);
        self.tier_boundary = Some(game_bytes / self.granularity);
    }

    pub(crate) fn independently_trimmable(&self) -> bool {
        self.tier_boundary.is_none()
    }

    pub fn granularity(&self) -> usize {
        self.granularity
    }

    pub fn va_base(&self) -> CUdeviceptr {
        self.va_base
    }

    pub fn reserved_bytes(&self) -> usize {
        self.va_reserved_bytes
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    pub fn pending_handle_count(&self) -> usize {
        self.pending_release.len()
    }

    pub fn query_vram_info() -> Result<(usize, usize)> {
        let mut free = 0usize;
        let mut total = 0usize;
        check_cu(
            unsafe { cuMemGetInfo_v2(&mut free, &mut total) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free, total))
    }

    fn active_prefix_chunks(&self) -> usize {
        self.chunks
            .iter()
            .take_while(|&&s| s == ChunkState::Active)
            .count()
    }

    fn sync_mapped_bytes(&mut self) {
        self.mapped_bytes = self.active_prefix_chunks() * self.granularity;
    }

    fn release_handles_collect(&mut self, errs: &mut Vec<String>) {
        let mut remaining = Vec::new();
        for &h in self.pending_release.iter().rev() {
            if let Err(e) = self.ops.release(h) {
                errs.push(format!("cuMemRelease({h:#x}) failed: {e}"));
                remaining.push(h);
            }
        }
        remaining.reverse();
        self.pending_release = remaining;
    }

    fn release_handles(&mut self) -> Result<()> {
        let mut errs = Vec::new();
        self.release_handles_collect(&mut errs);
        if errs.is_empty() {
            Ok(())
        } else {
            bail!("{}", errs.join("; "))
        }
    }

    fn unmap_from_chunk_collect(
        &mut self,
        start_chunk: usize,
        stop_on_error: bool,
        errs: &mut Vec<String>,
    ) {
        // Coalesce contiguous mapped runs into a single cuMemUnmap syscall to cut WDDM overhead.
        // Fall back to chunk-by-chunk unmap only if a bulk call fails.
        if let Some(tail) = self.mapped_tail.clone().filter(|r| start_chunk < r.end) {
            if start_chunk > tail.start {
                errs.push("partial unmap inside a nested expert allocation".to_owned());
                return;
            }
            let addr = self.va_base + (tail.start * self.granularity) as u64;
            if let Err(err) = self.ops.unmap(addr, tail.len() * self.granularity) {
                errs.push(format!("unmapping nested expert allocation failed: {err}"));
                self.sync_mapped_bytes();
                return;
            }
            self.chunks[tail].fill(ChunkState::Unmapped);
            self.mapped_tail = None;
            self.sync_mapped_bytes();
        }
        let mut end = self.chunks.len();
        while end > start_chunk {
            while end > start_chunk && self.chunks[end - 1] == ChunkState::Unmapped {
                end -= 1;
            }
            if end <= start_chunk {
                break;
            }
            let mut run_start = end;
            while run_start > start_chunk && self.chunks[run_start - 1] != ChunkState::Unmapped {
                run_start -= 1;
            }
            let run_len = end - run_start;
            let addr = self.va_base + (run_start * self.granularity) as u64;
            let bytes = run_len * self.granularity;
            if run_len > 1 {
                match self.ops.unmap(addr, bytes) {
                    Ok(()) => {
                        for idx in run_start..end {
                            self.chunks[idx] = ChunkState::Unmapped;
                        }
                        end = run_start;
                        continue;
                    }
                    Err(e) if stop_on_error => {
                        errs.push(format!(
                            "cuMemUnmap(chunks {run_start}..{end}) failed: {e}"
                        ));
                        self.sync_mapped_bytes();
                        return;
                    }
                    Err(_) => {
                        // Best-effort close path: fall through to chunk-by-chunk unmap.
                    }
                }
            }
            for idx in (run_start..end).rev() {
                if self.chunks[idx] != ChunkState::Unmapped {
                    let caddr = self.va_base + (idx * self.granularity) as u64;
                    match self.ops.unmap(caddr, self.granularity) {
                        Ok(()) => {
                            self.chunks[idx] = ChunkState::Unmapped;
                        }
                        Err(e) => {
                            errs.push(format!("cuMemUnmap(chunk {idx}) failed: {e}"));
                            if stop_on_error {
                                self.sync_mapped_bytes();
                                return;
                            }
                        }
                    }
                }
            }
            end = run_start;
        }
        self.sync_mapped_bytes();
    }

    /// Grow or shrink physically mapped memory at the tail to cover `target_bytes`.
    pub fn resize_mapped(&mut self, target_bytes: usize) -> Result<usize> {
        self.ops.init_device(self.device)?;
        self.release_handles()?;

        if target_bytes == 0 {
            self.unmap_from_chunk(0)?;
            return Ok(0);
        }
        let aligned = checked_align_up_chunk(target_bytes, self.granularity)?;
        if aligned > self.va_reserved_bytes {
            bail!(
                "VmmPool resize overflow: requested {aligned} > reserved {}",
                self.va_reserved_bytes
            );
        }
        let target_chunks = aligned / self.granularity;

        // First shrink any chunks at or past `target_chunks` (both Active and MappedNoAccess).
        if target_chunks < self.chunks.len() {
            self.unmap_from_chunk(target_chunks)?;
        }

        // Resolve any residual MappedNoAccess chunks within `0..target_chunks`:
        // retry SetAccess before ever counting them as Active/mapped_bytes.
        for idx in 0..target_chunks {
            if self.chunks[idx] == ChunkState::MappedNoAccess {
                let addr = self.va_base + (idx * self.granularity) as u64;
                match self.ops.set_access(addr, self.granularity, self.device) {
                    Ok(()) => {
                        self.chunks[idx] = ChunkState::Active;
                        self.sync_mapped_bytes();
                    }
                    Err(acc_err) => {
                        let mut errs = vec![format!(
                            "residual chunk {idx} SetAccess failed: {acc_err}"
                        )];
                        self.unmap_from_chunk_collect(idx, false, &mut errs);
                        bail!("{}", errs.join("; "));
                    }
                }
            }
        }

        let prior = self.active_prefix_chunks();
        for idx in 0..target_chunks {
            if self.chunks[idx] != ChunkState::Unmapped {
                continue;
            }
            // Map the suffix once. A separate driver allocation per 64 MiB
            // forces WDDM to retire dozens of handles during one tier switch.
            let end = if self.tier_boundary == Some(idx)
                && self.chunks[idx..target_chunks].iter().all(|state| *state == ChunkState::Unmapped)
            {
                target_chunks
            } else {
                idx + 1
            };
            let bytes = (end - idx) * self.granularity;
            let handle = match self.ops.create(bytes, self.device) {
                Ok(h) => h,
                Err(err) => {
                    let mut errs = vec![format!("chunk {idx} Create failed: {err}")];
                    self.unmap_from_chunk_collect(prior, false, &mut errs);
                    bail!("{}", errs.join("; "));
                }
            };
            let addr = self.va_base + (idx * self.granularity) as u64;

            if let Err(map_err) = self.ops.map(addr, bytes, handle) {
                let mut errs = vec![format!("chunk {idx} Map failed: {map_err}")];
                if let Err(rel_err) = self.ops.release(handle) {
                    errs.push(format!("chunk {idx} immediate Release failed: {rel_err}"));
                    self.pending_release.push(handle);
                }
                self.unmap_from_chunk_collect(prior, false, &mut errs);
                bail!("{}", errs.join("; "));
            }

            // Mapping succeeded, but access is NOT granted yet; do NOT count in mapped_bytes.
            self.chunks[idx..end].fill(ChunkState::MappedNoAccess);
            if end > idx + 1 {
                self.mapped_tail = Some(idx..end);
            }

            // Release the creation reference immediately (the mapping holds its own ref).
            if let Err(rel_err) = self.ops.release(handle) {
                let mut errs = vec![format!("chunk {idx} post-Map Release failed: {rel_err}")];
                self.pending_release.push(handle);
                self.unmap_from_chunk_collect(prior, false, &mut errs);
                bail!("{}", errs.join("; "));
            }

            if let Err(acc_err) = self.ops.set_access(addr, bytes, self.device) {
                let mut errs = vec![format!("chunk {idx} SetAccess failed: {acc_err}")];
                self.unmap_from_chunk_collect(prior, false, &mut errs);
                bail!("{}", errs.join("; "));
            }

            self.chunks[idx..end].fill(ChunkState::Active);
            self.sync_mapped_bytes();
        }

        self.sync_mapped_bytes();
        Ok(self.mapped_bytes)
    }

    /// Immediately unmap and physically release chunks `[start_chunk..end]`.
    /// Stops on the first unmap error so the active prefix remains contiguous.
    pub fn unmap_from_chunk(&mut self, start_chunk: usize) -> Result<()> {
        let mut errs = Vec::new();
        self.unmap_from_chunk_collect(start_chunk, true, &mut errs);
        if errs.is_empty() {
            Ok(())
        } else {
            bail!("{}", errs.join("; "))
        }
    }

    /// Retryable explicit cleanup: releases pending handles, unmaps every mapped chunk,
    /// and frees the VA range only after all handles and mappings are confirmed released.
    pub fn close(&mut self) -> Result<()> {
        let mut errs = Vec::new();
        if let Err(e) = self.ops.init_device(self.device) {
            errs.push(format!("init_cuda_device({}) failed: {e}", self.device));
        }
        self.release_handles_collect(&mut errs);
        self.unmap_from_chunk_collect(0, false, &mut errs);

        let any_mapped = self.chunks.iter().any(|&s| s != ChunkState::Unmapped);
        if !any_mapped && self.pending_release.is_empty() && self.va_base != 0 {
            match self.ops.address_free(self.va_base, self.va_reserved_bytes) {
                Ok(()) => {
                    self.va_base = 0;
                    self.va_reserved_bytes = 0;
                }
                Err(e) => {
                    errs.push(format!("cuMemAddressFree failed: {e}"));
                }
            }
        }
        self.sync_mapped_bytes();
        if errs.is_empty() {
            Ok(())
        } else {
            bail!("{}", errs.join("; "))
        }
    }
}

#[cfg(not(cpu_only))]
impl Drop for VmmPool {
    fn drop(&mut self) {
        if let Err(err) = self.close() {
            let mapped_chunk_indices: Vec<usize> = self
                .chunks
                .iter()
                .enumerate()
                .filter_map(|(i, &s)| (s != ChunkState::Unmapped).then_some(i))
                .collect();
            if !mapped_chunk_indices.is_empty()
                || !self.pending_release.is_empty()
                || self.va_base != 0
            {
                let msg = format!("{err:#}");
                eprintln!("[vmm] VmmPool drop cleanup incomplete (queued for retry): {msg}");
                RESIDUAL_VMM_CLEANUP.lock().push(ResidualVmmResource {
                    device: self.device,
                    va_base: self.va_base,
                    va_reserved_bytes: self.va_reserved_bytes,
                    granularity: self.granularity,
                    mapped_chunk_indices,
                    pending_handles: self.pending_release.clone(),
                    last_error: msg,
                });
            }
        }
    }
}

#[cfg(all(test, not(cpu_only)))]
mod tests {
    use super::*;
    use crate::cuda_ffi::{cudaMemcpy, CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE};

    #[test]
    fn vmm_2mb_alloc_rw_shrink_release_no_leak() {
        let _g = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut pool = VmmPool::reserve(0, 16 * VMM_CHUNK_BYTES).expect("VMM reserve failed");
        assert!(pool.granularity() >= VMM_CHUNK_BYTES);
        assert!(pool.resize_mapped(usize::MAX).is_err());
        assert_eq!(pool.mapped_bytes(), 0);

        let (free_before, _total) = VmmPool::query_vram_info().unwrap();
        let mapped = pool.resize_mapped(8 * VMM_CHUNK_BYTES).unwrap();
        assert_eq!(mapped, 8 * pool.granularity());

        // Write and read back through mapped VA
        let pattern: Vec<u32> = (0u32..1024).map(|i| i.wrapping_mul(2654435761)).collect();
        let mut back = vec![0u32; 1024];
        let ptr = pool.va_base() as *mut std::ffi::c_void;
        let bytes = pattern.len() * 4;
        unsafe {
            assert_eq!(
                cudaMemcpy(ptr, pattern.as_ptr().cast(), bytes, CUDA_MEMCPY_HOST_TO_DEVICE),
                0
            );
            assert_eq!(
                cudaMemcpy(back.as_mut_ptr().cast(), ptr, bytes, CUDA_MEMCPY_DEVICE_TO_HOST),
                0
            );
        }
        assert_eq!(back, pattern);

        // Shrink down to 2 chunks, then release all
        pool.resize_mapped(2 * pool.granularity()).unwrap();
        assert_eq!(pool.mapped_bytes(), 2 * pool.granularity());
        pool.resize_mapped(0).unwrap();
        assert_eq!(pool.mapped_bytes(), 0);

        let (free_after, _) = VmmPool::query_vram_info().unwrap();
        // Allow small driver jitter (< 8 MiB) while verifying full physical return
        assert!(
            free_after + 8 * 1024 * 1024 >= free_before,
            "possible VRAM leak: free_before={free_before}, free_after={free_after}"
        );
    }
    #[test]
    fn nested_expert_tail_releases_only_the_daily_mapping() {
        let _lock = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut pool = VmmPool::reserve(0, 16 * VMM_CHUNK_BYTES).unwrap();
        let gran = pool.granularity();
        let base = pool.va_base();
        pool.plan_nested_tail(3 * gran);
        for count in [9, 10, 8] {
            assert_eq!(pool.resize_mapped(count * gran).unwrap(), count * gran);
            assert_eq!(pool.mapped_tail, Some(3..count));
            assert!(pool.resize_mapped(4 * gran).is_err());
            assert_eq!(pool.mapped_bytes(), count * gran);
            assert_eq!(pool.resize_mapped(3 * gran).unwrap(), 3 * gran);
            assert_eq!(pool.va_base(), base);
            assert_eq!(pool.mapped_tail, None);
        }
        assert_eq!(pool.resize_mapped(0).unwrap(), 0);
        pool.close().unwrap();
    }

    #[test]
    fn independently_trimmable_pool_trims_gracefully_without_zero_cliff() {
        let _lock = crate::cuda_ffi::GPU_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut pool = VmmPool::reserve(0, 16 * VMM_CHUNK_BYTES).unwrap();
        let gran = pool.granularity();
        assert!(pool.independently_trimmable());
        assert_eq!(pool.resize_mapped(12 * gran).unwrap(), 12 * gran);
        // Simulate small WDDM dips trimming 1 chunk and 3 chunks without collapsing to 0.
        assert_eq!(pool.resize_mapped(11 * gran).unwrap(), 11 * gran);
        assert_eq!(pool.resize_mapped(8 * gran).unwrap(), 8 * gran);
        assert_eq!(pool.mapped_bytes(), 8 * gran);
        // Regrow back to Daily and shrink again to Game.
        assert_eq!(pool.resize_mapped(12 * gran).unwrap(), 12 * gran);
        assert_eq!(pool.resize_mapped(7 * gran).unwrap(), 7 * gran);
        assert_eq!(pool.mapped_bytes(), 7 * gran);
        assert_eq!(pool.resize_mapped(0).unwrap(), 0);
        pool.close().unwrap();
    }
}
