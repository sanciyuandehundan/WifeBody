//! Windows hybrid P-core / E-core CPU topology scheduler (`D10`).
//!
//! Queries Windows `GetSystemCpuSetInformation` (`EfficiencyClass`) via Win32 FFI to partition
//! logical processors into performance cores (`p_cores`, highest `EfficiencyClass`) and
//! efficiency cores (`e_cores`, lower `EfficiencyClass`), with deterministic fallback on
//! homogeneous CPUs and non-Windows platforms.
//!
//! Scheduling lanes:
//! - `CpuLane::Realtime`: audio capture, VAD, TurnSense, fast ASR, Zonos3 TTS.
//!   Pinned to P-cores (on hybrid CPUs) with `THREAD_PRIORITY_ABOVE_NORMAL` so foreground games
//!   never glitch voice I/O or TTS playback.
//! - `CpuLane::Background`: OCR, SigLIP2, Qwen3-ASR post-turn refinement, memory embedding and
//!   consolidation. Pinned to E-cores (when E-cores exist) with `THREAD_PRIORITY_BELOW_NORMAL`
//!   so background perception never steals P-cores from games or real-time voice.

use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Windows `THREAD_PRIORITY_ABOVE_NORMAL` (`1`).
pub const THREAD_PRIORITY_REALTIME_LANE: i32 = 1;
/// Windows `THREAD_PRIORITY_BELOW_NORMAL` (`-1`).
pub const THREAD_PRIORITY_BACKGROUND_LANE: i32 = -1;

/// Minimum byte length of a single `SYSTEM_CPU_SET_INFORMATION` record (`CpuSetInformation`).
const CPU_SET_RECORD_MIN_BYTES: usize = 32;
/// `CPU_SET_INFORMATION_TYPE::CpuSetInformation` discriminator value (`0`).
const CPU_SET_TYPE_CPU_SET_INFO: u32 = 0;

/// Parsed descriptor for a single logical processor returned by `GetSystemCpuSetInformation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuSetEntry {
    pub id: u32,
    pub group: u16,
    pub logical_processor_index: u8,
    pub core_index: u8,
    pub efficiency_class: u8,
}

/// Workload scheduling lane determining core-class affinity and OS thread priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuLane {
    /// Latency-critical voice/audio pipeline: P-cores + `THREAD_PRIORITY_ABOVE_NORMAL`.
    Realtime,
    /// Throughput/background perception and memory jobs: E-cores + `THREAD_PRIORITY_BELOW_NORMAL`.
    Background,
}

/// Outcome of applying a `CpuLane` to the current OS thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneApplyResult {
    pub lane: CpuLane,
    pub priority_applied: bool,
    pub affinity_applied: bool,
    pub target_core_count: usize,
}

/// Host CPU topology classified into P-cores and E-cores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    pub entries: Vec<CpuSetEntry>,
    pub p_cores: Vec<CpuSetEntry>,
    pub e_cores: Vec<CpuSetEntry>,
    pub is_hybrid: bool,
}

impl CpuTopology {
    /// Builds a deterministic topology from parsed `CpuSetEntry` records.
    ///
    /// On Windows, higher `EfficiencyClass` indicates higher performance (P-cores) and lower
    /// `EfficiencyClass` indicates higher power efficiency (E-cores / LP-E-cores).
    /// When all cores share one `EfficiencyClass`, `is_hybrid` is `false`, `p_cores` contains
    /// all logical processors, and `e_cores` is empty.
    pub fn from_entries(mut entries: Vec<CpuSetEntry>) -> Self {
        entries.sort_by_key(|e| (e.group, e.logical_processor_index, e.id));
        entries.dedup_by_key(|e| (e.group, e.logical_processor_index, e.id));

        if entries.is_empty() {
            return Self {
                entries,
                p_cores: Vec::new(),
                e_cores: Vec::new(),
                is_hybrid: false,
            };
        }

        let min_eff = entries
            .iter()
            .map(|e| e.efficiency_class)
            .min()
            .unwrap_or(0);
        let max_eff = entries
            .iter()
            .map(|e| e.efficiency_class)
            .max()
            .unwrap_or(0);

        if max_eff > min_eff {
            let p_cores = entries
                .iter()
                .copied()
                .filter(|e| e.efficiency_class == max_eff)
                .collect();
            let e_cores = entries
                .iter()
                .copied()
                .filter(|e| e.efficiency_class < max_eff)
                .collect();
            Self {
                entries,
                p_cores,
                e_cores,
                is_hybrid: true,
            }
        } else {
            let p_cores = entries.clone();
            Self {
                entries,
                p_cores,
                e_cores: Vec::new(),
                is_hybrid: false,
            }
        }
    }

    /// Deterministic homogeneous fallback topology with `logical_count` symmetric cores.
    pub fn homogeneous(logical_count: usize) -> Self {
        let count = logical_count.max(1).min(u8::MAX as usize);
        let entries = (0..count)
            .map(|idx| CpuSetEntry {
                id: 256 + idx as u32,
                group: 0,
                logical_processor_index: idx as u8,
                core_index: idx as u8,
                efficiency_class: 0,
            })
            .collect();
        Self::from_entries(entries)
    }

    /// Parses a raw byte buffer populated by Win32 `GetSystemCpuSetInformation`.
    ///
    /// Safe against truncated, zero-sized, or unknown-type records.
    pub fn parse_windows_cpu_set_buffer(buf: &[u8]) -> Self {
        let mut entries = Vec::new();
        let mut offset = 0usize;

        while offset + 8 <= buf.len() {
            let size = u32::from_le_bytes([
                buf[offset],
                buf[offset + 1],
                buf[offset + 2],
                buf[offset + 3],
            ]) as usize;
            let info_type = u32::from_le_bytes([
                buf[offset + 4],
                buf[offset + 5],
                buf[offset + 6],
                buf[offset + 7],
            ]);

            if size < 8 || offset.saturating_add(size) > buf.len() {
                break;
            }

            if info_type == CPU_SET_TYPE_CPU_SET_INFO && size >= CPU_SET_RECORD_MIN_BYTES {
                let id = u32::from_le_bytes([
                    buf[offset + 8],
                    buf[offset + 9],
                    buf[offset + 10],
                    buf[offset + 11],
                ]);
                let group = u16::from_le_bytes([buf[offset + 12], buf[offset + 13]]);
                let logical_processor_index = buf[offset + 14];
                let core_index = buf[offset + 15];
                let efficiency_class = buf[offset + 18];

                entries.push(CpuSetEntry {
                    id,
                    group,
                    logical_processor_index,
                    core_index,
                    efficiency_class,
                });
            }

            offset += size;
        }

        Self::from_entries(entries)
    }

    /// Detects and caches the host CPU topology once per process; fails closed if OS query fails.
    pub fn detect() -> anyhow::Result<&'static Self> {
        static TOPOLOGY: OnceLock<Result<CpuTopology, String>> = OnceLock::new();
        let res = TOPOLOGY.get_or_init(|| detect_host_topology().map_err(|e| e.to_string()));
        match res {
            Ok(topo) => Ok(topo),
            Err(msg) => Err(anyhow::anyhow!("{msg}")),
        }
    }

    /// Total number of logical processors discovered.
    pub fn total_logical_cores(&self) -> usize {
        self.entries.len()
    }

    /// Distinct physical P-core count (groups SMT sibling threads on the same `(group, core_index)`).
    pub fn physical_p_core_count(&self) -> usize {
        let unique: BTreeSet<(u16, u8)> = self
            .p_cores
            .iter()
            .map(|e| (e.group, e.core_index))
            .collect();
        unique.len()
    }

    /// Distinct physical E-core count.
    pub fn physical_e_core_count(&self) -> usize {
        let unique: BTreeSet<(u16, u8)> = self
            .e_cores
            .iter()
            .map(|e| (e.group, e.core_index))
            .collect();
        unique.len()
    }

    /// Group-0 bitmask of P-cores (returns `None` when not hybrid or empty).
    pub fn p_core_mask(&self) -> Option<usize> {
        if !self.is_hybrid {
            return None;
        }
        group0_bitmask(&self.p_cores)
    }

    /// Group-0 bitmask of E-cores (returns `None` when not hybrid or empty).
    pub fn e_core_mask(&self) -> Option<usize> {
        if !self.is_hybrid {
            return None;
        }
        group0_bitmask(&self.e_cores)
    }

    /// Group-0 affinity bitmask for a scheduling lane.
    ///
    /// - On hybrid CPUs: `Realtime` -> P-core mask, `Background` -> E-core mask.
    /// - On homogeneous CPUs: returns `None` so the OS scheduler uses all equal cores freely
    ///   while thread priority still separates `Realtime` from `Background`.
    pub fn lane_affinity_mask(&self, lane: CpuLane) -> Option<usize> {
        if !self.is_hybrid {
            return None;
        }
        match lane {
            CpuLane::Realtime => self.p_core_mask(),
            CpuLane::Background => self.e_core_mask(),
        }
    }

    /// Returns the Windows CPU Set IDs targeted by `lane` on hybrid CPUs (empty on homogeneous CPUs).
    pub fn lane_cpu_set_ids(&self, lane: CpuLane) -> Vec<u32> {
        if !self.is_hybrid {
            return Vec::new();
        }
        let slice = match lane {
            CpuLane::Realtime => &self.p_cores,
            CpuLane::Background => &self.e_cores,
        };
        slice.iter().map(|e| e.id).collect()
    }

    /// Recommended worker pool thread count for `lane`, optionally capped by `max_threads`.
    ///
    /// - Hybrid `Realtime`: uses physical P-core count (capped at 8) so real-time voice/TTS stays
    ///   snappy without oversubscribing foreground games.
    /// - Hybrid `Background`: uses all logical E-cores (at least 1) so background perception
    ///   saturates E-cores without touching P-cores.
    /// - Homogeneous (both lanes): uses half logical cores (clamped `1..=8`) for balanced CPU sharing.
    pub fn recommended_worker_count(&self, lane: CpuLane, max_threads: Option<usize>) -> usize {
        let detected = if self.is_hybrid {
            match lane {
                CpuLane::Realtime => self.physical_p_core_count().clamp(1, 8),
                CpuLane::Background => self.e_cores.len().max(1),
            }
        } else {
            let total = self.entries.len().max(1);
            (total / 2).clamp(1, 8)
        };

        match max_threads {
            Some(req) => req.clamp(1, detected.max(1)),
            None => detected,
        }
    }

    /// OS thread priority value associated with `lane`.
    pub const fn thread_priority_for_lane(lane: CpuLane) -> i32 {
        match lane {
            CpuLane::Realtime => THREAD_PRIORITY_REALTIME_LANE,
            CpuLane::Background => THREAD_PRIORITY_BACKGROUND_LANE,
        }
    }

    /// Applies core-class affinity (when hybrid) and thread priority for `lane` to the current thread.
    pub fn apply_lane_to_current_thread(&self, lane: CpuLane) -> LaneApplyResult {
        let target_core_count = if self.is_hybrid {
            match lane {
                CpuLane::Realtime => self.p_cores.len(),
                CpuLane::Background => self.e_cores.len(),
            }
        } else {
            self.entries.len()
        };

        #[cfg(windows)]
        {
            let priority = Self::thread_priority_for_lane(lane);
            let priority_applied = unsafe {
                let thread = windows_sys::Win32::System::Threading::GetCurrentThread();
                windows_sys::Win32::System::Threading::SetThreadPriority(thread, priority) != 0
            };

            let affinity_applied = if self.is_hybrid {
                let ids = self.lane_cpu_set_ids(lane);
                let set_ok = if !ids.is_empty() {
                    unsafe {
                        let thread = windows_sys::Win32::System::Threading::GetCurrentThread();
                        windows_sys::Win32::System::Threading::SetThreadSelectedCpuSets(
                            thread,
                            ids.as_ptr(),
                            ids.len() as u32,
                        ) != 0
                    }
                } else {
                    false
                };
                if set_ok {
                    true
                } else if let Some(mask) = self.lane_affinity_mask(lane) {
                    unsafe {
                        let thread = windows_sys::Win32::System::Threading::GetCurrentThread();
                        windows_sys::Win32::System::Threading::SetThreadAffinityMask(thread, mask)
                            != 0
                    }
                } else {
                    false
                }
            } else {
                false
            };

            LaneApplyResult {
                lane,
                priority_applied,
                affinity_applied,
                target_core_count,
            }
        }

        #[cfg(not(windows))]
        {
            LaneApplyResult {
                lane,
                priority_applied: false,
                affinity_applied: false,
                target_core_count,
            }
        }
    }
}

/// Applies the cached host topology scheduling policy for `lane` to the current OS thread.
pub fn apply_current_thread_lane(lane: CpuLane) -> anyhow::Result<LaneApplyResult> {
    Ok(CpuTopology::detect()?.apply_lane_to_current_thread(lane))
}

fn group0_bitmask(entries: &[CpuSetEntry]) -> Option<usize> {
    let max_bits = usize::BITS as usize;
    let mut mask = 0usize;
    for e in entries {
        if e.group == 0 && (e.logical_processor_index as usize) < max_bits {
            mask |= 1usize << (e.logical_processor_index as usize);
        }
    }
    (mask != 0).then_some(mask)
}

#[cfg(windows)]
fn detect_host_topology() -> anyhow::Result<CpuTopology> {
    use windows_sys::Win32::System::SystemInformation::{
        GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };

    unsafe {
        let mut needed_bytes: u32 = 0;
        let _ = GetSystemCpuSetInformation(
            std::ptr::null_mut(),
            0,
            &mut needed_bytes,
            std::ptr::null_mut(),
            0,
        );
        if needed_bytes == 0 || needed_bytes > 4 * 1024 * 1024 {
            anyhow::bail!(
                "GetSystemCpuSetInformation size probe returned invalid byte count: {}",
                needed_bytes
            );
        }
        // Align storage to 8 bytes for SYSTEM_CPU_SET_INFORMATION.
        let words = (needed_bytes as usize).div_ceil(std::mem::size_of::<u64>());
        let mut aligned_buf = vec![0u64; words];
        let mut returned_bytes: u32 = 0;
        let ok = GetSystemCpuSetInformation(
            aligned_buf.as_mut_ptr() as *mut SYSTEM_CPU_SET_INFORMATION,
            (words * std::mem::size_of::<u64>()) as u32,
            &mut returned_bytes,
            std::ptr::null_mut(),
            0,
        );
        if ok == 0 || returned_bytes == 0 {
            anyhow::bail!(
                "GetSystemCpuSetInformation failed (ok={}, returned_bytes={})",
                ok,
                returned_bytes
            );
        }
        let byte_len = (returned_bytes as usize).min(words * std::mem::size_of::<u64>());
        let bytes = std::slice::from_raw_parts(aligned_buf.as_ptr() as *const u8, byte_len);
        let parsed = CpuTopology::parse_windows_cpu_set_buffer(bytes);
        if parsed.entries.is_empty() {
            anyhow::bail!("GetSystemCpuSetInformation returned zero CPU set entries");
        }
        Ok(parsed)
    }
}

#[cfg(not(windows))]
fn detect_host_topology() -> anyhow::Result<CpuTopology> {
    let count = std::thread::available_parallelism()
        .map_err(|e| anyhow::anyhow!("available_parallelism failed: {e}"))?
        .get();
    Ok(CpuTopology::homogeneous(count))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_cpu_set_record(entry: CpuSetEntry) -> [u8; 32] {
        let mut rec = [0u8; 32];
        rec[0..4].copy_from_slice(&32u32.to_le_bytes());
        rec[4..8].copy_from_slice(&CPU_SET_TYPE_CPU_SET_INFO.to_le_bytes());
        rec[8..12].copy_from_slice(&entry.id.to_le_bytes());
        rec[12..14].copy_from_slice(&entry.group.to_le_bytes());
        rec[14] = entry.logical_processor_index;
        rec[15] = entry.core_index;
        rec[18] = entry.efficiency_class;
        rec
    }

    #[test]
    fn test_parse_hybrid_8p_16e_layout_and_lane_sizing() {
        // Synthetic 8P (with HT = 16 logical threads, EfficiencyClass=1)
        // + 16E (non-HT = 16 logical threads, EfficiencyClass=0) = 32 logical CPUs.
        let mut raw = Vec::new();
        for p in 0u8..8 {
            for smt in 0u8..2 {
                let lpi = p * 2 + smt;
                raw.extend_from_slice(&encode_cpu_set_record(CpuSetEntry {
                    id: 256 + lpi as u32,
                    group: 0,
                    logical_processor_index: lpi,
                    core_index: p,
                    efficiency_class: 1,
                }));
            }
        }
        for e in 0u8..16 {
            let lpi = 16 + e;
            raw.extend_from_slice(&encode_cpu_set_record(CpuSetEntry {
                id: 256 + lpi as u32,
                group: 0,
                logical_processor_index: lpi,
                core_index: 8 + e,
                efficiency_class: 0,
            }));
        }

        let topo = CpuTopology::parse_windows_cpu_set_buffer(&raw);
        assert!(topo.is_hybrid);
        assert_eq!(topo.total_logical_cores(), 32);
        assert_eq!(topo.p_cores.len(), 16);
        assert_eq!(topo.e_cores.len(), 16);
        assert_eq!(topo.physical_p_core_count(), 8);
        assert_eq!(topo.physical_e_core_count(), 16);

        assert_eq!(topo.p_core_mask(), Some(0x0000_FFFF));
        assert_eq!(topo.e_core_mask(), Some(0xFFFF_0000));
        assert_eq!(topo.lane_affinity_mask(CpuLane::Realtime), Some(0x0000_FFFF));
        assert_eq!(topo.lane_affinity_mask(CpuLane::Background), Some(0xFFFF_0000));
        assert_eq!(topo.lane_cpu_set_ids(CpuLane::Realtime).len(), 16);
        assert_eq!(topo.lane_cpu_set_ids(CpuLane::Background).len(), 16);

        // Realtime uses physical P-core count (8); Background uses all 16 E-cores.
        assert_eq!(topo.recommended_worker_count(CpuLane::Realtime, None), 8);
        assert_eq!(topo.recommended_worker_count(CpuLane::Realtime, Some(4)), 4);
        assert_eq!(topo.recommended_worker_count(CpuLane::Background, None), 16);
        assert_eq!(topo.recommended_worker_count(CpuLane::Background, Some(6)), 6);
        assert_eq!(topo.recommended_worker_count(CpuLane::Background, Some(1)), 1);

        assert_eq!(CpuTopology::thread_priority_for_lane(CpuLane::Realtime), 1);
        assert_eq!(CpuTopology::thread_priority_for_lane(CpuLane::Background), -1);
    }

    #[test]
    fn test_parse_three_tier_hybrid_groups_e_and_lpe_into_background() {
        // 6P (class 2) + 8E (class 1) + 2LP-E (class 0)
        let mut entries = Vec::new();
        for i in 0u8..6 {
            entries.push(CpuSetEntry {
                id: 100 + i as u32,
                group: 0,
                logical_processor_index: i,
                core_index: i,
                efficiency_class: 2,
            });
        }
        for i in 6u8..14 {
            entries.push(CpuSetEntry {
                id: 100 + i as u32,
                group: 0,
                logical_processor_index: i,
                core_index: i,
                efficiency_class: 1,
            });
        }
        for i in 14u8..16 {
            entries.push(CpuSetEntry {
                id: 100 + i as u32,
                group: 0,
                logical_processor_index: i,
                core_index: i,
                efficiency_class: 0,
            });
        }
        let topo = CpuTopology::from_entries(entries);
        assert!(topo.is_hybrid);
        assert_eq!(topo.p_cores.len(), 6);
        assert_eq!(topo.e_cores.len(), 10);
        assert_eq!(topo.recommended_worker_count(CpuLane::Realtime, None), 6);
        assert_eq!(topo.recommended_worker_count(CpuLane::Background, None), 10);
    }

    #[test]
    fn test_homogeneous_cpu_fallback_and_sizing() {
        let mut raw = Vec::new();
        for i in 0u8..16 {
            raw.extend_from_slice(&encode_cpu_set_record(CpuSetEntry {
                id: 256 + i as u32,
                group: 0,
                logical_processor_index: i,
                core_index: i / 2,
                efficiency_class: 0,
            }));
        }
        let topo = CpuTopology::parse_windows_cpu_set_buffer(&raw);
        assert!(!topo.is_hybrid);
        assert_eq!(topo.p_cores.len(), 16);
        assert!(topo.e_cores.is_empty());
        assert_eq!(topo.p_core_mask(), None);
        assert_eq!(topo.e_core_mask(), None);
        assert_eq!(topo.lane_affinity_mask(CpuLane::Realtime), None);
        assert_eq!(topo.lane_affinity_mask(CpuLane::Background), None);
        assert!(topo.lane_cpu_set_ids(CpuLane::Realtime).is_empty());
        assert!(topo.lane_cpu_set_ids(CpuLane::Background).is_empty());

        assert_eq!(topo.recommended_worker_count(CpuLane::Realtime, None), 8);
        assert_eq!(topo.recommended_worker_count(CpuLane::Background, None), 8);
        assert_eq!(topo.recommended_worker_count(CpuLane::Background, Some(3)), 3);
    }

    #[test]
    fn test_malformed_buffer_is_safe_and_live_detect_succeeds() {
        // Truncated or zero-size record must not panic or loop forever.
        let zero_size = [0u8; 32];
        assert!(CpuTopology::parse_windows_cpu_set_buffer(&zero_size)
            .entries
            .is_empty());
        assert!(CpuTopology::parse_windows_cpu_set_buffer(&[1, 2, 3])
            .entries
            .is_empty());

        let live = CpuTopology::detect().unwrap();
        assert!(live.total_logical_cores() >= 1);
        assert!(!live.p_cores.is_empty());
        assert!(live.recommended_worker_count(CpuLane::Realtime, None) >= 1);
        assert!(live.recommended_worker_count(CpuLane::Background, None) >= 1);

        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::SYSTEM_CPU_SET_INFORMATION;
            assert_eq!(
                std::mem::size_of::<SYSTEM_CPU_SET_INFORMATION>(),
                CPU_SET_RECORD_MIN_BYTES
            );
        }
    }
}
