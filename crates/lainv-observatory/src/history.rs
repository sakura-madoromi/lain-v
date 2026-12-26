//! Execution history ring buffer (65,536 windows default) and LRU checkpoint store.

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use lainv_soc::{SocCheckpoint, WindowRequest, WindowResponse, WINDOW_WIDTH};

pub const DEFAULT_HISTORY_CAPACITY: usize = 65_536;
pub const MAX_CHECKPOINTS: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub window_idx: usize,
    pub request: WindowRequest,
    pub response: WindowResponse,
    pub shadow: WindowResponse,
    pub disasms: [String; WINDOW_WIDTH],
    pub mem_rdata: [Option<u32>; WINDOW_WIDTH],
    pub retired_count: usize,
    pub raw_depth: u8,
    pub is_dual_raw: bool,
    pub has_mdu: bool,
    pub shadow_diffs: Vec<String>,
    pub uart_text: String,
    pub regs_after: [u32; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HistoryFilter {
    #[default]
    All,
    Raw,
    DualRaw,
    Branch,
    Mismatch,
    Mdu,
}

impl HistoryFilter {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "raw" => Self::Raw,
            "dual_raw" | "dualraw" => Self::DualRaw,
            "branch" | "squash" => Self::Branch,
            "mismatch" | "diff" => Self::Mismatch,
            "mdu" | "rv32m" => Self::Mdu,
            _ => Self::All,
        }
    }

    pub fn matches(self, entry: &HistoryEntry) -> bool {
        match self {
            Self::All => true,
            Self::Raw => entry.raw_depth >= 1,
            Self::DualRaw => entry.is_dual_raw,
            Self::Branch => entry.response.squashed_by_branch,
            Self::Mismatch => !entry.shadow_diffs.is_empty(),
            Self::Mdu => entry.has_mdu,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MinimapBucket {
    pub start_window: usize,
    pub end_window: usize,
    pub count: usize,
    pub raw_count: usize,
    pub branch_count: usize,
    pub mismatch_count: usize,
    pub mdu_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryPage {
    pub total: usize,
    pub total_in_ring: usize,
    pub filtered_total: usize,
    pub offset: usize,
    pub limit: usize,
    pub filter: HistoryFilter,
    pub entries: Vec<HistoryEntry>,
    pub minimap: Vec<MinimapBucket>,
}

pub struct WindowHistoryRing {
    entries: VecDeque<HistoryEntry>,
    capacity: usize,
}

impl Default for WindowHistoryRing {
    fn default() -> Self {
        Self::new(DEFAULT_HISTORY_CAPACITY)
    }
}

impl WindowHistoryRing {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            entries: VecDeque::with_capacity(cap.min(4096)),
            capacity: cap,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn push(&mut self, entry: HistoryEntry) {
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    pub fn last(&self) -> Option<&HistoryEntry> {
        self.entries.back()
    }

    pub fn get_by_window_idx(&self, window_idx: usize) -> Option<&HistoryEntry> {
        // Fast path when ring holds contiguous window indices starting from front.
        if let Some(first) = self.entries.front() {
            if let Some(rel) = window_idx.checked_sub(first.window_idx) {
                if let Some(entry) = self.entries.get(rel) {
                    if entry.window_idx == window_idx {
                        return Some(entry);
                    }
                }
            }
        }
        self.entries.iter().rev().find(|e| e.window_idx == window_idx)
    }

    /// Truncates the ring back to at most `keep_windows` total executed windows
    /// (dropping entries with `window_idx >= target_window_idx`).
    pub fn truncate_to_window_idx(&mut self, target_window_idx: usize) {
        while let Some(back) = self.entries.back() {
            if back.window_idx >= target_window_idx {
                self.entries.pop_back();
            } else {
                break;
            }
        }
    }

    /// Truncates directly to `target_len` entries if smaller than current length.
    pub fn truncate_to_len(&mut self, target_len: usize) {
        while self.entries.len() > target_len {
            self.entries.pop_back();
        }
    }

    pub fn build_minimap(&self, max_buckets: usize) -> Vec<MinimapBucket> {
        let len = self.entries.len();
        if len == 0 || max_buckets == 0 {
            return Vec::new();
        }
        let num_buckets = max_buckets.min(len);
        let mut buckets = Vec::with_capacity(num_buckets);
        for b in 0..num_buckets {
            let start = (b * len) / num_buckets;
            let end = (((b + 1) * len) / num_buckets).max(start + 1).min(len);
            let mut bucket = MinimapBucket {
                start_window: self.entries[start].window_idx,
                end_window: self.entries[end - 1].window_idx,
                ..Default::default()
            };
            for idx in start..end {
                let e = &self.entries[idx];
                bucket.count += 1;
                if e.raw_depth >= 1 {
                    bucket.raw_count += 1;
                }
                if e.response.squashed_by_branch {
                    bucket.branch_count += 1;
                }
                if !e.shadow_diffs.is_empty() {
                    bucket.mismatch_count += 1;
                }
                if e.has_mdu {
                    bucket.mdu_count += 1;
                }
            }
            buckets.push(bucket);
        }
        buckets
    }

    /// Returns a page of history entries ordered newest-first (`reverse = true`) or oldest-first.
    pub fn query(
        &self,
        filter: HistoryFilter,
        offset: usize,
        limit: usize,
        newest_first: bool,
    ) -> HistoryPage {
        let total_in_ring = self.entries.len();
        let clamped_limit = limit.clamp(1, 500);
        let mut filtered_total = 0usize;
        let mut page = Vec::with_capacity(clamped_limit.min(total_in_ring));

        if newest_first {
            for entry in self.entries.iter().rev() {
                if !filter.matches(entry) {
                    continue;
                }
                if filtered_total >= offset && page.len() < clamped_limit {
                    page.push(entry.clone());
                }
                filtered_total += 1;
            }
        } else {
            for entry in self.entries.iter() {
                if !filter.matches(entry) {
                    continue;
                }
                if filtered_total >= offset && page.len() < clamped_limit {
                    page.push(entry.clone());
                }
                filtered_total += 1;
            }
        }

        HistoryPage {
            total: filtered_total,
            total_in_ring,
            filtered_total,
            offset,
            limit: clamped_limit,
            filter,
            entries: page,
            minimap: self.build_minimap(128),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub id: u32,
    pub label: String,
    pub window_idx: usize,
    pub cycles: usize,
    pub pc: u32,
    pub created_ms: u64,
    pub history_len: usize,
    pub pinned: bool,
}

pub struct StoredCheckpoint {
    pub meta: CheckpointMeta,
    pub checkpoint: SocCheckpoint,
}

pub struct CheckpointStore {
    next_id: u32,
    max_entries: usize,
    /// Ordered oldest-used at front, most-recently-used at back.
    items: Vec<StoredCheckpoint>,
}

impl Default for CheckpointStore {
    fn default() -> Self {
        Self::new(MAX_CHECKPOINTS)
    }
}

impl CheckpointStore {
    pub fn new(max_entries: usize) -> Self {
        Self {
            next_id: 1,
            max_entries: max_entries.max(1),
            items: Vec::new(),
        }
    }

    pub fn save(
        &mut self,
        label: String,
        checkpoint: SocCheckpoint,
        window_idx: usize,
        history_len: usize,
        pinned: bool,
    ) -> CheckpointMeta {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let meta = CheckpointMeta {
            id: self.next_id,
            label,
            window_idx,
            cycles: checkpoint.cycles,
            pc: checkpoint.pc,
            created_ms: now_ms,
            history_len,
            pinned,
        };
        self.next_id += 1;

        while self.items.len() >= self.max_entries {
            if let Some(pos) = self.items.iter().position(|c| !c.meta.pinned) {
                self.items.remove(pos);
            } else {
                self.items.remove(0);
            }
        }

        self.items.push(StoredCheckpoint {
            meta: meta.clone(),
            checkpoint,
        });
        meta
    }

    pub fn get_and_touch(&mut self, id: u32) -> Option<(CheckpointMeta, SocCheckpoint)> {
        let pos = self.items.iter().position(|c| c.meta.id == id)?;
        let item = self.items.remove(pos);
        let cloned_meta = item.meta.clone();
        let cloned_cp = item.checkpoint.clone();
        self.items.push(item);
        Some((cloned_meta, cloned_cp))
    }

    pub fn has_pre_intervention_for_window(&self, window_idx: usize) -> bool {
        self.items.iter().any(|c| {
            c.meta.window_idx == window_idx && c.meta.label.starts_with("pre-intervention")
        })
    }

    pub fn list(&self) -> Vec<CheckpointMeta> {
        let mut out: Vec<CheckpointMeta> = self.items.iter().map(|c| c.meta.clone()).collect();
        out.sort_by_key(|m| m.id);
        out
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_entry(window_idx: usize, raw_depth: u8, squash: bool) -> HistoryEntry {
        let mut resp = WindowResponse::default();
        resp.squashed_by_branch = squash;
        HistoryEntry {
            window_idx,
            request: WindowRequest {
                pc_base: (window_idx as u32) * 16,
                insts: [0x13; 4],
                rs1_vals: [0; 4],
                rs2_vals: [0; 4],
            },
            response: resp.clone(),
            shadow: resp,
            disasms: Default::default(),
            mem_rdata: [None; 4],
            retired_count: 4,
            raw_depth,
            is_dual_raw: raw_depth >= 2,
            has_mdu: false,
            shadow_diffs: Vec::new(),
            uart_text: String::new(),
            regs_after: [0; 32],
        }
    }

    #[test]
    fn test_history_ring_wrap_filter_and_truncate() {
        let mut ring = WindowHistoryRing::new(5);
        for i in 0..8 {
            ring.push(dummy_entry(i, if i % 2 == 0 { 1 } else { 0 }, i == 5));
        }
        assert_eq!(ring.len(), 5);
        assert!(ring.get_by_window_idx(0).is_none());
        assert_eq!(ring.get_by_window_idx(5).unwrap().window_idx, 5);

        let raw_page = ring.query(HistoryFilter::Raw, 0, 10, true);
        assert_eq!(raw_page.filtered_total, 2); // windows 4 and 6
        assert_eq!(raw_page.entries[0].window_idx, 6);

        let br_page = ring.query(HistoryFilter::Branch, 0, 10, true);
        assert_eq!(br_page.filtered_total, 1);
        assert_eq!(br_page.entries[0].window_idx, 5);

        ring.truncate_to_window_idx(6);
        assert_eq!(ring.len(), 3); // windows 3, 4, 5
        assert_eq!(ring.last().unwrap().window_idx, 5);
    }

    #[test]
    fn test_checkpoint_lru_preserves_pinned() {
        let mut store = CheckpointStore::new(3);
        let mk_cp = |pc: u32| SocCheckpoint {
            version: 1,
            regs: [0; 32],
            pc,
            ram: vec![0; 16],
            uart_buf: Vec::new(),
            cycles: 1,
            halted: false,
            windows_executed: 1,
            mdu_ops_executed: 0,
            clock_mode: lainv_soc::ClockMode::WallClock,
            virtual_now_ms: 0,
            virtual_inst_rem: 0,
            wall_elapsed_ms: 0,
            timer_cmp_ms: 0,
            timer_armed: false,
            timer_fired: false,
            evt_latches: 0,
            evt_wait_mask: 0,
            evt_wait_timeout_ms: 0,
            backend_id: 0,
            shadow_mismatches: 0,
            min_margin_q16: 0,
            idle_pauses: 0,
            idle_ms: 0,
            shutdown_code: None,
            blk_sector_idx: 0,
            blk_err_code: 0,
            blk_has_error: false,
            blk_sector_buf: Vec::new(),
        };

        let c1 = store.save("boot".into(), mk_cp(0x100), 0, 0, true);
        let c2 = store.save("a".into(), mk_cp(0x200), 1, 1, false);
        let _c3 = store.save("b".into(), mk_cp(0x300), 2, 2, false);
        // Touch c2 so c3 becomes LRU unpinned.
        assert!(store.get_and_touch(c2.id).is_some());
        let _c4 = store.save("c".into(), mk_cp(0x400), 3, 3, false);

        let ids: Vec<u32> = store.list().into_iter().map(|m| m.id).collect();
        assert!(ids.contains(&c1.id));
        assert!(ids.contains(&c2.id));
        assert_eq!(ids.len(), 3);
    }
}
