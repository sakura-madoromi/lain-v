//! Observatory VM debugging session: wraps `lainv_soc::Soc` with breakpoints,
//! 65k window history ring, LRU checkpoints, temp-copied disk safety, and async stepping.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, Mutex};
use tokio::task::JoinHandle;

use lainv_soc::{
    decode_rv32m, diff_window_response, disassemble_window, eval_rv32m_exact, is_rv32m_inst,
    step_rv32i_window, ClockMode, MduBackend, MemOp, ReferenceMduBackend, Soc, UserNetBridge,
    UserNetConfig, VirtBlockDevice, WindowRequest, WindowResponse, DEFAULT_NAVI_RAM_SIZE,
    WINDOW_WIDTH,
};

use crate::breakpoints::{
    compute_raw_metrics, window_has_mdu, Breakpoint, BreakpointEvalContext, BreakpointHit,
    BreakpointManager,
};
use crate::history::{
    CheckpointMeta, CheckpointStore, HistoryEntry, HistoryFilter, HistoryPage, WindowHistoryRing,
    DEFAULT_HISTORY_CAPACITY, MAX_CHECKPOINTS,
};
use crate::probe_bridge::ProbeBridge;

const MAX_UART_SNAPSHOT_BYTES: usize = 64 * 1024;
const WS_TICK_THROTTLE_MS: u64 = 50; // ~20 Hz
const REF_BATCH_WINDOWS: usize = 64;

static TEMP_DISK_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    #[default]
    Ref,
    LocalNeural,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ref => "ref",
            Self::LocalNeural => "local_neural",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "local_neural" | "neural" | "rocm" | "pytorch" => Self::LocalNeural,
            _ => Self::Ref,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetInfo {
    pub id: String,
    pub name: String,
    pub label: String,
    pub description: String,
    pub elf_path: String,
    pub disk_path: Option<String>,
    pub ram_mb: usize,
    pub exists: bool,
    pub available: bool,
}

pub fn discover_presets(repo_root: &Path) -> Vec<PresetInfo> {
    let specs: &[(&str, &str, &str, &str, Option<&str>, usize)] = &[
        (
            "quicksort",
            "Quicksort",
            "RV32I in-place quicksort benchmark with dense branch squashes and RAW chains.",
            "examples/build/quicksort.elf",
            None,
            1,
        ),
        (
            "p18118_bomb",
            "P18118 Bomb",
            "Luogu OI RV32I arithmetic & branching stress workload.",
            "examples/oi/build/rv32i/p18118_bomb.elf",
            None,
            1,
        ),
        (
            "p1219_nqueens",
            "P1219 N-Queens",
            "Recursive backtracking N-Queens solver on RV32I.",
            "examples/oi/build/rv32i/p1219_nqueens.elf",
            None,
            1,
        ),
        (
            "p7075_julian",
            "P7075 Julian",
            "Julian calendar edge-case computation on RV32I.",
            "examples/oi/build/rv32i/p7075_julian.elf",
            None,
            1,
        ),
        (
            "isa_torture",
            "ISA Torture",
            "Comprehensive RV32I instruction & forwarding torture suite.",
            "examples/build/isa_torture.elf",
            None,
            1,
        ),
        (
            "navios",
            "NAVI OS + Disk",
            "Full RV32IM kernel with filesystem (temp disk copy) and interactive UART shell.",
            "navios/build/navi_kernel.elf",
            Some("navios/build/navios_disk.img"),
            2,
        ),
    ];

    specs
        .iter()
        .map(|(id, label, desc, elf, disk, ram_mb)| {
            let elf_exists = repo_root.join(elf).exists();
            let disk_exists = disk.map(|d| repo_root.join(d).exists()).unwrap_or(true);
            PresetInfo {
                id: (*id).to_string(),
                name: (*label).to_string(),
                label: (*label).to_string(),
                description: (*desc).to_string(),
                elf_path: (*elf).to_string(),
                disk_path: disk.map(|d| d.to_string()),
                ram_mb: *ram_mb,
                exists: elf_exists && disk_exists,
                available: elf_exists && disk_exists,
            }
        })
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadRequest {
    #[serde(default, alias = "preset")]
    pub preset_id: Option<String>,
    #[serde(default)]
    pub elf_path: Option<String>,
    #[serde(default)]
    pub disk_path: Option<String>,
    #[serde(default)]
    pub ram_mb: Option<usize>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub net_http_bind: Option<String>,
    #[serde(default)]
    pub auto_step_one: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetryStats {
    pub cycles: usize,
    pub windows: usize,
    pub cpu_windows: usize,
    pub mdu_ops: u64,
    pub ipc: f64,
    pub ips: f64,
    pub shadow_mismatches: u64,
    pub idle_pauses: u64,
    pub min_margin: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionStateSnapshot {
    pub running: bool,
    pub paused: bool,
    pub halted: bool,
    pub loaded: bool,
    pub pause_reason: Option<String>,
    pub active_preset: Option<String>,
    pub preset_id: Option<String>,
    pub elf_path: Option<String>,
    pub disk_path: Option<String>,
    pub ram_bytes: usize,
    pub backend: String,
    pub pc: u32,
    pub cycles: usize,
    pub window_idx: usize,
    pub mdu_ops: u64,
    pub ipc: f64,
    pub ips: f64,
    pub shadow_mismatches: u64,
    pub idle_pauses: u64,
    pub min_margin_q16: i32,
    pub stats: TelemetryStats,
    pub regs: [u32; 32],
    pub uart_output: String,
    pub uart_tail: String,
    pub uart_total_bytes: usize,
    pub history_len: usize,
    pub last_entry: Option<HistoryEntry>,
    pub last_window: Option<HistoryEntry>,
    pub current_request: Option<WindowRequest>,
    pub last_breakpoint_hit: Option<BreakpointHit>,
    pub last_error: Option<String>,
    pub breakpoints: Vec<Breakpoint>,
    pub checkpoints: Vec<CheckpointMeta>,
    pub presets: Vec<PresetInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsEvent {
    Tick {
        state: Box<SessionStateSnapshot>,
    },
    Uart {
        text: String,
        total_bytes: usize,
    },
    Paused {
        reason: String,
        hit: Option<BreakpointHit>,
        breakpoint_id: Option<u32>,
        state: Box<SessionStateSnapshot>,
    },
    Halted {
        state: Box<SessionStateSnapshot>,
    },
    Error {
        message: String,
    },
}

pub struct ObservatorySession {
    repo_root: PathBuf,
    soc: Soc,
    mdu: ReferenceMduBackend,
    loaded: bool,
    running: bool,
    preset_id: Option<String>,
    elf_path: Option<String>,
    disk_path: Option<String>,
    temp_disk_path: Option<PathBuf>,
    backend: BackendKind,
    history: WindowHistoryRing,
    checkpoints: CheckpointStore,
    breakpoints: BreakpointManager,
    last_breakpoint_hit: Option<BreakpointHit>,
    last_error: Option<String>,
    total_run_secs: f64,
    total_run_cycles_baseline: usize,
    active_run_start: Option<Instant>,
    presets: Vec<PresetInfo>,
}

impl Drop for ObservatorySession {
    fn drop(&mut self) {
        self.cleanup_temp_disk();
    }
}

pub struct StepResult {
    pub entry: HistoryEntry,
    pub uart_emitted: String,
    pub uart_total_bytes: usize,
    pub bp_hit: Option<BreakpointHit>,
    pub halted: bool,
}

impl ObservatorySession {
    pub fn new(repo_root: PathBuf) -> Self {
        let presets = discover_presets(&repo_root);
        Self {
            repo_root,
            soc: Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE),
            mdu: ReferenceMduBackend,
            loaded: false,
            running: false,
            preset_id: None,
            elf_path: None,
            disk_path: None,
            temp_disk_path: None,
            backend: BackendKind::Ref,
            history: WindowHistoryRing::new(DEFAULT_HISTORY_CAPACITY),
            checkpoints: CheckpointStore::new(MAX_CHECKPOINTS),
            breakpoints: BreakpointManager::new(),
            last_breakpoint_hit: None,
            last_error: None,
            total_run_secs: 0.0,
            total_run_cycles_baseline: 0,
            active_run_start: None,
            presets,
        }
    }

    fn cleanup_temp_disk(&mut self) {
        if let Some(p) = self.temp_disk_path.take() {
            let _ = fs::remove_file(p);
        }
    }

    fn resolve_path(&self, raw: &str) -> PathBuf {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            self.repo_root.join(p)
        }
    }

    pub fn load(&mut self, req: LoadRequest) -> Result<SessionStateSnapshot, String> {
        self.presets = discover_presets(&self.repo_root);
        let preset = req
            .preset_id
            .as_deref()
            .and_then(|id| self.presets.iter().find(|p| p.id == id))
            .cloned();

        let elf_rel = req
            .elf_path
            .clone()
            .or_else(|| preset.as_ref().map(|p| p.elf_path.clone()))
            .ok_or_else(|| "missing elf_path or valid preset_id".to_string())?;
        let elf_full = self.resolve_path(&elf_rel);
        let elf_bytes = fs::read(&elf_full)
            .map_err(|e| format!("failed to read ELF '{}': {e}", elf_full.display()))?;

        let disk_rel = match req.disk_path {
            Some(ref s) if !s.trim().is_empty() => Some(s.clone()),
            _ => preset.as_ref().and_then(|p| p.disk_path.clone()),
        };

        let ram_mb = req
            .ram_mb
            .or_else(|| preset.as_ref().map(|p| p.ram_mb))
            .unwrap_or(if disk_rel.is_some() { 2 } else { 1 })
            .clamp(1, 64);
        let ram_bytes = ram_mb * 1024 * 1024;

        let backend = req
            .backend
            .as_deref()
            .map(BackendKind::parse)
            .unwrap_or(self.backend);

        // Detach and clean up previous temp disk image before creating a fresh one.
        self.cleanup_temp_disk();

        let mut soc = Soc::with_ram_size(ram_bytes);
        if let Some(ref d_rel) = disk_rel {
            let src_disk = self.resolve_path(d_rel);
            let seq = TEMP_DISK_COUNTER.fetch_add(1, Ordering::Relaxed);
            let tmp_path = std::env::temp_dir().join(format!(
                "lainv-observatory-{}-{seq}.img",
                std::process::id()
            ));
            fs::copy(&src_disk, &tmp_path).map_err(|e| {
                format!(
                    "failed to copy disk image '{}' to temp '{}': {e}",
                    src_disk.display(),
                    tmp_path.display()
                )
            })?;
            let dev = VirtBlockDevice::open_file(&tmp_path, false).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                format!("failed to open temp disk '{}': {e}", tmp_path.display())
            })?;
            soc.attach_block_device(dev);
            self.temp_disk_path = Some(tmp_path);
        }

        if let Some(ref http_bind) = req.net_http_bind {
            if !http_bind.trim().is_empty() {
                let mut cfg = UserNetConfig::default();
                cfg.http_bind = Some(http_bind.trim().to_string());
                let bridge = UserNetBridge::new(cfg)
                    .map_err(|e| format!("failed to start UserNetBridge on '{http_bind}': {e}"))?;
                soc.attach_net_backend(Box::new(bridge));
                soc.set_clock_mode(ClockMode::WallClock);
            } else {
                soc.set_clock_mode(ClockMode::Virtual { insts_per_ms: 5000 });
            }
        } else {
            // Deterministic virtual clock keeps single-stepping, checkpoints, and pauses instant.
            soc.set_clock_mode(ClockMode::Virtual { insts_per_ms: 5000 });
        }

        soc.load_elf(&elf_bytes)
            .map_err(|e| format!("ELF load failed: {e}"))?;

        self.soc = soc;
        self.loaded = true;
        self.running = false;
        self.preset_id = preset.map(|p| p.id).or(req.preset_id);
        self.elf_path = Some(elf_rel);
        self.disk_path = disk_rel;
        self.backend = backend;
        self.history.clear();
        self.checkpoints.clear();
        self.last_breakpoint_hit = None;
        self.last_error = None;
        self.total_run_secs = 0.0;
        self.total_run_cycles_baseline = 0;
        self.active_run_start = None;

        // Auto-save initial "boot" checkpoint (pinned).
        let cp = self.soc.to_checkpoint();
        self.checkpoints.save("boot".to_string(), cp, 0, 0, true);

        Ok(self.snapshot())
    }

    pub fn set_backend(&mut self, backend: BackendKind) {
        self.backend = backend;
    }

    pub fn backend(&self) -> BackendKind {
        self.backend
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded
    }

    pub fn is_halted(&self) -> bool {
        self.soc.halted
    }

    pub fn push_uart_rx(&self, text: &str) {
        self.soc.push_uart_rx(text.as_bytes());
    }

    pub fn mark_run_started(&mut self) {
        self.running = true;
        self.active_run_start = Some(Instant::now());
        self.total_run_cycles_baseline = self.soc.cycles;
    }

    pub fn mark_run_stopped(&mut self) {
        if let Some(start) = self.active_run_start.take() {
            self.total_run_secs += start.elapsed().as_secs_f64();
        }
        self.running = false;
    }

    pub fn breakpoints_mut(&mut self) -> &mut BreakpointManager {
        &mut self.breakpoints
    }

    pub fn breakpoints(&self) -> Vec<Breakpoint> {
        self.breakpoints.list()
    }

    pub fn checkpoints(&self) -> Vec<CheckpointMeta> {
        self.checkpoints.list()
    }

    pub fn save_checkpoint(&mut self, label: Option<String>, pinned: bool) -> CheckpointMeta {
        let w_idx = self.soc.windows_executed as usize;
        let lbl = label
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| format!("snap @w{w_idx}"));
        let cp = self.soc.to_checkpoint();
        self.checkpoints
            .save(lbl, cp, w_idx, self.history.len(), pinned)
    }

    pub fn restore_checkpoint(&mut self, id: u32) -> Result<SessionStateSnapshot, String> {
        let (meta, cp) = self
            .checkpoints
            .get_and_touch(id)
            .ok_or_else(|| format!("checkpoint #{id} not found"))?;
        self.soc
            .restore_checkpoint(cp)
            .map_err(|e| format!("failed to restore checkpoint #{id}: {e}"))?;
        self.history.truncate_to_len(meta.history_len);
        self.history.truncate_to_window_idx(meta.window_idx);
        self.last_breakpoint_hit = None;
        self.last_error = None;
        self.running = false;
        self.active_run_start = None;
        Ok(self.snapshot())
    }

    pub fn query_history(
        &self,
        filter: HistoryFilter,
        offset: usize,
        limit: usize,
        newest_first: bool,
    ) -> HistoryPage {
        self.history.query(filter, offset, limit, newest_first)
    }

    pub fn get_history_entry(&self, window_idx: usize) -> Option<HistoryEntry> {
        self.history.get_by_window_idx(window_idx).cloned()
    }

    pub fn fetch_next_request(&self) -> Result<WindowRequest, String> {
        if !self.loaded {
            return Err("no ELF loaded".to_string());
        }
        self.soc
            .fetch_window()
            .map_err(|e| format!("fetch_window failed: {e}"))
    }

    /// Prepares the next window for execution: returns `(window_idx, raw_req, exec_req, is_mdu_lane0, mdu_fence_lane)`.
    pub fn prepare_step(&self) -> Result<(usize, WindowRequest, WindowRequest, bool, Option<usize>), String> {
        if !self.loaded {
            return Err("no ELF loaded".to_string());
        }
        if self.soc.halted {
            return Err("VM is already halted".to_string());
        }
        let req = self
            .soc
            .fetch_window()
            .map_err(|e| format!("fetch_window failed: {e}"))?;
        let window_idx = self.soc.windows_executed as usize;
        if is_rv32m_inst(req.insts[0]) {
            return Ok((window_idx, req, req, true, None));
        }
        let mdu_fence_lane = (1..WINDOW_WIDTH).find(|&w| is_rv32m_inst(req.insts[w]));
        let exec_req = if let Some(m) = mdu_fence_lane {
            let mut masked = req;
            for w in m..WINDOW_WIDTH {
                masked.insts[w] = 0x0000_0013;
                masked.rs1_vals[w] = 0;
                masked.rs2_vals[w] = 0;
            }
            masked
        } else {
            req
        };
        Ok((window_idx, req, exec_req, false, mdu_fence_lane))
    }

    /// Executes one full reference window synchronously (including RV32M lane-0 dispatch).
    pub fn step_window_ref(&mut self) -> Result<StepResult, String> {
        let (window_idx, _raw_req, exec_req, is_mdu, mdu_fence_lane) = self.prepare_step()?;
        if is_mdu {
            return self.commit_mdu_lane0(window_idx, &exec_req);
        }
        let shadow = step_rv32i_window(&exec_req)
            .map_err(|e| format!("reference step failed at w{window_idx}: {e}"))?;
        self.commit_rv32i_window(window_idx, &exec_req, shadow, shadow, mdu_fence_lane, None)
    }

    /// Commits an externally computed (e.g. `local_neural`) RV32I window response against the Rust shadow oracle.
    pub fn commit_external_rv32i(
        &mut self,
        window_idx: usize,
        exec_req: &WindowRequest,
        mut pred: WindowResponse,
        mdu_fence_lane: Option<usize>,
        min_margin: Option<f32>,
    ) -> Result<StepResult, String> {
        let shadow = step_rv32i_window(exec_req)
            .map_err(|e| format!("shadow step failed at w{window_idx}: {e}"))?;
        // Fill semantic scoreboard metadata from shadow oracle for UI & RAW analysis.
        pred.alu_out_valid = shadow.alu_out_valid;
        pred.mem_wdata_valid = shadow.mem_wdata_valid;
        pred.op_kinds = shadow.op_kinds;
        pred.has_raw_hazard = shadow.has_raw_hazard;
        pred.fwd_rs1 = shadow.fwd_rs1;
        pred.fwd_rs2 = shadow.fwd_rs2;
        pred.squashed_by_branch = shadow.squashed_by_branch;

        self.commit_rv32i_window(window_idx, exec_req, pred, shadow, mdu_fence_lane, min_margin)
    }

    fn commit_mdu_lane0(
        &mut self,
        window_idx: usize,
        req: &WindowRequest,
    ) -> Result<StepResult, String> {
        let mdu_op = decode_rv32m(req.insts[0])
            .ok_or_else(|| format!("expected RV32M instruction at w{window_idx} lane 0"))?;
        let pred_val = self
            .mdu
            .execute_mdu(mdu_op as u8, req.rs1_vals[0], req.rs2_vals[0])
            .map_err(|e| format!("MDU failed at w{window_idx}: {e}"))?;
        let ref_val = eval_rv32m_exact(mdu_op, req.rs1_vals[0], req.rs2_vals[0]);

        let rd = ((req.insts[0] >> 7) & 0x1F) as u8;
        let mut resp = WindowResponse::default();
        resp.alu_out[0] = pred_val;
        resp.alu_out_valid[0] = true;
        resp.commit[0] = true;
        resp.rd_we[0] = rd != 0;
        resp.op_kinds[0] = 40 + (mdu_op as u8);
        resp.next_pc = req.pc_base.wrapping_add(4);

        let mut shadow = resp;
        shadow.alu_out[0] = ref_val;

        let mut shadow_diffs = Vec::new();
        if pred_val != ref_val {
            shadow_diffs.push(format!(
                "lane[0].mdu_{}: pred=0x{pred_val:08x} ref=0x{ref_val:08x}",
                mdu_op.name()
            ));
            self.soc.record_shadow_mismatch();
        }

        let prev_uart_len = self.soc.uart_buf.len();
        let (uart_bytes, snap_opt) = self
            .soc
            .commit_window(window_idx, req, &resp, shadow_diffs.clone(), true)
            .map_err(|e| {
                let msg = format!("commit_window (MDU) failed at w{window_idx}: {e}");
                self.last_error = Some(msg.clone());
                msg
            })?;
        self.soc.mdu_ops_executed += 1;
        self.soc.windows_executed += 1;

        self.finalize_step(
            window_idx,
            req,
            resp,
            shadow,
            shadow_diffs,
            prev_uart_len,
            uart_bytes,
            snap_opt,
            true,
        )
    }

    fn commit_rv32i_window(
        &mut self,
        window_idx: usize,
        exec_req: &WindowRequest,
        mut pred: WindowResponse,
        shadow: WindowResponse,
        mdu_fence_lane: Option<usize>,
        min_margin: Option<f32>,
    ) -> Result<StepResult, String> {
        if let Some(m) = min_margin {
            self.soc.update_min_margin(m);
        }

        let shadow_diffs = diff_window_response(&pred, &shadow);
        if !shadow_diffs.is_empty() {
            self.soc.record_shadow_mismatch();
        }

        if let Some(m) = mdu_fence_lane {
            if pred.commit[m] {
                for w in m..WINDOW_WIDTH {
                    pred.commit[w] = false;
                    pred.rd_we[w] = false;
                    pred.mem_op[w] = MemOp::None;
                    pred.alu_out_valid[w] = false;
                    pred.mem_wdata_valid[w] = false;
                }
                pred.halt = false;
                pred.next_pc = exec_req.pc_base.wrapping_add((m as u32) * 4);
            }
        }

        let prev_uart_len = self.soc.uart_buf.len();
        let (uart_bytes, snap_opt) = self
            .soc
            .commit_window(window_idx, exec_req, &pred, shadow_diffs.clone(), true)
            .map_err(|e| {
                let msg = format!("commit_window failed at w{window_idx}: {e}");
                self.last_error = Some(msg.clone());
                msg
            })?;
        self.soc.windows_executed += 1;

        let has_mdu = window_has_mdu(exec_req, &pred);
        self.finalize_step(
            window_idx,
            exec_req,
            pred,
            shadow,
            shadow_diffs,
            prev_uart_len,
            uart_bytes,
            snap_opt,
            has_mdu,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_step(
        &mut self,
        window_idx: usize,
        req: &WindowRequest,
        resp: WindowResponse,
        shadow: WindowResponse,
        shadow_diffs: Vec<String>,
        prev_uart_len: usize,
        uart_bytes: Vec<u8>,
        snap_opt: Option<lainv_soc::WindowSnapshot>,
        has_mdu: bool,
    ) -> Result<StepResult, String> {
        let (raw_depth, is_dual_raw) = compute_raw_metrics(&resp);
        let uart_emitted = String::from_utf8_lossy(&uart_bytes).into_owned();
        let disasms = snap_opt
            .as_ref()
            .map(|s| s.disasms.clone())
            .unwrap_or_else(|| disassemble_window(req));
        let mem_rdata = snap_opt
            .as_ref()
            .map(|s| s.mem_rdata)
            .unwrap_or([None; WINDOW_WIDTH]);
        let retired_count = snap_opt
            .as_ref()
            .map(|s| s.retired_count)
            .unwrap_or_else(|| resp.commit.iter().filter(|&&c| c).count());
        let regs_after = snap_opt
            .as_ref()
            .map(|s| s.regs_after)
            .unwrap_or(self.soc.regs);

        let entry = HistoryEntry {
            window_idx,
            request: *req,
            response: resp,
            shadow,
            disasms,
            mem_rdata,
            retired_count,
            raw_depth,
            is_dual_raw,
            has_mdu,
            shadow_diffs,
            uart_text: uart_emitted.clone(),
            regs_after,
        };
        self.history.push(entry.clone());

        let full_uart = String::from_utf8_lossy(&self.soc.uart_buf);
        let bp_ctx = BreakpointEvalContext {
            window_idx,
            request: &entry.request,
            response: &entry.response,
            raw_depth,
            is_dual_raw,
            has_mdu,
            shadow_diffs: &entry.shadow_diffs,
            prev_uart_len,
            uart_text: &full_uart,
        };
        let bp_hit = self.breakpoints.check(&bp_ctx);
        if bp_hit.is_some() {
            self.last_breakpoint_hit = bp_hit.clone();
        } else {
            self.last_breakpoint_hit = None;
        }

        let uart_total_bytes = self.soc.uart_buf.len();
        Ok(StepResult {
            entry,
            uart_emitted,
            uart_total_bytes,
            bp_hit,
            halted: self.soc.halted,
        })
    }

    /// Commits a counterfactual `WindowResponse` onto the live SoC after auto-saving a
    /// pinned `"pre-intervention"` checkpoint (if one hasn't already been saved for this window).
    pub fn apply_intervention_response(
        &mut self,
        mut resp: WindowResponse,
    ) -> Result<(CheckpointMeta, StepResult), String> {
        if !self.loaded {
            return Err("no ELF loaded".to_string());
        }
        if self.soc.halted {
            return Err("VM is already halted".to_string());
        }
        let window_idx = self.soc.windows_executed as usize;
        let cp_meta = if !self.checkpoints.has_pre_intervention_for_window(window_idx) {
            self.save_checkpoint(Some(format!("pre-intervention @w{window_idx}")), true)
        } else {
            self.checkpoints
                .list()
                .into_iter()
                .rev()
                .find(|m| {
                    m.window_idx == window_idx && m.label.starts_with("pre-intervention")
                })
                .unwrap_or_else(|| {
                    self.save_checkpoint(Some(format!("pre-intervention @w{window_idx}")), true)
                })
        };

        let (_, _, exec_req, is_mdu, mdu_fence_lane) = self.prepare_step()?;
        if is_mdu {
            let mdu_op = decode_rv32m(exec_req.insts[0])
                .ok_or_else(|| "expected RV32M op at lane 0".to_string())?;
            let ref_val = eval_rv32m_exact(mdu_op, exec_req.rs1_vals[0], exec_req.rs2_vals[0]);
            let mut shadow = WindowResponse::default();
            shadow.alu_out[0] = ref_val;
            shadow.alu_out_valid[0] = true;
            shadow.commit[0] = true;
            shadow.rd_we[0] = ((exec_req.insts[0] >> 7) & 0x1F) != 0;
            shadow.op_kinds[0] = 40 + (mdu_op as u8);
            shadow.next_pc = exec_req.pc_base.wrapping_add(4);
            let res = self.commit_rv32i_window(
                window_idx,
                &exec_req,
                resp,
                shadow,
                None,
                None,
            )?;
            return Ok((cp_meta, res));
        }

        let shadow = step_rv32i_window(&exec_req)
            .map_err(|e| format!("shadow step failed at w{window_idx}: {e}"))?;
        resp.alu_out_valid = shadow.alu_out_valid;
        resp.mem_wdata_valid = shadow.mem_wdata_valid;
        resp.op_kinds = shadow.op_kinds;
        resp.has_raw_hazard = shadow.has_raw_hazard;
        resp.fwd_rs1 = shadow.fwd_rs1;
        resp.fwd_rs2 = shadow.fwd_rs2;
        resp.squashed_by_branch = shadow.squashed_by_branch;

        let res = self.commit_rv32i_window(
            window_idx,
            &exec_req,
            resp,
            shadow,
            mdu_fence_lane,
            None,
        )?;
        Ok((cp_meta, res))
    }

    pub fn fast_forward_raw(&mut self, max_steps: usize) -> Result<(bool, Option<StepResult>), String> {
        let mut last = None;
        for _ in 0..max_steps.max(1) {
            if self.soc.halted {
                return Ok((false, last));
            }
            let res = self.step_window_ref()?;
            let matched = res.entry.raw_depth >= 1;
            let halted = res.halted;
            last = Some(res);
            if matched {
                return Ok((true, last));
            }
            if halted {
                return Ok((false, last));
            }
        }
        Ok((false, last))
    }

    pub fn fast_forward_branch(
        &mut self,
        max_steps: usize,
    ) -> Result<(bool, Option<StepResult>), String> {
        let mut last = None;
        for _ in 0..max_steps.max(1) {
            if self.soc.halted {
                return Ok((false, last));
            }
            let res = self.step_window_ref()?;
            let matched = res.entry.response.squashed_by_branch;
            let halted = res.halted;
            last = Some(res);
            if matched {
                return Ok((true, last));
            }
            if halted {
                return Ok((false, last));
            }
        }
        Ok((false, last))
    }

    pub fn snapshot(&self) -> SessionStateSnapshot {
        let uart_total_bytes = self.soc.uart_buf.len();
        let uart_slice = if uart_total_bytes > MAX_UART_SNAPSHOT_BYTES {
            &self.soc.uart_buf[uart_total_bytes - MAX_UART_SNAPSHOT_BYTES..]
        } else {
            &self.soc.uart_buf
        };
        let uart_output = String::from_utf8_lossy(uart_slice).into_owned();

        let windows = self.soc.windows_executed as usize;
        let ipc = if windows > 0 {
            (self.soc.cycles as f64) / (windows as f64)
        } else {
            0.0
        };

        let elapsed = self.total_run_secs
            + self
                .active_run_start
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(0.0);
        let ips = if elapsed > 1e-6 {
            (self.soc.cycles as f64) / elapsed
        } else {
            0.0
        };

        let current_request = if self.loaded && !self.soc.halted {
            self.soc.fetch_window().ok()
        } else {
            None
        };

        let min_margin = if self.soc.min_margin_q16() == i32::MAX {
            None
        } else {
            Some((self.soc.min_margin_q16() as f32) / 65536.0)
        };
        let last_entry = self.history.last().cloned();
        let cpu_windows = windows.saturating_sub(self.soc.mdu_ops_executed as usize);

        SessionStateSnapshot {
            running: self.running,
            paused: self.loaded && !self.running && !self.soc.halted,
            halted: self.soc.halted,
            loaded: self.loaded,
            pause_reason: self
                .last_breakpoint_hit
                .as_ref()
                .map(|h| h.reason.clone()),
            active_preset: self.preset_id.clone(),
            preset_id: self.preset_id.clone(),
            elf_path: self.elf_path.clone(),
            disk_path: self.disk_path.clone(),
            ram_bytes: self.soc.ram_len(),
            backend: self.backend.as_str().to_string(),
            pc: self.soc.pc,
            cycles: self.soc.cycles,
            window_idx: windows,
            mdu_ops: self.soc.mdu_ops_executed,
            ipc,
            ips,
            shadow_mismatches: self.soc.shadow_mismatches(),
            idle_pauses: self.soc.idle_pauses(),
            min_margin_q16: self.soc.min_margin_q16(),
            stats: TelemetryStats {
                cycles: self.soc.cycles,
                windows,
                cpu_windows,
                mdu_ops: self.soc.mdu_ops_executed,
                ipc,
                ips,
                shadow_mismatches: self.soc.shadow_mismatches(),
                idle_pauses: self.soc.idle_pauses(),
                min_margin,
            },
            regs: self.soc.regs,
            uart_output: uart_output.clone(),
            uart_tail: uart_output,
            uart_total_bytes,
            history_len: self.history.len(),
            last_entry: last_entry.clone(),
            last_window: last_entry,
            current_request,
            last_breakpoint_hit: self.last_breakpoint_hit.clone(),
            last_error: self.last_error.clone(),
            breakpoints: self.breakpoints.list(),
            checkpoints: self.checkpoints.list(),
            presets: self.presets.clone(),
        }
    }
}

/// Async shareable controller coordinating `ObservatorySession`, background run loop,
/// `ProbeBridge`, and WebSocket event broadcasts.
#[derive(Clone)]
pub struct ObservatoryHandle {
    pub repo_root: PathBuf,
    pub session: Arc<Mutex<ObservatorySession>>,
    pub probe: ProbeBridge,
    pub events: broadcast::Sender<WsEvent>,
    runner: Arc<Mutex<Option<(Arc<AtomicBool>, JoinHandle<()>)>>>,
}

impl ObservatoryHandle {
    pub fn new(repo_root: PathBuf) -> Self {
        let (events, _) = broadcast::channel(256);
        let probe = ProbeBridge::new(repo_root.clone());
        let session = Arc::new(Mutex::new(ObservatorySession::new(repo_root.clone())));
        Self {
            repo_root,
            session,
            probe,
            events,
            runner: Arc::new(Mutex::new(None)),
        }
    }

    pub fn emit(&self, ev: WsEvent) {
        let _ = self.events.send(ev);
    }

    pub async fn stop_runner(&self) {
        let prev = {
            let mut guard = self.runner.lock().await;
            guard.take()
        };
        if let Some((stop, handle)) = prev {
            stop.store(true, Ordering::SeqCst);
            let _ = handle.await;
        }
        let mut s = self.session.lock().await;
        s.mark_run_stopped();
    }

    pub async fn load(&self, req: LoadRequest) -> Result<SessionStateSnapshot, String> {
        self.stop_runner().await;
        let auto_step = req.auto_step_one.unwrap_or(false);
        let snap = {
            let mut s = self.session.lock().await;
            let mut snap = s.load(req)?;
            if auto_step && !s.is_halted() {
                if let Ok(_) = s.step_window_ref() {
                    snap = s.snapshot();
                }
            }
            snap
        };
        self.emit(WsEvent::Paused {
            reason: "loaded".to_string(),
            hit: None,
            breakpoint_id: None,
            state: Box::new(snap.clone()),
        });
        Ok(snap)
    }

    pub async fn step_once(&self) -> Result<SessionStateSnapshot, String> {
        self.stop_runner().await;
        let backend = { self.session.lock().await.backend() };
        let res = self.execute_single_window(backend).await?;
        let snap = { self.session.lock().await.snapshot() };

        if !res.uart_emitted.is_empty() {
            self.emit(WsEvent::Uart {
                text: res.uart_emitted,
                total_bytes: res.uart_total_bytes,
            });
        }
        if res.halted {
            self.emit(WsEvent::Halted {
                state: Box::new(snap.clone()),
            });
        } else if let Some(hit) = res.bp_hit {
            let bp_id = hit.id;
            self.emit(WsEvent::Paused {
                reason: hit.reason.clone(),
                hit: Some(hit),
                breakpoint_id: Some(bp_id),
                state: Box::new(snap.clone()),
            });
        } else {
            self.emit(WsEvent::Tick {
                state: Box::new(snap.clone()),
            });
        }
        Ok(snap)
    }

    pub async fn execute_single_window(&self, backend: BackendKind) -> Result<StepResult, String> {
        match backend {
            BackendKind::Ref => {
                let mut s = self.session.lock().await;
                s.step_window_ref()
            }
            BackendKind::LocalNeural => {
                let (window_idx, _raw_req, exec_req, is_mdu, mdu_fence_lane) = {
                    let s = self.session.lock().await;
                    s.prepare_step()?
                };
                if is_mdu {
                    let mut s = self.session.lock().await;
                    return s.commit_mdu_lane0(window_idx, &exec_req);
                }
                let (pred, min_margin, _elapsed_ms) = self.probe.step_neural(&exec_req).await?;
                let mut s = self.session.lock().await;
                s.commit_external_rv32i(window_idx, &exec_req, pred, mdu_fence_lane, min_margin)
            }
        }
    }

    pub async fn start_run(&self, max_windows: usize) -> Result<SessionStateSnapshot, String> {
        self.stop_runner().await;
        let (backend, snap) = {
            let mut s = self.session.lock().await;
            if !s.is_loaded() {
                return Err("no ELF loaded".to_string());
            }
            if s.is_halted() {
                return Ok(s.snapshot());
            }
            s.mark_run_started();
            (s.backend(), s.snapshot())
        };

        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let handle = self.clone();

        let join = tokio::spawn(async move {
            let mut executed = 0usize;
            let mut last_tick = Instant::now();
            let mut uart_pending = String::new();
            let mut uart_total = 0usize;

            loop {
                if stop_clone.load(Ordering::SeqCst) {
                    let s_snap = {
                        let mut s = handle.session.lock().await;
                        s.mark_run_stopped();
                        s.snapshot()
                    };
                    if !uart_pending.is_empty() {
                        handle.emit(WsEvent::Uart {
                            text: std::mem::take(&mut uart_pending),
                            total_bytes: uart_total,
                        });
                    }
                    handle.emit(WsEvent::Paused {
                        reason: "paused".to_string(),
                        hit: None,
                        breakpoint_id: None,
                        state: Box::new(s_snap),
                    });
                    break;
                }

                if max_windows > 0 && executed >= max_windows {
                    let s_snap = {
                        let mut s = handle.session.lock().await;
                        s.mark_run_stopped();
                        s.snapshot()
                    };
                    if !uart_pending.is_empty() {
                        handle.emit(WsEvent::Uart {
                            text: std::mem::take(&mut uart_pending),
                            total_bytes: uart_total,
                        });
                    }
                    handle.emit(WsEvent::Paused {
                        reason: format!("reached max_windows={max_windows}"),
                        hit: None,
                        breakpoint_id: None,
                        state: Box::new(s_snap),
                    });
                    break;
                }

                match backend {
                    BackendKind::Ref => {
                        let remaining = if max_windows > 0 {
                            (max_windows - executed).min(REF_BATCH_WINDOWS)
                        } else {
                            REF_BATCH_WINDOWS
                        };
                        let mut stop_reason: Option<(String, Option<BreakpointHit>, bool)> = None;
                        let batch_err: Option<String> = {
                            let mut s = handle.session.lock().await;
                            let mut err = None;
                            for _ in 0..remaining {
                                if stop_clone.load(Ordering::SeqCst) {
                                    break;
                                }
                                if s.is_halted() {
                                    stop_reason = Some(("halted".to_string(), None, true));
                                    break;
                                }
                                match s.step_window_ref() {
                                    Ok(res) => {
                                        executed += 1;
                                        if !res.uart_emitted.is_empty() {
                                            uart_pending.push_str(&res.uart_emitted);
                                            uart_total = res.uart_total_bytes;
                                        }
                                        if res.halted {
                                            stop_reason =
                                                Some(("halted".to_string(), None, true));
                                            break;
                                        }
                                        if let Some(hit) = res.bp_hit {
                                            stop_reason =
                                                Some((hit.reason.clone(), Some(hit), false));
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        s.last_error = Some(e.clone());
                                        err = Some(e);
                                        break;
                                    }
                                }
                            }
                            if stop_reason.is_some() || err.is_some() {
                                s.mark_run_stopped();
                            }
                            err
                        };

                        if let Some(e) = batch_err {
                            handle.emit(WsEvent::Error { message: e });
                            let s_snap = handle.session.lock().await.snapshot();
                            handle.emit(WsEvent::Paused {
                                reason: "error".to_string(),
                                hit: None,
                                breakpoint_id: None,
                                state: Box::new(s_snap),
                            });
                            break;
                        }

                        if !uart_pending.is_empty() {
                            handle.emit(WsEvent::Uart {
                                text: std::mem::take(&mut uart_pending),
                                total_bytes: uart_total,
                            });
                        }

                        if let Some((reason, hit, is_halt)) = stop_reason {
                            let s_snap = handle.session.lock().await.snapshot();
                            if is_halt {
                                handle.emit(WsEvent::Halted {
                                    state: Box::new(s_snap),
                                });
                            } else {
                                handle.emit(WsEvent::Paused {
                                    reason,
                                    breakpoint_id: hit.as_ref().map(|h| h.id),
                                    hit,
                                    state: Box::new(s_snap),
                                });
                            }
                            break;
                        }

                        if last_tick.elapsed() >= Duration::from_millis(WS_TICK_THROTTLE_MS) {
                            let s_snap = handle.session.lock().await.snapshot();
                            handle.emit(WsEvent::Tick {
                                state: Box::new(s_snap),
                            });
                            last_tick = Instant::now();
                        }

                        tokio::task::yield_now().await;
                    }
                    BackendKind::LocalNeural => {
                        match handle.execute_single_window(BackendKind::LocalNeural).await {
                            Ok(res) => {
                                executed += 1;
                                if !res.uart_emitted.is_empty() {
                                    handle.emit(WsEvent::Uart {
                                        text: res.uart_emitted,
                                        total_bytes: res.uart_total_bytes,
                                    });
                                }
                                if res.halted {
                                    let s_snap = {
                                        let mut s = handle.session.lock().await;
                                        s.mark_run_stopped();
                                        s.snapshot()
                                    };
                                    handle.emit(WsEvent::Halted {
                                        state: Box::new(s_snap),
                                    });
                                    break;
                                }
                                if let Some(hit) = res.bp_hit {
                                    let s_snap = {
                                        let mut s = handle.session.lock().await;
                                        s.mark_run_stopped();
                                        s.snapshot()
                                    };
                                    let bp_id = hit.id;
                                    handle.emit(WsEvent::Paused {
                                        reason: hit.reason.clone(),
                                        hit: Some(hit),
                                        breakpoint_id: Some(bp_id),
                                        state: Box::new(s_snap),
                                    });
                                    break;
                                }
                                if last_tick.elapsed() >= Duration::from_millis(WS_TICK_THROTTLE_MS)
                                {
                                    let s_snap = handle.session.lock().await.snapshot();
                                    handle.emit(WsEvent::Tick {
                                        state: Box::new(s_snap),
                                    });
                                    last_tick = Instant::now();
                                }
                            }
                            Err(e) => {
                                let s_snap = {
                                    let mut s = handle.session.lock().await;
                                    s.last_error = Some(e.clone());
                                    s.mark_run_stopped();
                                    s.snapshot()
                                };
                                handle.emit(WsEvent::Error { message: e });
                                handle.emit(WsEvent::Paused {
                                    reason: "error".to_string(),
                                    hit: None,
                                    breakpoint_id: None,
                                    state: Box::new(s_snap),
                                });
                                break;
                            }
                        }
                        tokio::task::yield_now().await;
                    }
                }
            }
        });

        let mut guard = self.runner.lock().await;
        *guard = Some((stop, join));
        Ok(snap)
    }

    pub async fn pause(&self) -> SessionStateSnapshot {
        self.stop_runner().await;
        let snap = self.session.lock().await.snapshot();
        self.emit(WsEvent::Paused {
            reason: "paused".to_string(),
            hit: None,
            breakpoint_id: None,
            state: Box::new(snap.clone()),
        });
        snap
    }

    pub async fn fast_forward_raw(&self, max_steps: usize) -> Result<(bool, SessionStateSnapshot), String> {
        self.stop_runner().await;
        let (found, uart_delta, uart_total, snap) = {
            let mut s = self.session.lock().await;
            let prev_uart = s.soc.uart_buf.len();
            let (found, _last) = s.fast_forward_raw(max_steps)?;
            let uart_total = s.soc.uart_buf.len();
            let uart_delta = if uart_total > prev_uart {
                String::from_utf8_lossy(&s.soc.uart_buf[prev_uart..]).into_owned()
            } else {
                String::new()
            };
            (found, uart_delta, uart_total, s.snapshot())
        };
        if !uart_delta.is_empty() {
            self.emit(WsEvent::Uart {
                text: uart_delta,
                total_bytes: uart_total,
            });
        }
        self.emit(WsEvent::Paused {
            reason: if found {
                "fast_forward_raw".to_string()
            } else {
                "fast_forward_raw_not_found".to_string()
            },
            hit: None,
            breakpoint_id: None,
            state: Box::new(snap.clone()),
        });
        Ok((found, snap))
    }

    pub async fn fast_forward_branch(
        &self,
        max_steps: usize,
    ) -> Result<(bool, SessionStateSnapshot), String> {
        self.stop_runner().await;
        let (found, uart_delta, uart_total, snap) = {
            let mut s = self.session.lock().await;
            let prev_uart = s.soc.uart_buf.len();
            let (found, _last) = s.fast_forward_branch(max_steps)?;
            let uart_total = s.soc.uart_buf.len();
            let uart_delta = if uart_total > prev_uart {
                String::from_utf8_lossy(&s.soc.uart_buf[prev_uart..]).into_owned()
            } else {
                String::new()
            };
            (found, uart_delta, uart_total, s.snapshot())
        };
        if !uart_delta.is_empty() {
            self.emit(WsEvent::Uart {
                text: uart_delta,
                total_bytes: uart_total,
            });
        }
        self.emit(WsEvent::Paused {
            reason: if found {
                "fast_forward_branch".to_string()
            } else {
                "fast_forward_branch_not_found".to_string()
            },
            hit: None,
            breakpoint_id: None,
            state: Box::new(snap.clone()),
        });
        Ok((found, snap))
    }

    pub async fn apply_intervention(
        &self,
        resp: WindowResponse,
    ) -> Result<(CheckpointMeta, SessionStateSnapshot), String> {
        self.stop_runner().await;
        let (meta, res, snap) = {
            let mut s = self.session.lock().await;
            let (meta, res) = s.apply_intervention_response(resp)?;
            (meta, res, s.snapshot())
        };
        if !res.uart_emitted.is_empty() {
            self.emit(WsEvent::Uart {
                text: res.uart_emitted,
                total_bytes: res.uart_total_bytes,
            });
        }
        if res.halted {
            self.emit(WsEvent::Halted {
                state: Box::new(snap.clone()),
            });
        } else {
            self.emit(WsEvent::Tick {
                state: Box::new(snap.clone()),
            });
        }
        Ok((meta, snap))
    }

    pub async fn restore_checkpoint(&self, id: u32) -> Result<SessionStateSnapshot, String> {
        self.stop_runner().await;
        let snap = {
            let mut s = self.session.lock().await;
            s.restore_checkpoint(id)?
        };
        self.emit(WsEvent::Paused {
            reason: format!("restored checkpoint #{id}"),
            hit: None,
            breakpoint_id: None,
            state: Box::new(snap.clone()),
        });
        Ok(snap)
    }

    pub async fn state(&self) -> SessionStateSnapshot {
        self.session.lock().await.snapshot()
    }
}
