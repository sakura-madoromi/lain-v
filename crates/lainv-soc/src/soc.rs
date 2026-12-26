//! Configurable RV32I/M SoC shell: dynamic RAM (`Soc::new()` = 64 KiB, `Soc::with_ram_size()`
//! e.g. 2 MiB `DEFAULT_NAVI_RAM_SIZE`), 32x32-bit Register File, Virtual UART TX/RX + Status,
//! Virtual Ethernet NIC, Configurable Wall/Virtual Timer, Unified Event Controller (`EVT_WAIT`
//! zero-lost-wakeup idle pause), Virtual Block Device, Extended System Telemetry, ELF32 loader,
//! and binary Execution Checkpoint/Restore.
//!
//! Designed so either the Rust reference core OR a neural `LainVCore` can drive execution
//! with strictly committed-only MMIO side effects.

use std::collections::VecDeque;
use std::fmt;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::block::{VirtBlockDevice, BLK_SECTOR_SIZE};
use crate::mdu::{decode_rv32m, eval_rv32m_exact, is_rv32m_inst, MduBackend, ReferenceMduBackend};
use crate::net::{
    LainVNetNic, NetBackend, SYS_CYCLES_LO_ADDR, SYS_MDU_OPS_LO_ADDR, SYS_UPTIME_MS_ADDR,
    SYS_WINDOWS_LO_ADDR,
};
use crate::rv32i::{
    disassemble, rd_field, rs1_field, rs2_field, step_rv32i, MemOp, StepInput, StepOutput,
};
use crate::superscalar::{
    diff_window_response, disassemble_window, step_rv32i_window, window_rd_indices,
    ReferenceWindowBackend, WindowBackend, WindowMismatch, WindowRequest, WindowResponse,
    WindowRunOutcome, WindowSnapshot, WINDOW_WIDTH,
};

// =============================================================================
// Memory & MMIO Address Map Constants
// =============================================================================

pub const RAM_SIZE: usize = 64 * 1024; // Legacy 64 KB linear RAM at 0x0000_0000..0x0000_FFFF
pub const DEFAULT_NAVI_RAM_SIZE: usize = 2 * 1024 * 1024; // 2 MiB default RAM for NAVI OS

// UART MMIO (0x1000_0000..0x1000_001F)
pub const UART_TX_ADDR: u32 = 0x1000_0000;
pub const UART_RX_DATA_ADDR: u32 = 0x1000_0004;
pub const UART_STATUS_ADDR: u32 = 0x1000_0008;
pub const UART_RX_LEN_ADDR: u32 = 0x1000_000C;

pub const UART_STATUS_RX_READY: u32 = 1 << 0;
pub const UART_STATUS_TX_READY: u32 = 1 << 1;
pub const UART_STATUS_RX_EOF: u32 = 1 << 2;
pub const UART_RX_EMPTY: u32 = 0xFFFF_FFFF;

// Extended System Telemetry MMIO (0x1000_0200..0x1000_0234)
// (0x1000_0200..=0x1000_020C are defined in `net.rs` and re-exported from `lib.rs`.)
pub const SYS_RAM_BYTES_ADDR: u32 = 0x1000_0210;
pub const SYS_BACKEND_ID_ADDR: u32 = 0x1000_0214;
pub const SYS_SHADOW_MISMATCHES_ADDR: u32 = 0x1000_0218;
pub const SYS_MIN_MARGIN_Q16_ADDR: u32 = 0x1000_021C;
pub const SYS_CYCLES_HI_ADDR: u32 = 0x1000_0220;
pub const SYS_WINDOWS_HI_ADDR: u32 = 0x1000_0224;
pub const SYS_WALL_MS_ADDR: u32 = 0x1000_0228;
pub const SYS_IDLE_PAUSES_ADDR: u32 = 0x1000_022C;
pub const SYS_IDLE_MS_ADDR: u32 = 0x1000_0230;
pub const SYS_SHUTDOWN_ADDR: u32 = 0x1000_0234;

// Standard backend IDs for SYS_BACKEND_ID
pub const BACKEND_ID_REF: u32 = 0;
pub const BACKEND_ID_CUDA_FP16: u32 = 1;
pub const BACKEND_ID_CUDA_W8A16: u32 = 2;
pub const BACKEND_ID_CUDA_GPUVM_FP16: u32 = 3;
pub const BACKEND_ID_CUDA_GPUVM_W8A16: u32 = 4;
pub const BACKEND_ID_PYTORCH: u32 = 5;

// Configurable Virtual Timer MMIO (0x1000_0300..0x1000_031F)
pub const TIMER_NOW_MS_LO_ADDR: u32 = 0x1000_0300;
pub const TIMER_NOW_MS_HI_ADDR: u32 = 0x1000_0304;
pub const TIMER_CMP_MS_LO_ADDR: u32 = 0x1000_0308;
pub const TIMER_CMP_MS_HI_ADDR: u32 = 0x1000_030C;
pub const TIMER_CTRL_ADDR: u32 = 0x1000_0310;

pub const TIMER_CTRL_ARMED: u32 = 1 << 0;
pub const TIMER_CTRL_FIRED: u32 = 1 << 1;

// Unified Event Controller MMIO (0x1000_0400..0x1000_041F)
pub const EVT_PENDING_ADDR: u32 = 0x1000_0400;
pub const EVT_ACK_ADDR: u32 = 0x1000_0404;
pub const EVT_SW_WAKE_ADDR: u32 = 0x1000_0408;
pub const EVT_WAIT_MASK_ADDR: u32 = 0x1000_040C;
pub const EVT_WAIT_TIMEOUT_MS_ADDR: u32 = 0x1000_0410;
pub const EVT_WAIT_ADDR: u32 = 0x1000_0414;

pub const EVT_UART_RX: u32 = 1 << 0;
pub const EVT_NET_RX: u32 = 1 << 1;
pub const EVT_TIMER: u32 = 1 << 2;
pub const EVT_DISK: u32 = 1 << 3;
pub const EVT_WAKE: u32 = 1 << 4;
pub const EVT_ALL_MASK: u32 = 0x1F;

pub const DEFAULT_EVT_WAIT_CAP_MS: u64 = 50;
const NIC_POLL_SLICE_MS: u64 = 5;

const CHECKPOINT_MAGIC: &[u8; 8] = b"LVCP0001";
const CHECKPOINT_VERSION: u32 = 1;

// =============================================================================
// Error, Clock, Event Notifier & UART RX State
// =============================================================================

#[derive(Debug, Clone)]
pub enum SocError {
    InvalidElf(String),
    MemoryOutOfBounds { addr: u32, size: usize },
    MisalignedAccess { addr: u32, align: usize },
    InvalidInstruction(String),
    StepLimitExceeded { max_cycles: usize },
}

impl fmt::Display for SocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidElf(msg) => write!(f, "invalid ELF32: {msg}"),
            Self::MemoryOutOfBounds { addr, size } => {
                write!(f, "memory access out of bounds: addr=0x{addr:08x}, size={size}")
            }
            Self::MisalignedAccess { addr, align } => {
                write!(f, "misaligned memory access: addr=0x{addr:08x}, align={align}")
            }
            Self::InvalidInstruction(msg) => write!(f, "{msg}"),
            Self::StepLimitExceeded { max_cycles } => {
                write!(f, "cycle limit ({max_cycles}) exceeded")
            }
        }
    }
}

impl std::error::Error for SocError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ClockMode {
    #[default]
    WallClock,
    Virtual {
        insts_per_ms: u64,
    },
}

/// Generation-counted condition variable hub used by UART RX, NIC RX, block completions,
/// and software wakeups to eliminate lost wakeups in `EVT_WAIT`.
#[derive(Debug, Clone)]
pub struct EventNotifier {
    inner: Arc<(Mutex<u64>, Condvar)>,
}

impl Default for EventNotifier {
    fn default() -> Self {
        Self::new()
    }
}

impl EventNotifier {
    pub fn new() -> Self {
        Self {
            inner: Arc::new((Mutex::new(0u64), Condvar::new())),
        }
    }

    pub fn notify(&self) {
        let (lock, cvar) = &*self.inner;
        let mut gen = lock.lock().unwrap_or_else(|e| e.into_inner());
        *gen = gen.wrapping_add(1);
        cvar.notify_all();
    }

    pub fn generation(&self) -> u64 {
        let (lock, _) = &*self.inner;
        *lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Block until generation advances from `seen_gen` or `timeout` elapses.
    /// Returns `true` if notified (generation changed), `false` if timed out.
    pub fn wait_since(&self, seen_gen: u64, timeout: Duration) -> bool {
        let (lock, cvar) = &*self.inner;
        let mut gen = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *gen != seen_gen {
            return true;
        }
        if timeout.is_zero() {
            return false;
        }
        let deadline = Instant::now() + timeout;
        while *gen == seen_gen {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, timed_out) = cvar
                .wait_timeout(gen, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            gen = guard;
            if *gen != seen_gen {
                return true;
            }
            if timed_out.timed_out() {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Default)]
pub struct UartRxState {
    fifo: VecDeque<u8>,
    eof: bool,
}

impl UartRxState {
    pub fn len(&self) -> usize {
        self.fifo.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fifo.is_empty()
    }

    pub fn eof(&self) -> bool {
        self.eof
    }

    pub fn status_reg(&self) -> u32 {
        let mut st = UART_STATUS_TX_READY;
        if !self.fifo.is_empty() {
            st |= UART_STATUS_RX_READY;
        }
        if self.eof && self.fifo.is_empty() {
            st |= UART_STATUS_RX_EOF;
        }
        st
    }

    pub fn has_event(&self) -> bool {
        !self.fifo.is_empty() || self.eof
    }
}

/// Cloneable thread-safe UART RX producer handle (e.g. for a host stdin reader thread).
#[derive(Debug, Clone)]
pub struct UartRxHandle {
    state: Arc<(Mutex<UartRxState>, Condvar)>,
    notifier: EventNotifier,
}

impl UartRxHandle {
    pub fn new(notifier: EventNotifier) -> Self {
        Self {
            state: Arc::new((Mutex::new(UartRxState::default()), Condvar::new())),
            notifier,
        }
    }

    pub fn push(&self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        {
            let (lock, cvar) = &*self.state;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.fifo.extend(bytes.iter().copied());
            cvar.notify_all();
        }
        self.notifier.notify();
    }

    pub fn push_byte(&self, byte: u8) {
        self.push(&[byte]);
    }

    pub fn set_eof(&self) {
        {
            let (lock, cvar) = &*self.state;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.eof = true;
            cvar.notify_all();
        }
        self.notifier.notify();
    }

    pub fn clear(&self) {
        let (lock, _) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.fifo.clear();
        st.eof = false;
    }

    pub fn pop_u32(&self) -> u32 {
        let (lock, _) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.fifo.pop_front().map(|b| b as u32).unwrap_or(UART_RX_EMPTY)
    }

    pub fn peek_u32(&self) -> u32 {
        let (lock, _) = &*self.state;
        let st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.fifo.front().map(|&b| b as u32).unwrap_or(UART_RX_EMPTY)
    }

    pub fn status_reg(&self) -> u32 {
        let (lock, _) = &*self.state;
        let st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.status_reg()
    }

    pub fn len(&self) -> usize {
        let (lock, _) = &*self.state;
        let st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn has_event(&self) -> bool {
        let (lock, _) = &*self.state;
        let st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.has_event()
    }
}

// =============================================================================
// Snapshots, Outcomes & Checkpoint Types
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CycleSnapshot {
    pub cycle: usize,
    pub pc: u32,
    pub inst: u32,
    pub op_kind: u8,
    pub disasm: String,
    pub rs1_idx: u8,
    pub rs2_idx: u8,
    pub rs1_val: u32,
    pub rs2_val: u32,
    pub rd_idx: u8,
    pub rd_we: bool,
    pub rd_val_valid: bool,
    pub rd_written: u32,
    pub next_pc: u32,
    pub mem_op: u8,
    pub mem_addr: u32,
    pub mem_addr_valid: bool,
    pub mem_wdata: u32,
    pub mem_wdata_valid: bool,
    pub mem_rdata: Option<u32>,
    pub branch_taken: bool,
    pub halt: bool,
    pub uart_tx_hit: bool,
    pub uart_char: Option<char>,
    pub regs_after: [u32; 32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunOutcome {
    pub cycles: usize,
    pub halted: bool,
    pub final_pc: u32,
    pub regs: [u32; 32],
    pub uart_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocCheckpoint {
    pub version: u32,
    pub regs: [u32; 32],
    pub pc: u32,
    pub ram: Vec<u8>,
    pub uart_buf: Vec<u8>,
    pub cycles: usize,
    pub halted: bool,
    pub windows_executed: u64,
    pub mdu_ops_executed: u64,
    pub clock_mode: ClockMode,
    pub virtual_now_ms: u64,
    pub virtual_inst_rem: u64,
    pub wall_elapsed_ms: u64,
    pub timer_cmp_ms: u64,
    pub timer_armed: bool,
    pub timer_fired: bool,
    pub evt_latches: u32,
    pub evt_wait_mask: u32,
    pub evt_wait_timeout_ms: u32,
    pub backend_id: u32,
    pub shadow_mismatches: u64,
    pub min_margin_q16: i32,
    pub idle_pauses: u64,
    pub idle_ms: u64,
    pub shutdown_code: Option<u32>,
    pub blk_sector_idx: u32,
    pub blk_err_code: u32,
    pub blk_has_error: bool,
    pub blk_sector_buf: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointHeader {
    version: u32,
    regs: [u32; 32],
    pc: u32,
    ram_len: usize,
    uart_buf: Vec<u8>,
    cycles: usize,
    halted: bool,
    windows_executed: u64,
    mdu_ops_executed: u64,
    clock_mode: ClockMode,
    virtual_now_ms: u64,
    virtual_inst_rem: u64,
    wall_elapsed_ms: u64,
    timer_cmp_ms: u64,
    timer_armed: bool,
    timer_fired: bool,
    evt_latches: u32,
    evt_wait_mask: u32,
    evt_wait_timeout_ms: u32,
    backend_id: u32,
    shadow_mismatches: u64,
    min_margin_q16: i32,
    idle_pauses: u64,
    idle_ms: u64,
    shutdown_code: Option<u32>,
    blk_sector_idx: u32,
    blk_err_code: u32,
    blk_has_error: bool,
}

// =============================================================================
// Soc Struct
// =============================================================================

pub struct Soc {
    pub regs: [u32; 32],
    pub pc: u32,
    pub ram: Vec<u8>,
    pub uart_buf: Vec<u8>,
    pub cycles: usize,
    pub halted: bool,
    pub nic: LainVNetNic,
    pub block: VirtBlockDevice,
    pub boot_instant: Instant,
    pub windows_executed: u64,
    pub mdu_ops_executed: u64,
    // UART RX & live TX hook
    event_notifier: EventNotifier,
    uart_rx: UartRxHandle,
    uart_tx_hook: Option<Box<dyn FnMut(u8) + Send>>,
    // Clock & Virtual Timer
    clock_mode: ClockMode,
    virtual_now_ms: u64,
    virtual_inst_rem: u64,
    wall_elapsed_offset_ms: u64,
    timer_cmp_ms: u64,
    timer_armed: bool,
    timer_fired: bool,
    // Unified Event Controller
    evt_latches: u32,
    evt_wait_mask: u32,
    evt_wait_timeout_ms: u32,
    // Extended System Telemetry & Shutdown
    backend_id: u32,
    shadow_mismatches: u64,
    min_margin_q16: i32,
    idle_pauses: u64,
    idle_ms: u64,
    shutdown_code: Option<u32>,
}

impl fmt::Debug for Soc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Soc")
            .field("pc", &format_args!("0x{:08x}", self.pc))
            .field("ram_len", &self.ram.len())
            .field("cycles", &self.cycles)
            .field("halted", &self.halted)
            .field("windows_executed", &self.windows_executed)
            .field("mdu_ops_executed", &self.mdu_ops_executed)
            .field("clock_mode", &self.clock_mode)
            .field("backend_id", &self.backend_id)
            .field("shadow_mismatches", &self.shadow_mismatches)
            .field("idle_pauses", &self.idle_pauses)
            .field("idle_ms", &self.idle_ms)
            .field("has_uart_tx_hook", &self.uart_tx_hook.is_some())
            .field("nic", &self.nic)
            .field("block", &self.block)
            .finish()
    }
}

impl Default for Soc {
    fn default() -> Self {
        Self::new()
    }
}

impl Soc {
    /// Construct a legacy 64 KiB RAM SoC (`RAM_SIZE`).
    pub fn new() -> Self {
        Self::with_ram_size(RAM_SIZE)
    }

    /// Construct a SoC with configurable linear RAM size (e.g. `DEFAULT_NAVI_RAM_SIZE` = 2 MiB).
    pub fn with_ram_size(ram_size: usize) -> Self {
        let notifier = EventNotifier::new();
        let uart_rx = UartRxHandle::new(notifier.clone());
        Self {
            regs: [0u32; 32],
            pc: 0,
            ram: vec![0u8; ram_size],
            uart_buf: Vec::new(),
            cycles: 0,
            halted: false,
            nic: LainVNetNic::new(),
            block: VirtBlockDevice::empty(),
            boot_instant: Instant::now(),
            windows_executed: 0,
            mdu_ops_executed: 0,
            event_notifier: notifier,
            uart_rx,
            uart_tx_hook: None,
            clock_mode: ClockMode::WallClock,
            virtual_now_ms: 0,
            virtual_inst_rem: 0,
            wall_elapsed_offset_ms: 0,
            timer_cmp_ms: 0,
            timer_armed: false,
            timer_fired: false,
            evt_latches: 0,
            evt_wait_mask: EVT_ALL_MASK,
            evt_wait_timeout_ms: 0,
            backend_id: BACKEND_ID_REF,
            shadow_mismatches: 0,
            min_margin_q16: i32::MAX,
            idle_pauses: 0,
            idle_ms: 0,
            shutdown_code: None,
        }
    }

    #[inline]
    pub fn ram_len(&self) -> usize {
        self.ram.len()
    }

    pub fn attach_net_backend(&mut self, mut backend: Box<dyn NetBackend>) {
        backend.set_event_notifier(Some(self.event_notifier.clone()));
        self.nic.attach_backend(backend);
    }

    pub fn attach_block_device(&mut self, dev: VirtBlockDevice) {
        self.block = dev;
    }

    pub fn event_notifier(&self) -> EventNotifier {
        self.event_notifier.clone()
    }

    pub fn uart_rx_handle(&self) -> UartRxHandle {
        self.uart_rx.clone()
    }

    pub fn push_uart_rx(&self, bytes: &[u8]) {
        self.uart_rx.push(bytes);
    }

    pub fn set_uart_eof(&self) {
        self.uart_rx.set_eof();
    }

    pub fn clear_uart_rx(&self) {
        self.uart_rx.clear();
    }

    pub fn set_uart_tx_hook<F: FnMut(u8) + Send + 'static>(&mut self, hook: F) {
        self.uart_tx_hook = Some(Box::new(hook));
    }

    pub fn clear_uart_tx_hook(&mut self) {
        self.uart_tx_hook = None;
    }

    pub fn trigger_wake(&mut self) {
        self.evt_latches |= EVT_WAKE;
        self.event_notifier.notify();
    }

    pub fn set_clock_mode(&mut self, mode: ClockMode) {
        self.clock_mode = mode;
    }

    pub fn clock_mode(&self) -> ClockMode {
        self.clock_mode
    }

    pub fn wall_ms(&self) -> u64 {
        self.wall_elapsed_offset_ms
            .saturating_add(self.boot_instant.elapsed().as_millis() as u64)
    }

    pub fn now_ms(&self) -> u64 {
        match self.clock_mode {
            ClockMode::WallClock => self.wall_ms(),
            ClockMode::Virtual { .. } => self.virtual_now_ms,
        }
    }

    pub fn set_backend_id(&mut self, id: u32) {
        self.backend_id = id;
    }

    pub fn backend_id(&self) -> u32 {
        self.backend_id
    }

    pub fn record_shadow_mismatch(&mut self) {
        self.shadow_mismatches = self.shadow_mismatches.saturating_add(1);
    }

    pub fn shadow_mismatches(&self) -> u64 {
        self.shadow_mismatches
    }

    pub fn update_min_margin(&mut self, margin: f32) {
        if !margin.is_finite() {
            return;
        }
        let q16 = ((margin as f64) * 65536.0)
            .round()
            .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        self.update_min_margin_q16(q16);
    }

    pub fn update_min_margin_q16(&mut self, margin_q16: i32) {
        if margin_q16 < self.min_margin_q16 {
            self.min_margin_q16 = margin_q16;
        }
    }

    pub fn min_margin_q16(&self) -> i32 {
        self.min_margin_q16
    }

    pub fn idle_pauses(&self) -> u64 {
        self.idle_pauses
    }

    pub fn idle_ms(&self) -> u64 {
        self.idle_ms
    }

    pub fn shutdown_code(&self) -> Option<u32> {
        self.shutdown_code
    }

    #[inline]
    fn advance_virtual_clock(&mut self, insts: u64) {
        if let ClockMode::Virtual { insts_per_ms } = self.clock_mode {
            let ipm = insts_per_ms.max(1);
            let total = self.virtual_inst_rem.saturating_add(insts);
            let delta_ms = total / ipm;
            self.virtual_inst_rem = total % ipm;
            if delta_ms > 0 {
                self.virtual_now_ms = self.virtual_now_ms.saturating_add(delta_ms);
            }
        }
    }

    #[inline]
    fn emit_uart_byte(&mut self, b: u8) {
        self.uart_buf.push(b);
        if let Some(ref mut hook) = self.uart_tx_hook {
            hook(b);
        }
    }

    fn update_timer_fired(&mut self) -> bool {
        if self.timer_armed && self.now_ms() >= self.timer_cmp_ms {
            self.timer_fired = true;
        }
        self.timer_fired
    }

    fn timer_pending_peek(&self) -> bool {
        self.timer_fired || (self.timer_armed && self.now_ms() >= self.timer_cmp_ms)
    }

    fn compute_evt_pending_peek(&self) -> u32 {
        let mut pending = self.evt_latches & (EVT_DISK | EVT_WAKE);
        if self.uart_rx.has_event() {
            pending |= EVT_UART_RX;
        }
        if self.nic.is_rx_ready_peek() {
            pending |= EVT_NET_RX;
        }
        if self.timer_pending_peek() {
            pending |= EVT_TIMER;
        }
        pending
    }

    fn compute_evt_pending_commit(&mut self) -> u32 {
        let mut pending = self.evt_latches & (EVT_DISK | EVT_WAKE);
        if self.uart_rx.has_event() {
            pending |= EVT_UART_RX;
        }
        if self.nic.poll_rx_ready() {
            pending |= EVT_NET_RX;
        }
        if self.update_timer_fired() {
            pending |= EVT_TIMER;
        }
        pending
    }

    /// Committed `EVT_WAIT` implementation: zero-lost-wakeup check before sleeping/fast-forwarding.
    fn evt_wait_commit(&mut self) -> u32 {
        let mask = self.evt_wait_mask;
        let gen = self.event_notifier.generation();
        let pending = self.compute_evt_pending_commit();
        if (pending & mask) != 0 {
            return pending;
        }

        // Fast-forward deterministic virtual clock without burning host wall time.
        if let ClockMode::Virtual { .. } = self.clock_mode {
            let now = self.virtual_now_ms;
            let target = if (mask & EVT_TIMER) != 0 && self.timer_armed && self.timer_cmp_ms > now {
                if self.evt_wait_timeout_ms > 0 {
                    self.timer_cmp_ms
                        .min(now.saturating_add(self.evt_wait_timeout_ms as u64))
                } else {
                    self.timer_cmp_ms
                }
            } else {
                let delta = if self.evt_wait_timeout_ms > 0 {
                    self.evt_wait_timeout_ms as u64
                } else {
                    DEFAULT_EVT_WAIT_CAP_MS
                };
                now.saturating_add(delta)
            };
            let advanced = target.saturating_sub(now);
            self.virtual_now_ms = target;
            self.idle_pauses = self.idle_pauses.saturating_add(1);
            self.idle_ms = self.idle_ms.saturating_add(advanced);
            return self.compute_evt_pending_commit();
        }

        // Wall-clock idle pause: sleep on generation-counted condvar until event or deadline.
        let pause_start = Instant::now();
        let start_ms = self.wall_ms();
        let wait_timer = (mask & EVT_TIMER) != 0 && self.timer_armed;
        let deadline_ms = if self.evt_wait_timeout_ms > 0 {
            let t_out = start_ms.saturating_add(self.evt_wait_timeout_ms as u64);
            if wait_timer {
                t_out.min(self.timer_cmp_ms)
            } else {
                t_out
            }
        } else if wait_timer {
            self.timer_cmp_ms
        } else {
            start_ms.saturating_add(DEFAULT_EVT_WAIT_CAP_MS)
        };

        let needs_nic_poll = (mask & EVT_NET_RX) != 0
            && self.nic.backend().link_up()
            && !self.nic.backend_notifies_event_hub();

        let mut seen_gen = gen;
        let final_pending = loop {
            let now_ms = self.wall_ms();
            if now_ms >= deadline_ms {
                break self.compute_evt_pending_commit();
            }
            let remaining_ms = deadline_ms - now_ms;
            let slice_ms = if needs_nic_poll {
                remaining_ms.min(NIC_POLL_SLICE_MS)
            } else {
                remaining_ms
            };

            let _notified = self
                .event_notifier
                .wait_since(seen_gen, Duration::from_millis(slice_ms));
            seen_gen = self.event_notifier.generation();
            let p = self.compute_evt_pending_commit();
            if (p & mask) != 0 {
                break p;
            }
        };

        self.idle_pauses = self.idle_pauses.saturating_add(1);
        self.idle_ms = self
            .idle_ms
            .saturating_add(pause_start.elapsed().as_millis() as u64);
        final_pending
    }

    /// Minimal zero-dependency ELF32 little-endian RISC-V loader (PT_LOAD segments).
    pub fn load_elf(&mut self, bytes: &[u8]) -> Result<u32, SocError> {
        let ram_len = self.ram.len();
        if bytes.len() < 52 {
            return Err(SocError::InvalidElf("file smaller than ELF32 header".into()));
        }
        if &bytes[0..4] != b"\x7fELF" {
            return Err(SocError::InvalidElf("bad ELF magic".into()));
        }
        if bytes[4] != 1 || bytes[5] != 1 {
            return Err(SocError::InvalidElf(
                "expected 32-bit little-endian ELF (ELFCLASS32, ELFDATA2LSB)".into(),
            ));
        }
        let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
        if e_type != 2 {
            return Err(SocError::InvalidElf(format!(
                "expected ET_EXEC (2), got {e_type}"
            )));
        }
        let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
        if e_machine != 243 {
            return Err(SocError::InvalidElf(format!(
                "expected EM_RISCV (243), got {e_machine}"
            )));
        }

        let e_entry = read_u32_le(bytes, 24);
        if (e_entry & 3) != 0 || (e_entry as usize).checked_add(4).is_none_or(|end| end > ram_len) {
            return Err(SocError::InvalidElf(format!(
                "invalid entry point 0x{e_entry:08x} (must be 4-byte aligned within {ram_len}-byte RAM)"
            )));
        }
        let e_phoff = read_u32_le(bytes, 28) as usize;
        let e_phentsize = u16::from_le_bytes([bytes[42], bytes[43]]) as usize;
        let e_phnum = u16::from_le_bytes([bytes[44], bytes[45]]) as usize;
        if e_phnum > 0 && e_phentsize < 32 {
            return Err(SocError::InvalidElf(format!(
                "invalid program header entry size {e_phentsize} (expected >= 32)"
            )));
        }

        self.regs = [0u32; 32];
        self.ram.fill(0);
        self.uart_buf.clear();
        self.cycles = 0;
        self.halted = false;
        self.nic.reset_state();
        self.block.reset_registers();
        self.boot_instant = Instant::now();
        self.wall_elapsed_offset_ms = 0;
        self.virtual_now_ms = 0;
        self.virtual_inst_rem = 0;
        self.timer_cmp_ms = 0;
        self.timer_armed = false;
        self.timer_fired = false;
        self.evt_latches = 0;
        self.evt_wait_mask = EVT_ALL_MASK;
        self.evt_wait_timeout_ms = 0;
        self.windows_executed = 0;
        self.mdu_ops_executed = 0;
        self.shadow_mismatches = 0;
        self.min_margin_q16 = i32::MAX;
        self.idle_pauses = 0;
        self.idle_ms = 0;
        self.shutdown_code = None;

        for i in 0..e_phnum {
            let off = i
                .checked_mul(e_phentsize)
                .and_then(|d| e_phoff.checked_add(d))
                .ok_or_else(|| SocError::InvalidElf("program header offset overflow".into()))?;
            if off.checked_add(32).is_none_or(|end| end > bytes.len()) {
                return Err(SocError::InvalidElf("program header out of bounds".into()));
            }
            let p_type = read_u32_le(bytes, off);
            if p_type != 1 {
                continue; // PT_LOAD only
            }
            let p_offset = read_u32_le(bytes, off + 4) as usize;
            let p_vaddr = read_u32_le(bytes, off + 8) as usize;
            let p_filesz = read_u32_le(bytes, off + 16) as usize;
            let p_memsz = read_u32_le(bytes, off + 20) as usize;

            if p_filesz > p_memsz {
                return Err(SocError::InvalidElf(format!(
                    "segment p_filesz ({p_filesz}) exceeds p_memsz ({p_memsz})"
                )));
            }
            if p_offset.checked_add(p_filesz).is_none_or(|end| end > bytes.len()) {
                return Err(SocError::InvalidElf("segment file range out of bounds".into()));
            }
            if p_vaddr.checked_add(p_memsz).is_none_or(|end| end > ram_len) {
                return Err(SocError::InvalidElf(format!(
                    "segment 0x{p_vaddr:x} (memsz={p_memsz}) exceeds {ram_len}-byte RAM"
                )));
            }
            self.ram[p_vaddr..p_vaddr + p_filesz]
                .copy_from_slice(&bytes[p_offset..p_offset + p_filesz]);
        }

        self.pc = e_entry;
        Ok(e_entry)
    }

    // =========================================================================
    // Checkpoint & Restore
    // =========================================================================

    pub fn to_checkpoint(&self) -> SocCheckpoint {
        let (blk_sector_idx, blk_err_code, blk_has_error, blk_sector_buf) =
            self.block.snapshot_registers();
        SocCheckpoint {
            version: CHECKPOINT_VERSION,
            regs: self.regs,
            pc: self.pc,
            ram: self.ram.clone(),
            uart_buf: self.uart_buf.clone(),
            cycles: self.cycles,
            halted: self.halted,
            windows_executed: self.windows_executed,
            mdu_ops_executed: self.mdu_ops_executed,
            clock_mode: self.clock_mode,
            virtual_now_ms: self.virtual_now_ms,
            virtual_inst_rem: self.virtual_inst_rem,
            wall_elapsed_ms: self.wall_ms(),
            timer_cmp_ms: self.timer_cmp_ms,
            timer_armed: self.timer_armed,
            timer_fired: self.timer_fired,
            evt_latches: self.evt_latches,
            evt_wait_mask: self.evt_wait_mask,
            evt_wait_timeout_ms: self.evt_wait_timeout_ms,
            backend_id: self.backend_id,
            shadow_mismatches: self.shadow_mismatches,
            min_margin_q16: self.min_margin_q16,
            idle_pauses: self.idle_pauses,
            idle_ms: self.idle_ms,
            shutdown_code: self.shutdown_code,
            blk_sector_idx,
            blk_err_code,
            blk_has_error,
            blk_sector_buf,
        }
    }

    pub fn restore_checkpoint(&mut self, cp: SocCheckpoint) -> Result<(), SocError> {
        if cp.version != CHECKPOINT_VERSION {
            return Err(SocError::InvalidElf(format!(
                "unsupported checkpoint version {} (expected {CHECKPOINT_VERSION})",
                cp.version
            )));
        }
        self.regs = cp.regs;
        self.regs[0] = 0;
        self.pc = cp.pc;
        self.ram = cp.ram;
        self.uart_buf = cp.uart_buf;
        self.cycles = cp.cycles;
        self.halted = cp.halted;
        self.windows_executed = cp.windows_executed;
        self.mdu_ops_executed = cp.mdu_ops_executed;
        self.clock_mode = cp.clock_mode;
        self.virtual_now_ms = cp.virtual_now_ms;
        self.virtual_inst_rem = cp.virtual_inst_rem;
        self.wall_elapsed_offset_ms = cp.wall_elapsed_ms;
        self.boot_instant = Instant::now();
        self.timer_cmp_ms = cp.timer_cmp_ms;
        self.timer_armed = cp.timer_armed;
        self.timer_fired = cp.timer_fired;
        self.evt_latches = cp.evt_latches;
        self.evt_wait_mask = cp.evt_wait_mask;
        self.evt_wait_timeout_ms = cp.evt_wait_timeout_ms;
        self.backend_id = cp.backend_id;
        self.shadow_mismatches = cp.shadow_mismatches;
        self.min_margin_q16 = cp.min_margin_q16;
        self.idle_pauses = cp.idle_pauses;
        self.idle_ms = cp.idle_ms;
        self.shutdown_code = cp.shutdown_code;
        self.block.restore_registers(
            cp.blk_sector_idx,
            cp.blk_err_code,
            cp.blk_has_error,
            &cp.blk_sector_buf,
        );
        self.event_notifier.notify();
        Ok(())
    }

    /// Save SoC execution state to a compact binary checkpoint file:
    /// `[magic:8][header_len:u32 LE][header_json][ram_bytes][blk_buf_len:u32 LE][blk_sector_buf]`.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let (blk_sector_idx, blk_err_code, blk_has_error, blk_sector_buf) =
            self.block.snapshot_registers();
        let header = CheckpointHeader {
            version: CHECKPOINT_VERSION,
            regs: self.regs,
            pc: self.pc,
            ram_len: self.ram.len(),
            uart_buf: self.uart_buf.clone(),
            cycles: self.cycles,
            halted: self.halted,
            windows_executed: self.windows_executed,
            mdu_ops_executed: self.mdu_ops_executed,
            clock_mode: self.clock_mode,
            virtual_now_ms: self.virtual_now_ms,
            virtual_inst_rem: self.virtual_inst_rem,
            wall_elapsed_ms: self.wall_ms(),
            timer_cmp_ms: self.timer_cmp_ms,
            timer_armed: self.timer_armed,
            timer_fired: self.timer_fired,
            evt_latches: self.evt_latches,
            evt_wait_mask: self.evt_wait_mask,
            evt_wait_timeout_ms: self.evt_wait_timeout_ms,
            backend_id: self.backend_id,
            shadow_mismatches: self.shadow_mismatches,
            min_margin_q16: self.min_margin_q16,
            idle_pauses: self.idle_pauses,
            idle_ms: self.idle_ms,
            shutdown_code: self.shutdown_code,
            blk_sector_idx,
            blk_err_code,
            blk_has_error,
        };
        let header_bytes = serde_json::to_vec(&header)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let header_len = u32::try_from(header_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "header too large"))?;
        let blk_len = u32::try_from(blk_sector_buf.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "sector buffer too large"))?;

        let mut file = File::create(path)?;
        file.write_all(CHECKPOINT_MAGIC)?;
        file.write_all(&header_len.to_le_bytes())?;
        file.write_all(&header_bytes)?;
        file.write_all(&self.ram)?;
        file.write_all(&blk_len.to_le_bytes())?;
        file.write_all(&blk_sector_buf)?;
        file.sync_all()?;
        Ok(())
    }

    /// Load and restore SoC execution state from a binary checkpoint file written by `save_checkpoint`.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != CHECKPOINT_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid checkpoint magic",
            ));
        }
        let mut len_buf = [0u8; 4];
        file.read_exact(&mut len_buf)?;
        let header_len = u32::from_le_bytes(len_buf) as usize;
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)?;
        let header: CheckpointHeader = serde_json::from_slice(&header_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if header.version != CHECKPOINT_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported checkpoint version {}", header.version),
            ));
        }
        let mut ram = vec![0u8; header.ram_len];
        file.read_exact(&mut ram)?;
        let mut blk_len_buf = [0u8; 4];
        file.read_exact(&mut blk_len_buf)?;
        let blk_len = u32::from_le_bytes(blk_len_buf) as usize;
        if blk_len > BLK_SECTOR_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("checkpoint sector buffer length {blk_len} exceeds {BLK_SECTOR_SIZE}"),
            ));
        }
        let mut blk_sector_buf = vec![0u8; blk_len];
        file.read_exact(&mut blk_sector_buf)?;

        let cp = SocCheckpoint {
            version: header.version,
            regs: header.regs,
            pc: header.pc,
            ram,
            uart_buf: header.uart_buf,
            cycles: header.cycles,
            halted: header.halted,
            windows_executed: header.windows_executed,
            mdu_ops_executed: header.mdu_ops_executed,
            clock_mode: header.clock_mode,
            virtual_now_ms: header.virtual_now_ms,
            virtual_inst_rem: header.virtual_inst_rem,
            wall_elapsed_ms: header.wall_elapsed_ms,
            timer_cmp_ms: header.timer_cmp_ms,
            timer_armed: header.timer_armed,
            timer_fired: header.timer_fired,
            evt_latches: header.evt_latches,
            evt_wait_mask: header.evt_wait_mask,
            evt_wait_timeout_ms: header.evt_wait_timeout_ms,
            backend_id: header.backend_id,
            shadow_mismatches: header.shadow_mismatches,
            min_margin_q16: header.min_margin_q16,
            idle_pauses: header.idle_pauses,
            idle_ms: header.idle_ms,
            shutdown_code: header.shutdown_code,
            blk_sector_idx: header.blk_sector_idx,
            blk_err_code: header.blk_err_code,
            blk_has_error: header.blk_has_error,
            blk_sector_buf,
        };
        self.restore_checkpoint(cp)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    }

    // =========================================================================
    // Single-Cycle Execution Methods
    // =========================================================================

    pub fn fetch_cycle_input(&self) -> Result<StepInput, SocError> {
        let inst = self.read_u32(self.pc)?;
        let rs1 = rs1_field(inst) as usize;
        let rs2 = rs2_field(inst) as usize;
        Ok(StepInput {
            inst,
            pc: self.pc,
            rs1_val: if rs1 == 0 { 0 } else { self.regs[rs1] },
            rs2_val: if rs2 == 0 { 0 } else { self.regs[rs2] },
        })
    }

    /// Commit one cycle's core outputs (from EITHER Rust ref core OR Neural LainVCore!) to SoC state.
    pub fn commit_step(
        &mut self,
        inp: StepInput,
        out: StepOutput,
        record_snapshot: bool,
    ) -> Result<Option<CycleSnapshot>, SocError> {
        let (uart_byte, snap) = self.commit_step_inner(inp, out, record_snapshot)?;
        let _ = uart_byte;
        Ok(snap)
    }

    /// Commit one cycle and return `(uart_byte_emitted, optional_snapshot)` with zero overhead when `record_snapshot=false`.
    pub fn commit_step_inner(
        &mut self,
        inp: StepInput,
        out: StepOutput,
        record_snapshot: bool,
    ) -> Result<(Option<u8>, Option<CycleSnapshot>), SocError> {
        let mut rd_written = out.rd_val;
        let mut mem_rdata: Option<u32> = None;
        let mut uart_byte: Option<u8> = None;
        let mut uart_tx_hit = false;

        match out.mem_op {
            MemOp::None => {}
            MemOp::Lb => {
                let v = (self.bus_read_u8(out.mem_addr)? as i8) as i32 as u32;
                rd_written = v;
                mem_rdata = Some(v);
            }
            MemOp::Lbu => {
                let v = self.bus_read_u8(out.mem_addr)? as u32;
                rd_written = v;
                mem_rdata = Some(v);
            }
            MemOp::Lh => {
                let v = (self.bus_read_u16(out.mem_addr)? as i16) as i32 as u32;
                rd_written = v;
                mem_rdata = Some(v);
            }
            MemOp::Lhu => {
                let v = self.bus_read_u16(out.mem_addr)? as u32;
                rd_written = v;
                mem_rdata = Some(v);
            }
            MemOp::Lw => {
                let v = self.bus_read_u32(out.mem_addr)?;
                rd_written = v;
                mem_rdata = Some(v);
            }
            MemOp::Sb => {
                if let Some(b) = self.bus_write_u8(out.mem_addr, (out.mem_wdata & 0xFF) as u8)? {
                    uart_byte = Some(b);
                    uart_tx_hit = true;
                }
            }
            MemOp::Sh => {
                if let Some(b) =
                    self.bus_write_u16(out.mem_addr, (out.mem_wdata & 0xFFFF) as u16)?
                {
                    uart_byte = Some(b);
                    uart_tx_hit = true;
                }
            }
            MemOp::Sw => {
                if let Some(b) = self.bus_write_u32(out.mem_addr, out.mem_wdata)? {
                    uart_byte = Some(b);
                    uart_tx_hit = true;
                }
            }
        }

        if out.rd_we && out.rd_idx != 0 {
            self.regs[(out.rd_idx & 0x1F) as usize] = rd_written;
        }
        self.regs[0] = 0;

        let cur_cycle = self.cycles;
        self.cycles += 1;
        self.advance_virtual_clock(1);
        if out.halt || self.halted {
            self.halted = true;
        } else {
            self.pc = out.next_pc;
        }

        let snap = if record_snapshot {
            Some(CycleSnapshot {
                cycle: cur_cycle,
                pc: inp.pc,
                inst: inp.inst,
                op_kind: out.op_kind,
                disasm: disassemble(inp.inst, inp.pc),
                rs1_idx: rs1_field(inp.inst),
                rs2_idx: rs2_field(inp.inst),
                rs1_val: inp.rs1_val,
                rs2_val: inp.rs2_val,
                rd_idx: out.rd_idx,
                rd_we: out.rd_we,
                rd_val_valid: out.rd_val_valid,
                rd_written,
                next_pc: out.next_pc,
                mem_op: out.mem_op as u8,
                mem_addr: out.mem_addr,
                mem_addr_valid: out.mem_addr_valid,
                mem_wdata: out.mem_wdata,
                mem_wdata_valid: out.mem_wdata_valid,
                mem_rdata,
                branch_taken: out.branch_taken,
                halt: self.halted,
                uart_tx_hit,
                uart_char: uart_byte.map(|b| b as char),
                regs_after: self.regs,
            })
        } else {
            None
        };
        Ok((uart_byte, snap))
    }

    /// Run loaded program to completion using the Rust reference RV32I core.
    pub fn run_reference(
        &mut self,
        max_cycles: usize,
        record_trace: bool,
    ) -> Result<(RunOutcome, Vec<CycleSnapshot>), SocError> {
        let mut trace = Vec::new();
        while !self.halted {
            if max_cycles > 0 && self.cycles >= max_cycles {
                return Err(SocError::StepLimitExceeded { max_cycles });
            }
            let inp = self.fetch_cycle_input()?;
            let out = step_rv32i(inp).map_err(SocError::InvalidInstruction)?;
            if let Some(snap) = self.commit_step(inp, out, record_trace)? {
                trace.push(snap);
            }
        }
        Ok((
            RunOutcome {
                cycles: self.cycles,
                halted: self.halted,
                final_pc: self.pc,
                regs: self.regs,
                uart_output: self.uart_text(),
            },
            trace,
        ))
    }

    // =========================================================================
    // Stage 2 (W = 4) Superscalar Host Methods: Fetch, Commit, Shadow & Loop
    // =========================================================================

    /// Fetch 4 consecutive instructions from `self.pc` and read pre-window register snapshot.
    /// Out-of-bounds trailing fetch slots (only near end of RAM) are padded with RV32I NOP.
    pub fn fetch_window(&self) -> Result<WindowRequest, SocError> {
        let ram_len = self.ram.len();
        let pc_base = self.pc;
        let mut insts = [0x0000_0013u32; WINDOW_WIDTH]; // NOP = addi x0, x0, 0
        let mut rs1_vals = [0u32; WINDOW_WIDTH];
        let mut rs2_vals = [0u32; WINDOW_WIDTH];

        insts[0] = self.read_u32(pc_base)?;
        for w in 1..WINDOW_WIDTH {
            let pc_w = pc_base.wrapping_add((w as u32) * 4);
            if (pc_w as usize).checked_add(4).is_some_and(|end| end <= ram_len) {
                insts[w] = self.read_u32(pc_w)?;
            }
        }
        for w in 0..WINDOW_WIDTH {
            let r1 = rs1_field(insts[w]) as usize;
            let r2 = rs2_field(insts[w]) as usize;
            rs1_vals[w] = if r1 == 0 { 0 } else { self.regs[r1] };
            rs2_vals[w] = if r2 == 0 { 0 } else { self.regs[r2] };
        }
        Ok(WindowRequest {
            pc_base,
            insts,
            rs1_vals,
            rs2_vals,
        })
    }

    /// Commit a W=4 superscalar window response in program order 0..3 into SoC architectural state.
    /// All MMIO side effects (`UART_TX`, `UART_RX_DATA`, `EVT_WAIT`, `BLK_CMD`, `NIC_CMD`,
    /// `EVT_ACK`, `EVT_SW_WAKE`, `TIMER_CTRL`, `SYS_SHUTDOWN`) execute strictly here, once per
    /// committed lane.
    pub fn commit_window(
        &mut self,
        window_idx: usize,
        req: &WindowRequest,
        resp: &WindowResponse,
        shadow_diffs: Vec<String>,
        record_snapshot: bool,
    ) -> Result<(Vec<u8>, Option<WindowSnapshot>), SocError> {
        let ram_len = self.ram.len();
        let mut rd_written = [0u32; WINDOW_WIDTH];
        let mut mem_rdata = [None; WINDOW_WIDTH];
        let mut uart_bytes = Vec::new();
        let mut retired = 0usize;
        let mut last_committed_pc = req.pc_base;

        // Reject non-contiguous commit prefix or empty non-halting commit before mutating state
        let mut seen_false = false;
        for w in 0..WINDOW_WIDTH {
            if !resp.commit[w] {
                seen_false = true;
            } else if seen_false {
                return Err(SocError::InvalidInstruction(format!(
                    "non-contiguous commit mask {:?} at pc=0x{:08x}",
                    resp.commit, req.pc_base
                )));
            }
        }
        if !resp.commit[0] && !resp.halt {
            return Err(SocError::InvalidInstruction(format!(
                "zero committed instructions on non-halting window at pc=0x{:08x}",
                req.pc_base
            )));
        }

        for w in 0..WINDOW_WIDTH {
            if !resp.commit[w] {
                break;
            }
            let pc_w = req.pc_base.wrapping_add((w as u32) * 4);
            // Refuse phantom NOP retirement beyond RAM end (only lane 0 was bounds-checked in fetch_window)
            if (pc_w as usize).checked_add(4).is_none_or(|end| end > ram_len) {
                return Err(SocError::MemoryOutOfBounds { addr: pc_w, size: 4 });
            }
            retired += 1;
            last_committed_pc = pc_w;
            let mut val = resp.alu_out[w];

            match resp.mem_op[w] {
                MemOp::None => {}
                MemOp::Lb => {
                    let v = (self.bus_read_u8(resp.alu_out[w])? as i8) as i32 as u32;
                    val = v;
                    mem_rdata[w] = Some(v);
                }
                MemOp::Lbu => {
                    let v = self.bus_read_u8(resp.alu_out[w])? as u32;
                    val = v;
                    mem_rdata[w] = Some(v);
                }
                MemOp::Lh => {
                    let v = (self.bus_read_u16(resp.alu_out[w])? as i16) as i32 as u32;
                    val = v;
                    mem_rdata[w] = Some(v);
                }
                MemOp::Lhu => {
                    let v = self.bus_read_u16(resp.alu_out[w])? as u32;
                    val = v;
                    mem_rdata[w] = Some(v);
                }
                MemOp::Lw => {
                    let v = self.bus_read_u32(resp.alu_out[w])?;
                    val = v;
                    mem_rdata[w] = Some(v);
                }
                MemOp::Sb => {
                    if let Some(b) =
                        self.bus_write_u8(resp.alu_out[w], (resp.mem_wdata[w] & 0xFF) as u8)?
                    {
                        uart_bytes.push(b);
                    }
                }
                MemOp::Sh => {
                    if let Some(b) =
                        self.bus_write_u16(resp.alu_out[w], (resp.mem_wdata[w] & 0xFFFF) as u16)?
                    {
                        uart_bytes.push(b);
                    }
                }
                MemOp::Sw => {
                    if let Some(b) = self.bus_write_u32(resp.alu_out[w], resp.mem_wdata[w])? {
                        uart_bytes.push(b);
                    }
                }
            }

            rd_written[w] = val;
            let rd = rd_field(req.insts[w]);
            if resp.rd_we[w] && rd != 0 {
                self.regs[(rd & 0x1F) as usize] = val;
            }
            self.regs[0] = 0;
            self.cycles += 1;
            self.advance_virtual_clock(1);

            // Never execute trailing lanes after SYS_SHUTDOWN or an ECALL/EBREAK halt instruction
            if self.halted
                || (resp.halt && (req.insts[w] == 0x0000_0073 || req.insts[w] == 0x0010_0073))
            {
                break;
            }
        }

        if resp.halt || self.halted {
            self.halted = true;
            self.pc = last_committed_pc;
        } else {
            self.pc = resp.next_pc;
        }

        let snap = if record_snapshot {
            Some(WindowSnapshot {
                window_idx,
                pc_base: req.pc_base,
                insts: req.insts,
                disasms: disassemble_window(req),
                commit: resp.commit,
                rd_idx: window_rd_indices(req),
                rd_we: resp.rd_we,
                rd_written,
                mem_op: [
                    resp.mem_op[0] as u8,
                    resp.mem_op[1] as u8,
                    resp.mem_op[2] as u8,
                    resp.mem_op[3] as u8,
                ],
                alu_out: resp.alu_out,
                alu_out_valid: resp.alu_out_valid,
                mem_wdata: resp.mem_wdata,
                mem_wdata_valid: resp.mem_wdata_valid,
                mem_rdata,
                has_raw_hazard: resp.has_raw_hazard,
                squashed_by_branch: resp.squashed_by_branch,
                next_pc: resp.next_pc,
                halt: self.halted,
                retired_count: retired,
                skipped_on_mismatch: false,
                uart_bytes: uart_bytes.clone(),
                shadow_diffs,
                regs_after: self.regs,
            })
        } else {
            None
        };

        Ok((uart_bytes, snap))
    }

    /// Rust-hosted main execution loop driving any `WindowBackend` (pure RV32I or RV32IM via reference MDU).
    pub fn run_window_loop<B: WindowBackend>(
        &mut self,
        backend: &mut B,
        max_windows: usize,
        shadow_check: bool,
        stop_on_mismatch: bool,
        record_trace: bool,
    ) -> (WindowRunOutcome, Vec<WindowSnapshot>) {
        let mut ref_mdu = ReferenceMduBackend;
        self.run_window_loop_with_mdu(
            backend,
            &mut ref_mdu,
            max_windows,
            shadow_check,
            stop_on_mismatch,
            record_trace,
        )
    }

    /// Heterogeneous RV32IM main execution loop:
    /// - Frontend pre-decoder routes Lane 0 RV32M instructions directly to `MduBackend`.
    /// - If an RV32M instruction appears in Lanes 1..3, trailing lanes `m..3` are masked to RV32I NOPs
    ///   before calling `WindowBackend`, and commit is truncated at `m`.
    /// - Both Shadow (`step_rv32i_window`) and `WindowBackend` are purely combinational; ALL MMIO side
    ///   effects execute exclusively inside `commit_window`, strictly once per committed instruction.
    pub fn run_window_loop_with_mdu<B: WindowBackend, M: MduBackend>(
        &mut self,
        backend: &mut B,
        mdu: &mut M,
        max_windows: usize,
        shadow_check: bool,
        stop_on_mismatch: bool,
        record_trace: bool,
    ) -> (WindowRunOutcome, Vec<WindowSnapshot>) {
        let mut trace = Vec::new();
        let mut windows = 0usize;
        let mut cpu_windows = 0usize;
        let mut mdu_ops = 0usize;
        let mut mismatches = 0usize;
        let mut first_mismatch: Option<WindowMismatch> = None;
        let mut runtime_error: Option<String> = None;

        while !self.halted && (max_windows == 0 || windows < max_windows) {
            let req = match self.fetch_window() {
                Ok(r) => r,
                Err(e) => {
                    runtime_error = Some(format!("fetch_window failed at window {windows}: {e}"));
                    mismatches += 1;
                    self.record_shadow_mismatch();
                    break;
                }
            };

            // Path A: Lane 0 is an RV32M instruction -> dispatch directly to the independent MDU pipeline.
            if let Some(mdu_op) = decode_rv32m(req.insts[0]) {
                let pred_val = match mdu.execute_mdu(mdu_op as u8, req.rs1_vals[0], req.rs2_vals[0])
                {
                    Ok(v) => v,
                    Err(e) => {
                        runtime_error = Some(format!("MDU backend failed at window {windows}: {e}"));
                        mismatches += 1;
                        self.record_shadow_mismatch();
                        break;
                    }
                };

                let rd = rd_field(req.insts[0]);
                let mut pred = WindowResponse::default();
                pred.alu_out[0] = pred_val;
                pred.alu_out_valid[0] = true;
                pred.commit[0] = true;
                pred.rd_we[0] = rd != 0;
                pred.op_kinds[0] = 40 + (mdu_op as u8);
                pred.next_pc = req.pc_base.wrapping_add(4);

                let mut diffs = Vec::new();
                if shadow_check {
                    let ref_val = eval_rv32m_exact(mdu_op, req.rs1_vals[0], req.rs2_vals[0]);
                    if pred_val != ref_val {
                        diffs.push(format!(
                            "lane[0].mdu_{}: pred=0x{:08x} ref=0x{:08x}",
                            mdu_op.name(),
                            pred_val,
                            ref_val
                        ));
                        mismatches += 1;
                        self.record_shadow_mismatch();
                        if first_mismatch.is_none() {
                            first_mismatch = Some(WindowMismatch {
                                window_idx: windows,
                                pc_base: req.pc_base,
                                insts: req.insts,
                                disasms: disassemble_window(&req),
                                rs1_vals: req.rs1_vals,
                                rs2_vals: req.rs2_vals,
                                diffs: diffs.clone(),
                            });
                        }
                        if stop_on_mismatch {
                            if record_trace {
                                trace.push(WindowSnapshot {
                                    window_idx: windows,
                                    pc_base: req.pc_base,
                                    insts: req.insts,
                                    disasms: disassemble_window(&req),
                                    commit: pred.commit,
                                    rd_idx: window_rd_indices(&req),
                                    rd_we: pred.rd_we,
                                    rd_written: pred.alu_out,
                                    mem_op: [0; WINDOW_WIDTH],
                                    alu_out: pred.alu_out,
                                    alu_out_valid: pred.alu_out_valid,
                                    mem_wdata: [0; WINDOW_WIDTH],
                                    mem_wdata_valid: [false; WINDOW_WIDTH],
                                    mem_rdata: [None; WINDOW_WIDTH],
                                    has_raw_hazard: [false; WINDOW_WIDTH],
                                    squashed_by_branch: false,
                                    next_pc: pred.next_pc,
                                    halt: false,
                                    retired_count: 0,
                                    skipped_on_mismatch: true,
                                    uart_bytes: Vec::new(),
                                    shadow_diffs: diffs,
                                    regs_after: self.regs,
                                });
                            }
                            break;
                        }
                    }
                }

                match self.commit_window(windows, &req, &pred, diffs, record_trace) {
                    Ok((_, snap)) => {
                        if let Some(s) = snap {
                            trace.push(s);
                        }
                    }
                    Err(e) => {
                        runtime_error = Some(format!(
                            "commit_window (MDU) failed at window {windows}: {e}"
                        ));
                        mismatches += 1;
                        self.record_shadow_mismatch();
                        break;
                    }
                }
                mdu_ops += 1;
                self.mdu_ops_executed += 1;
                windows += 1;
                self.windows_executed += 1;
                continue;
            }

            // Path B: Lane 0 is RV32I; mask any trailing RV32M lane `m..4` to RV32I NOP.
            let mdu_fence_lane = (1..WINDOW_WIDTH).find(|&w| is_rv32m_inst(req.insts[w]));
            let exec_req = if let Some(m) = mdu_fence_lane {
                let mut masked = req;
                for w in m..WINDOW_WIDTH {
                    masked.insts[w] = 0x0000_0013; // NOP = addi x0, x0, 0
                    masked.rs1_vals[w] = 0;
                    masked.rs2_vals[w] = 0;
                }
                masked
            } else {
                req
            };

            let mut pred = match backend.execute(&exec_req) {
                Ok(p) => p,
                Err(e) => {
                    runtime_error = Some(format!("backend failed at window {windows}: {e}"));
                    mismatches += 1;
                    self.record_shadow_mismatch();
                    break;
                }
            };
            if let Some(margin) = backend.last_min_margin() {
                self.update_min_margin(margin);
            }

            let mut diffs = Vec::new();
            if shadow_check {
                match step_rv32i_window(&exec_req) {
                    Ok(ref_out) => {
                        pred.alu_out_valid = ref_out.alu_out_valid;
                        pred.mem_wdata_valid = ref_out.mem_wdata_valid;
                        pred.op_kinds = ref_out.op_kinds;
                        pred.has_raw_hazard = ref_out.has_raw_hazard;
                        pred.squashed_by_branch = ref_out.squashed_by_branch;
                        diffs = diff_window_response(&pred, &ref_out);
                        if !diffs.is_empty() {
                            mismatches += 1;
                            self.record_shadow_mismatch();
                            if first_mismatch.is_none() {
                                first_mismatch = Some(WindowMismatch {
                                    window_idx: windows,
                                    pc_base: exec_req.pc_base,
                                    insts: exec_req.insts,
                                    disasms: disassemble_window(&exec_req),
                                    rs1_vals: exec_req.rs1_vals,
                                    rs2_vals: exec_req.rs2_vals,
                                    diffs: diffs.clone(),
                                });
                            }
                            if stop_on_mismatch {
                                if record_trace {
                                    trace.push(WindowSnapshot {
                                        window_idx: windows,
                                        pc_base: exec_req.pc_base,
                                        insts: exec_req.insts,
                                        disasms: disassemble_window(&exec_req),
                                        commit: pred.commit,
                                        rd_idx: window_rd_indices(&exec_req),
                                        rd_we: pred.rd_we,
                                        rd_written: pred.alu_out,
                                        mem_op: [
                                            pred.mem_op[0] as u8,
                                            pred.mem_op[1] as u8,
                                            pred.mem_op[2] as u8,
                                            pred.mem_op[3] as u8,
                                        ],
                                        alu_out: pred.alu_out,
                                        alu_out_valid: pred.alu_out_valid,
                                        mem_wdata: pred.mem_wdata,
                                        mem_wdata_valid: pred.mem_wdata_valid,
                                        mem_rdata: [None; WINDOW_WIDTH],
                                        has_raw_hazard: pred.has_raw_hazard,
                                        squashed_by_branch: pred.squashed_by_branch,
                                        next_pc: pred.next_pc,
                                        halt: pred.halt,
                                        retired_count: 0,
                                        skipped_on_mismatch: true,
                                        uart_bytes: Vec::new(),
                                        shadow_diffs: diffs,
                                        regs_after: self.regs,
                                    });
                                }
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        runtime_error = Some(format!(
                            "illegal instruction at window {windows} (pc=0x{:08x}): {e}",
                            exec_req.pc_base
                        ));
                        mismatches += 1;
                        self.record_shadow_mismatch();
                        break;
                    }
                }
            }

            // Truncate retirement right before the trailing MDU instruction if earlier lanes did not branch/load/halt.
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
                    pred.next_pc = req.pc_base.wrapping_add((m as u32) * 4);
                }
            }

            match self.commit_window(windows, &exec_req, &pred, diffs, record_trace) {
                Ok((_, snap)) => {
                    if let Some(s) = snap {
                        trace.push(s);
                    }
                }
                Err(e) => {
                    runtime_error = Some(format!("commit_window failed at window {windows}: {e}"));
                    mismatches += 1;
                    self.record_shadow_mismatch();
                    break;
                }
            }
            cpu_windows += 1;
            windows += 1;
            self.windows_executed += 1;
        }

        let ipc = if windows > 0 {
            (self.cycles as f64) / (windows as f64)
        } else {
            0.0
        };
        (
            WindowRunOutcome {
                windows,
                cpu_windows,
                mdu_ops,
                retired_insts: self.cycles,
                ipc,
                halted: self.halted,
                final_pc: self.pc,
                regs: self.regs,
                uart_output: self.uart_text(),
                shadow_mismatches: mismatches,
                first_mismatch,
                runtime_error,
            },
            trace,
        )
    }

    /// Run loaded ELF using the built-in W=4 Rust reference superscalar core.
    pub fn run_reference_window(
        &mut self,
        max_windows: usize,
        record_trace: bool,
    ) -> (WindowRunOutcome, Vec<WindowSnapshot>) {
        let mut backend = ReferenceWindowBackend;
        self.run_window_loop(&mut backend, max_windows, false, false, record_trace)
    }

    pub fn uart_text(&self) -> String {
        String::from_utf8_lossy(&self.uart_buf).into_owned()
    }

    // =========================================================================
    // MMIO Helpers (Peek vs Committed)
    // =========================================================================

    fn read_sys_mmio(&self, addr: u32) -> Option<u32> {
        match addr {
            SYS_UPTIME_MS_ADDR => Some(self.now_ms() as u32),
            SYS_CYCLES_LO_ADDR => Some(self.cycles as u32),
            SYS_WINDOWS_LO_ADDR => Some(self.windows_executed as u32),
            SYS_MDU_OPS_LO_ADDR => Some(self.mdu_ops_executed as u32),
            SYS_RAM_BYTES_ADDR => Some(self.ram.len() as u32),
            SYS_BACKEND_ID_ADDR => Some(self.backend_id),
            SYS_SHADOW_MISMATCHES_ADDR => Some(self.shadow_mismatches as u32),
            SYS_MIN_MARGIN_Q16_ADDR => Some(self.min_margin_q16 as u32),
            SYS_CYCLES_HI_ADDR => Some(((self.cycles as u64) >> 32) as u32),
            SYS_WINDOWS_HI_ADDR => Some((self.windows_executed >> 32) as u32),
            SYS_WALL_MS_ADDR => Some(self.wall_ms() as u32),
            SYS_IDLE_PAUSES_ADDR => Some(self.idle_pauses as u32),
            SYS_IDLE_MS_ADDR => Some(self.idle_ms as u32),
            SYS_SHUTDOWN_ADDR => Some(0),
            _ => None,
        }
    }

    fn read_timer_mmio_peek(&self, addr: u32) -> Option<u32> {
        match addr {
            TIMER_NOW_MS_LO_ADDR => Some(self.now_ms() as u32),
            TIMER_NOW_MS_HI_ADDR => Some((self.now_ms() >> 32) as u32),
            TIMER_CMP_MS_LO_ADDR => Some(self.timer_cmp_ms as u32),
            TIMER_CMP_MS_HI_ADDR => Some((self.timer_cmp_ms >> 32) as u32),
            TIMER_CTRL_ADDR => {
                let mut v = 0u32;
                if self.timer_armed {
                    v |= TIMER_CTRL_ARMED;
                }
                if self.timer_pending_peek() {
                    v |= TIMER_CTRL_FIRED;
                }
                Some(v)
            }
            _ => None,
        }
    }

    fn read_timer_mmio_commit(&mut self, addr: u32) -> Option<u32> {
        match addr {
            TIMER_NOW_MS_LO_ADDR => Some(self.now_ms() as u32),
            TIMER_NOW_MS_HI_ADDR => Some((self.now_ms() >> 32) as u32),
            TIMER_CMP_MS_LO_ADDR => Some(self.timer_cmp_ms as u32),
            TIMER_CMP_MS_HI_ADDR => Some((self.timer_cmp_ms >> 32) as u32),
            TIMER_CTRL_ADDR => {
                let fired = self.update_timer_fired();
                let mut v = 0u32;
                if self.timer_armed {
                    v |= TIMER_CTRL_ARMED;
                }
                if fired {
                    v |= TIMER_CTRL_FIRED;
                }
                Some(v)
            }
            _ => None,
        }
    }

    fn write_timer_mmio(&mut self, addr: u32, val: u32) -> bool {
        match addr {
            TIMER_NOW_MS_LO_ADDR | TIMER_NOW_MS_HI_ADDR => true,
            TIMER_CMP_MS_LO_ADDR => {
                self.timer_cmp_ms = (self.timer_cmp_ms & 0xFFFF_FFFF_0000_0000) | (val as u64);
                true
            }
            TIMER_CMP_MS_HI_ADDR => {
                self.timer_cmp_ms = (self.timer_cmp_ms & 0x0000_0000_FFFF_FFFF) | ((val as u64) << 32);
                true
            }
            TIMER_CTRL_ADDR => {
                // Write-1-to-clear FIRED latch first, then apply ARMED.
                if (val & TIMER_CTRL_FIRED) != 0 {
                    self.timer_fired = false;
                }
                let arm = (val & TIMER_CTRL_ARMED) != 0;
                self.timer_armed = arm;
                if !arm {
                    self.timer_fired = false;
                } else {
                    self.update_timer_fired();
                }
                true
            }
            _ => false,
        }
    }

    fn read_evt_mmio_peek(&self, addr: u32) -> Option<u32> {
        match addr {
            EVT_PENDING_ADDR | EVT_WAIT_ADDR => Some(self.compute_evt_pending_peek()),
            EVT_ACK_ADDR | EVT_SW_WAKE_ADDR => Some(0),
            EVT_WAIT_MASK_ADDR => Some(self.evt_wait_mask),
            EVT_WAIT_TIMEOUT_MS_ADDR => Some(self.evt_wait_timeout_ms),
            _ => None,
        }
    }

    fn read_evt_mmio_commit(&mut self, addr: u32) -> Option<u32> {
        match addr {
            EVT_PENDING_ADDR => Some(self.compute_evt_pending_commit()),
            EVT_ACK_ADDR | EVT_SW_WAKE_ADDR => Some(0),
            EVT_WAIT_MASK_ADDR => Some(self.evt_wait_mask),
            EVT_WAIT_TIMEOUT_MS_ADDR => Some(self.evt_wait_timeout_ms),
            EVT_WAIT_ADDR => Some(self.evt_wait_commit()),
            _ => None,
        }
    }

    fn write_evt_mmio(&mut self, addr: u32, val: u32) -> bool {
        match addr {
            EVT_PENDING_ADDR | EVT_WAIT_ADDR => true,
            EVT_ACK_ADDR => {
                self.evt_latches &= !(val & (EVT_DISK | EVT_WAKE));
                if (val & EVT_TIMER) != 0 {
                    self.timer_fired = false;
                }
                true
            }
            EVT_SW_WAKE_ADDR => {
                if val != 0 {
                    self.evt_latches |= EVT_WAKE;
                    self.event_notifier.notify();
                }
                true
            }
            EVT_WAIT_MASK_ADDR => {
                self.evt_wait_mask = val & EVT_ALL_MASK;
                true
            }
            EVT_WAIT_TIMEOUT_MS_ADDR => {
                self.evt_wait_timeout_ms = val;
                true
            }
            _ => false,
        }
    }

    fn read_uart_mmio_peek(&self, addr: u32) -> Option<u32> {
        match addr {
            UART_TX_ADDR => Some(0),
            UART_RX_DATA_ADDR => Some(self.uart_rx.peek_u32()),
            UART_STATUS_ADDR => Some(self.uart_rx.status_reg()),
            UART_RX_LEN_ADDR => Some(self.uart_rx.len() as u32),
            _ => None,
        }
    }

    fn read_uart_mmio_commit(&self, addr: u32) -> Option<u32> {
        match addr {
            UART_TX_ADDR => Some(0),
            UART_RX_DATA_ADDR => Some(self.uart_rx.pop_u32()),
            UART_STATUS_ADDR => Some(self.uart_rx.status_reg()),
            UART_RX_LEN_ADDR => Some(self.uart_rx.len() as u32),
            _ => None,
        }
    }

    // =========================================================================
    // Unified Bus Read / Write (Peek & Committed)
    // =========================================================================

    /// Side-effect-free bus read (`u8`): never pops UART RX or polls NIC/events.
    pub fn bus_read_u8_peek(&self, addr: u32) -> Result<u8, SocError> {
        if (addr as usize) < self.ram.len() {
            return self.read_u8(addr);
        }
        if LainVNetNic::is_rx_buf_addr(addr) || LainVNetNic::is_tx_buf_addr(addr) {
            return self.nic.read_buf_u8(addr);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            return self.block.read_buf_u8(addr);
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 1 })
    }

    /// Side-effect-free bus read (`u16`).
    pub fn bus_read_u16_peek(&self, addr: u32) -> Result<u16, SocError> {
        if (addr as usize) < self.ram.len() {
            return self.read_u16(addr);
        }
        if LainVNetNic::is_rx_buf_addr(addr) || LainVNetNic::is_tx_buf_addr(addr) {
            return self.nic.read_buf_u16(addr);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            return self.block.read_buf_u16(addr);
        }
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 2 })
    }

    /// Side-effect-free bus read (`u32`): safe for shadow/inspection without popping FIFOs or sleeping.
    pub fn bus_read_u32_peek(&self, addr: u32) -> Result<u32, SocError> {
        if (addr as usize) < self.ram.len() {
            return self.read_u32(addr);
        }
        if LainVNetNic::is_rx_buf_addr(addr) || LainVNetNic::is_tx_buf_addr(addr) {
            return self.nic.read_buf_u32(addr);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            return self.block.read_buf_u32(addr);
        }
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        if let Some(val) = self.read_uart_mmio_peek(addr) {
            return Ok(val);
        }
        if let Some(res) = self.nic.read_reg_u32_peek(addr) {
            return res;
        }
        if let Some(val) = self.read_sys_mmio(addr) {
            return Ok(val);
        }
        if let Some(val) = self.read_timer_mmio_peek(addr) {
            return Ok(val);
        }
        if let Some(val) = self.read_evt_mmio_peek(addr) {
            return Ok(val);
        }
        if let Some(res) = self.block.read_reg_u32(addr) {
            return res;
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 4 })
    }

    pub fn bus_read_u8(&mut self, addr: u32) -> Result<u8, SocError> {
        self.bus_read_u8_peek(addr)
    }

    pub fn bus_read_u16(&mut self, addr: u32) -> Result<u16, SocError> {
        self.bus_read_u16_peek(addr)
    }

    pub fn bus_read_u32(&mut self, addr: u32) -> Result<u32, SocError> {
        if (addr as usize) < self.ram.len() {
            return self.read_u32(addr);
        }
        if LainVNetNic::is_rx_buf_addr(addr) || LainVNetNic::is_tx_buf_addr(addr) {
            return self.nic.read_buf_u32(addr);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            return self.block.read_buf_u32(addr);
        }
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        if let Some(val) = self.read_uart_mmio_commit(addr) {
            return Ok(val);
        }
        if let Some(res) = self.nic.read_reg_u32(addr) {
            return res;
        }
        if let Some(val) = self.read_sys_mmio(addr) {
            return Ok(val);
        }
        if let Some(val) = self.read_timer_mmio_commit(addr) {
            return Ok(val);
        }
        if let Some(val) = self.read_evt_mmio_commit(addr) {
            return Ok(val);
        }
        if let Some(res) = self.block.read_reg_u32(addr) {
            return res;
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 4 })
    }

    pub fn bus_write_u8(&mut self, addr: u32, val: u8) -> Result<Option<u8>, SocError> {
        if addr == UART_TX_ADDR {
            self.emit_uart_byte(val);
            return Ok(Some(val));
        }
        if (addr as usize) < self.ram.len() {
            self.write_u8(addr, val)?;
            return Ok(None);
        }
        if LainVNetNic::is_tx_buf_addr(addr) {
            self.nic.write_buf_u8(addr, val)?;
            return Ok(None);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            self.block.write_buf_u8(addr, val)?;
            return Ok(None);
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 1 })
    }

    pub fn bus_write_u16(&mut self, addr: u32, val: u16) -> Result<Option<u8>, SocError> {
        if addr == UART_TX_ADDR {
            let b = (val & 0xFF) as u8;
            self.emit_uart_byte(b);
            return Ok(Some(b));
        }
        if (addr as usize) < self.ram.len() {
            self.write_u16(addr, val)?;
            return Ok(None);
        }
        if LainVNetNic::is_tx_buf_addr(addr) {
            self.nic.write_buf_u16(addr, val)?;
            return Ok(None);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            self.block.write_buf_u16(addr, val)?;
            return Ok(None);
        }
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 2 })
    }

    pub fn bus_write_u32(&mut self, addr: u32, val: u32) -> Result<Option<u8>, SocError> {
        if addr == UART_TX_ADDR {
            let b = (val & 0xFF) as u8;
            self.emit_uart_byte(b);
            return Ok(Some(b));
        }
        if (addr as usize) < self.ram.len() {
            self.write_u32(addr, val)?;
            return Ok(None);
        }
        if LainVNetNic::is_tx_buf_addr(addr) {
            self.nic.write_buf_u32(addr, val)?;
            return Ok(None);
        }
        if VirtBlockDevice::is_data_buf_addr(addr) {
            self.block.write_buf_u32(addr, val)?;
            return Ok(None);
        }
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        if matches!(addr, UART_RX_DATA_ADDR | UART_STATUS_ADDR | UART_RX_LEN_ADDR) {
            return Ok(None);
        }
        if let Some(res) = self.nic.write_reg_u32(addr, val) {
            res?;
            return Ok(None);
        }
        if addr == SYS_SHUTDOWN_ADDR {
            let exit_code = val.saturating_sub(1);
            self.shutdown_code = Some(exit_code);
            self.regs[10] = exit_code;
            self.halted = true;
            return Ok(None);
        }
        if self.read_sys_mmio(addr).is_some() {
            return Ok(None);
        }
        if self.write_timer_mmio(addr, val) {
            return Ok(None);
        }
        if self.write_evt_mmio(addr, val) {
            return Ok(None);
        }
        if let Some(res) = self.block.write_reg_u32(addr, val) {
            if res? {
                self.evt_latches |= EVT_DISK;
                self.event_notifier.notify();
            }
            return Ok(None);
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 4 })
    }

    // =========================================================================
    // Linear RAM Accessors (dynamic `self.ram.len()`)
    // =========================================================================

    pub fn read_u8(&self, addr: u32) -> Result<u8, SocError> {
        let a = addr as usize;
        if a >= self.ram.len() {
            return Err(SocError::MemoryOutOfBounds { addr, size: 1 });
        }
        Ok(self.ram[a])
    }

    pub fn read_u16(&self, addr: u32) -> Result<u16, SocError> {
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        let a = addr as usize;
        if a.checked_add(2).is_none_or(|end| end > self.ram.len()) {
            return Err(SocError::MemoryOutOfBounds { addr, size: 2 });
        }
        Ok(u16::from_le_bytes([self.ram[a], self.ram[a + 1]]))
    }

    pub fn read_u32(&self, addr: u32) -> Result<u32, SocError> {
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        let a = addr as usize;
        if a.checked_add(4).is_none_or(|end| end > self.ram.len()) {
            return Err(SocError::MemoryOutOfBounds { addr, size: 4 });
        }
        Ok(u32::from_le_bytes([
            self.ram[a],
            self.ram[a + 1],
            self.ram[a + 2],
            self.ram[a + 3],
        ]))
    }

    pub fn write_u8(&mut self, addr: u32, val: u8) -> Result<(), SocError> {
        let a = addr as usize;
        if a >= self.ram.len() {
            return Err(SocError::MemoryOutOfBounds { addr, size: 1 });
        }
        self.ram[a] = val;
        Ok(())
    }

    pub fn write_u16(&mut self, addr: u32, val: u16) -> Result<(), SocError> {
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        let a = addr as usize;
        if a.checked_add(2).is_none_or(|end| end > self.ram.len()) {
            return Err(SocError::MemoryOutOfBounds { addr, size: 2 });
        }
        let b = val.to_le_bytes();
        self.ram[a..a + 2].copy_from_slice(&b);
        Ok(())
    }

    pub fn write_u32(&mut self, addr: u32, val: u32) -> Result<(), SocError> {
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        let a = addr as usize;
        if a.checked_add(4).is_none_or(|end| end > self.ram.len()) {
            return Err(SocError::MemoryOutOfBounds { addr, size: 4 });
        }
        let b = val.to_le_bytes();
        self.ram[a..a + 4].copy_from_slice(&b);
        Ok(())
    }
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::{
        BLK_CMD_ADDR, BLK_CMD_READ_SECTOR, BLK_CMD_WRITE_SECTOR, BLK_DATA_BUF_BASE,
        BLK_ERR_CODE_ADDR, BLK_ERR_OK, BLK_NUM_SECTORS_ADDR, BLK_SECTOR_IDX_ADDR,
        BLK_STATUS_ADDR, BLK_STATUS_PRESENT, BLK_STATUS_READY,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    fn make_elf(entry: u32, vaddr: u32, code: &[u8], memsz: usize) -> Vec<u8> {
        let mut elf = vec![0u8; 84 + code.len()];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 1; // ELFCLASS32
        elf[5] = 1; // ELFDATA2LSB
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // EM_RISCV
        elf[24..28].copy_from_slice(&entry.to_le_bytes());
        elf[28..32].copy_from_slice(&52u32.to_le_bytes()); // e_phoff
        elf[42..44].copy_from_slice(&32u16.to_le_bytes()); // e_phentsize
        elf[44..46].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        // PT_LOAD header
        elf[52..56].copy_from_slice(&1u32.to_le_bytes());
        elf[56..60].copy_from_slice(&84u32.to_le_bytes()); // p_offset
        elf[60..64].copy_from_slice(&vaddr.to_le_bytes()); // p_vaddr
        elf[68..72].copy_from_slice(&(code.len() as u32).to_le_bytes());
        elf[72..76].copy_from_slice(&(memsz as u32).to_le_bytes());
        elf[84..84 + code.len()].copy_from_slice(code);
        elf
    }

    fn enc_i(imm: i32, rs1: u32, f3: u32, rd: u32, op: u32) -> u32 {
        (((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
    }
    fn enc_u(imm20: u32, rd: u32, op: u32) -> u32 {
        (imm20 << 12) | (rd << 7) | op
    }
    fn enc_s(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
        let u = imm as u32;
        (((u >> 5) & 0x7F) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((u & 0x1F) << 7) | 0x23
    }
    fn enc_b(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
        let u = (imm as u32) & !1;
        (((u >> 12) & 1) << 31)
            | (((u >> 5) & 0x3F) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (f3 << 12)
            | (((u >> 1) & 0xF) << 8)
            | (((u >> 11) & 1) << 7)
            | 0x63
    }

    #[test]
    fn test_alignment_and_malformed_elf_rejected() {
        let mut soc = Soc::new();
        assert!(matches!(
            soc.read_u16(3),
            Err(SocError::MisalignedAccess { addr: 3, align: 2 })
        ));
        assert!(matches!(
            soc.read_u32(2),
            Err(SocError::MisalignedAccess { addr: 2, align: 4 })
        ));
        assert!(matches!(
            soc.write_u32(6, 0x1234),
            Err(SocError::MisalignedAccess { addr: 6, align: 4 })
        ));

        // Build minimal malformed ELF with p_filesz (16) > p_memsz (8)
        let mut elf = vec![0u8; 84];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 1;
        elf[5] = 1;
        elf[16..18].copy_from_slice(&2u16.to_le_bytes());
        elf[18..20].copy_from_slice(&243u16.to_le_bytes());
        elf[24..28].copy_from_slice(&0u32.to_le_bytes());
        elf[28..32].copy_from_slice(&52u32.to_le_bytes());
        elf[42..44].copy_from_slice(&32u16.to_le_bytes());
        elf[44..46].copy_from_slice(&1u16.to_le_bytes());
        elf[52..56].copy_from_slice(&1u32.to_le_bytes());
        elf[56..60].copy_from_slice(&0u32.to_le_bytes());
        elf[60..64].copy_from_slice(&0u32.to_le_bytes());
        elf[68..72].copy_from_slice(&16u32.to_le_bytes());
        elf[72..76].copy_from_slice(&8u32.to_le_bytes());
        assert!(matches!(soc.load_elf(&elf), Err(SocError::InvalidElf(_))));
    }

    #[test]
    fn test_bus_mmio_and_unlimited_window_loop() {
        let mut soc = Soc::new();
        soc.attach_net_backend(Box::new(crate::net::ScriptedNetBackend::new()));

        assert_eq!(soc.bus_write_u8(UART_TX_ADDR, b'X').unwrap(), Some(b'X'));
        assert_eq!(soc.uart_text(), "X");

        let status = soc.bus_read_u32(crate::net::NIC_STATUS_ADDR).unwrap();
        assert_eq!(
            status,
            crate::net::NIC_STATUS_RX_READY
                | crate::net::NIC_STATUS_TX_READY
                | crate::net::NIC_STATUS_LINK_UP
        );
        let mac_lo = soc.bus_read_u32(crate::net::NIC_MAC_LO_ADDR).unwrap();
        assert_eq!(mac_lo.to_le_bytes(), [0x02, 0x4C, 0x41, 0x49]);
        let _uptime = soc.bus_read_u32(SYS_UPTIME_MS_ADDR).unwrap();

        soc.write_u32(0, 0x0000_0013).unwrap(); // nop
        soc.write_u32(4, 0x0010_0073).unwrap(); // ebreak
        let (outcome, _) = soc.run_reference_window(0, false);
        assert!(outcome.halted);
        assert_eq!(outcome.windows, 1);
        assert_eq!(soc.windows_executed, 1);
        assert_eq!(soc.bus_read_u32(SYS_WINDOWS_LO_ADDR).unwrap(), 1);
        assert_eq!(soc.bus_read_u32(SYS_CYCLES_LO_ADDR).unwrap(), 2);
    }

    #[test]
    fn test_configurable_2mib_ram_and_elf_load() {
        let legacy = Soc::new();
        assert_eq!(legacy.ram_len(), 64 * 1024);

        let mut soc = Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE);
        assert_eq!(soc.ram_len(), 2 * 1024 * 1024);
        assert_eq!(
            soc.bus_read_u32(SYS_RAM_BYTES_ADDR).unwrap(),
            DEFAULT_NAVI_RAM_SIZE as u32
        );

        // Load ELF at 0x0010_0000 (1 MiB) — well above legacy 64 KiB cap!
        let high_entry = 0x0010_0000u32;
        let code = 0x0010_0073u32.to_le_bytes(); // ebreak
        let elf = make_elf(high_entry, high_entry, &code, 4096);
        assert_eq!(soc.load_elf(&elf).unwrap(), high_entry);
        assert_eq!(soc.read_u32(high_entry).unwrap(), 0x0010_0073);

        // Read/write near top of 2 MiB RAM
        let last_word = (DEFAULT_NAVI_RAM_SIZE - 4) as u32;
        soc.bus_write_u32(last_word, 0xA1B2_C3D4).unwrap();
        assert_eq!(soc.bus_read_u32(last_word).unwrap(), 0xA1B2_C3D4);
        soc.bus_write_u8((DEFAULT_NAVI_RAM_SIZE - 1) as u32, 0x7E)
            .unwrap();
        assert_eq!(soc.bus_read_u8((DEFAULT_NAVI_RAM_SIZE - 1) as u32).unwrap(), 0x7E);
        assert!(matches!(
            soc.bus_write_u32(DEFAULT_NAVI_RAM_SIZE as u32, 0),
            Err(SocError::MemoryOutOfBounds { .. })
        ));
    }

    #[test]
    fn test_uart_rx_fifo_eof_and_tx_hook() {
        let mut soc = Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE);
        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let cap_clone = Arc::clone(&captured);
        soc.set_uart_tx_hook(move |b| {
            cap_clone.lock().unwrap().push(b);
        });

        // Initially empty, not EOF
        assert_eq!(soc.bus_read_u32(UART_STATUS_ADDR).unwrap(), UART_STATUS_TX_READY);
        assert_eq!(soc.bus_read_u32(UART_RX_LEN_ADDR).unwrap(), 0);
        assert_eq!(soc.bus_read_u32(UART_RX_DATA_ADDR).unwrap(), UART_RX_EMPTY);

        // Push bytes + set EOF: RX_EOF stays 0 until FIFO is completely drained!
        soc.push_uart_rx(b"Hi");
        soc.set_uart_eof();
        assert_eq!(
            soc.bus_read_u32(UART_STATUS_ADDR).unwrap(),
            UART_STATUS_TX_READY | UART_STATUS_RX_READY
        );
        assert_eq!(soc.bus_read_u32(UART_RX_LEN_ADDR).unwrap(), 2);
        assert_eq!(soc.bus_read_u32_peek(UART_RX_DATA_ADDR).unwrap(), b'H' as u32);
        assert_eq!(soc.bus_read_u32(UART_RX_LEN_ADDR).unwrap(), 2); // peek did not pop!
        assert_eq!(soc.bus_read_u32(UART_RX_DATA_ADDR).unwrap(), b'H' as u32);
        assert_eq!(soc.bus_read_u32(UART_RX_DATA_ADDR).unwrap(), b'i' as u32);
        assert_eq!(soc.bus_read_u32(UART_RX_LEN_ADDR).unwrap(), 0);
        assert_eq!(
            soc.bus_read_u32(UART_STATUS_ADDR).unwrap(),
            UART_STATUS_TX_READY | UART_STATUS_RX_EOF
        );
        assert_eq!(soc.bus_read_u32(UART_RX_DATA_ADDR).unwrap(), UART_RX_EMPTY);

        // Live TX hook fires immediately on write
        soc.bus_write_u8(UART_TX_ADDR, b'O').unwrap();
        soc.bus_write_u32(UART_TX_ADDR, b'K' as u32).unwrap();
        assert_eq!(*captured.lock().unwrap(), b"OK");
        assert_eq!(soc.uart_text(), "OK");
    }

    #[test]
    fn test_virtual_and_wall_timer() {
        // Deterministic Virtual Clock
        let mut soc = Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE);
        soc.set_clock_mode(ClockMode::Virtual { insts_per_ms: 4 });
        soc.write_u32(0, 0x0000_0013).unwrap();
        soc.write_u32(4, 0x0000_0013).unwrap();
        soc.write_u32(8, 0x0000_0013).unwrap();
        soc.write_u32(12, 0x0000_0013).unwrap();
        soc.write_u32(16, 0x0010_0073).unwrap(); // 5 instructions -> 1 ms (rem 1)
        let _ = soc.run_reference_window(0, false);
        assert_eq!(soc.bus_read_u32(TIMER_NOW_MS_LO_ADDR).unwrap(), 1);
        assert_eq!(soc.bus_read_u32(TIMER_NOW_MS_HI_ADDR).unwrap(), 0);

        // Arm timer for 500 ms (tests 64-bit cmp & sticky FIRED latch)
        let cmp = 500u64;
        soc.bus_write_u32(TIMER_CMP_MS_LO_ADDR, cmp as u32).unwrap();
        soc.bus_write_u32(TIMER_CMP_MS_HI_ADDR, (cmp >> 32) as u32)
            .unwrap();
        soc.bus_write_u32(TIMER_CTRL_ADDR, TIMER_CTRL_ARMED).unwrap();
        assert_eq!(soc.bus_read_u32(TIMER_CTRL_ADDR).unwrap(), TIMER_CTRL_ARMED);
        assert_eq!(soc.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_TIMER, 0);

        // EVT_WAIT in Virtual mode fast-forwards straight to cmp=500ms without sleeping!
        soc.bus_write_u32(EVT_WAIT_MASK_ADDR, EVT_TIMER).unwrap();
        soc.bus_write_u32(EVT_WAIT_TIMEOUT_MS_ADDR, 0).unwrap();
        let start = Instant::now();
        let pending = soc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        assert!(start.elapsed() < Duration::from_millis(200));
        assert_ne!(pending & EVT_TIMER, 0);
        assert_eq!(soc.bus_read_u32(TIMER_NOW_MS_LO_ADDR).unwrap(), 500);
        assert_eq!(soc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap(), 1);
        assert_eq!(soc.bus_read_u32(SYS_IDLE_MS_ADDR).unwrap(), 499);
        assert_eq!(
            soc.bus_read_u32(TIMER_CTRL_ADDR).unwrap(),
            TIMER_CTRL_ARMED | TIMER_CTRL_FIRED
        );

        // Disarm clears FIRED latch
        soc.bus_write_u32(TIMER_CTRL_ADDR, 0).unwrap();
        assert_eq!(soc.bus_read_u32(TIMER_CTRL_ADDR).unwrap(), 0);
        assert_eq!(soc.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_TIMER, 0);

        // Re-arm with cmp=1000 and timeout=100 -> fast-forwards to 600ms (min(1000, 500+100))
        soc.bus_write_u32(TIMER_CMP_MS_LO_ADDR, 1000).unwrap();
        soc.bus_write_u32(TIMER_CTRL_ADDR, TIMER_CTRL_ARMED).unwrap();
        soc.bus_write_u32(EVT_WAIT_TIMEOUT_MS_ADDR, 100).unwrap();
        let pending2 = soc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        assert_eq!(pending2 & EVT_TIMER, 0);
        assert_eq!(soc.bus_read_u32(TIMER_NOW_MS_LO_ADDR).unwrap(), 600);
        assert_eq!(soc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap(), 2);
        assert_eq!(soc.bus_read_u32(SYS_IDLE_MS_ADDR).unwrap(), 599);

        // Wall-clock mode timer fires after real short interval
        let mut wsoc = Soc::new();
        let target = wsoc.now_ms() + 15;
        wsoc.bus_write_u32(TIMER_CMP_MS_LO_ADDR, target as u32).unwrap();
        wsoc.bus_write_u32(TIMER_CMP_MS_HI_ADDR, (target >> 32) as u32)
            .unwrap();
        wsoc.bus_write_u32(TIMER_CTRL_ADDR, TIMER_CTRL_ARMED).unwrap();
        wsoc.bus_write_u32(EVT_WAIT_MASK_ADDR, EVT_TIMER).unwrap();
        wsoc.bus_write_u32(EVT_WAIT_TIMEOUT_MS_ADDR, 500).unwrap();
        let wp = wsoc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        assert_ne!(wp & EVT_TIMER, 0);
        assert!(wsoc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap() >= 1);
    }

    #[test]
    fn test_event_controller_zero_lost_wakeup_and_sw_wake() {
        let mut soc = Soc::new();
        // Zero lost wakeup: event arrives BEFORE guest calls EVT_WAIT -> returns immediately!
        soc.push_uart_rx(b"z");
        soc.bus_write_u32(EVT_WAIT_MASK_ADDR, EVT_UART_RX).unwrap();
        let p = soc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        assert_ne!(p & EVT_UART_RX, 0);
        assert_eq!(soc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap(), 0);
        assert_eq!(soc.bus_read_u32(UART_RX_DATA_ADDR).unwrap(), b'z' as u32);

        // Software wake latch + ack
        soc.bus_write_u32(EVT_SW_WAKE_ADDR, 1).unwrap();
        assert_ne!(soc.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_WAKE, 0);
        soc.bus_write_u32(EVT_ACK_ADDR, EVT_WAKE).unwrap();
        assert_eq!(soc.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_WAKE, 0);

        // Cross-thread UART RX wakes blocked EVT_WAIT well before 2s timeout
        let rx = soc.uart_rx_handle();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            rx.push(b"!");
        });
        soc.bus_write_u32(EVT_WAIT_TIMEOUT_MS_ADDR, 2000).unwrap();
        let start = Instant::now();
        let p2 = soc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        handle.join().unwrap();
        assert_ne!(p2 & EVT_UART_RX, 0);
        assert!(start.elapsed() < Duration::from_millis(500));
        assert_eq!(soc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap(), 1);
        assert_eq!(soc.bus_read_u32(UART_RX_DATA_ADDR).unwrap(), b'!' as u32);
        // Also confirm UserNetBridge UDP arrival wakes EVT_WAIT immediately (no 50ms poll sleep)
        let udp_cfg = crate::net::UserNetConfig {
            udp_bind: Some("127.0.0.1:0".to_string()),
            ..crate::net::UserNetConfig::default()
        };
        let bridge = crate::net::UserNetBridge::new(udp_cfg).unwrap();
        let udp_addr = bridge.udp_local_addr().unwrap();
        soc.attach_net_backend(Box::new(bridge));
        soc.bus_write_u32(EVT_WAIT_MASK_ADDR, EVT_NET_RX).unwrap();
        soc.bus_write_u32(EVT_WAIT_TIMEOUT_MS_ADDR, 2000).unwrap();
        let net_sender = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            let sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
            let _ = sock.send_to(b"wake", udp_addr);
        });
        let start_net = Instant::now();
        let p_net = soc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        net_sender.join().unwrap();
        assert_ne!(p_net & EVT_NET_RX, 0);
        assert!(start_net.elapsed() < Duration::from_millis(500));
        assert_eq!(soc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap(), 2);

        // Zero lost wakeup for EOF arriving while guest is blocked in EVT_WAIT
        soc.bus_write_u32(EVT_WAIT_MASK_ADDR, EVT_UART_RX).unwrap();
        let rx_eof = soc.uart_rx_handle();
        let eof_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(15));
            rx_eof.set_eof();
        });
        let p_eof = soc.bus_read_u32(EVT_WAIT_ADDR).unwrap();
        eof_thread.join().unwrap();
        assert_ne!(p_eof & EVT_UART_RX, 0);
        assert_ne!(
            soc.bus_read_u32(UART_STATUS_ADDR).unwrap() & UART_STATUS_RX_EOF,
            0
        );
    }

    #[test]
    fn test_block_device_mmio_and_evt_disk_latch() {
        let mut soc = Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE);
        let mut path = std::env::temp_dir();
        path.push(format!("lainv_soc_blk_test_{}.img", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let dev = VirtBlockDevice::create_file(&path, 16).unwrap();
        soc.attach_block_device(dev);
        assert_eq!(
            soc.bus_read_u32(BLK_STATUS_ADDR).unwrap(),
            BLK_STATUS_PRESENT | BLK_STATUS_READY
        );
        assert_eq!(soc.bus_read_u32(BLK_NUM_SECTORS_ADDR).unwrap(), 16);

        // Write sector 3 via bus MMIO and check EVT_DISK latch
        soc.bus_write_u32(BLK_DATA_BUF_BASE, 0x1122_3344).unwrap();
        soc.bus_write_u16(BLK_DATA_BUF_BASE + 4, 0x5566).unwrap();
        soc.bus_write_u8(BLK_DATA_BUF_BASE + 6, 0x77).unwrap();
        soc.bus_write_u32(BLK_SECTOR_IDX_ADDR, 3).unwrap();
        soc.bus_write_u32(BLK_CMD_ADDR, BLK_CMD_WRITE_SECTOR).unwrap();
        assert_eq!(soc.bus_read_u32(BLK_ERR_CODE_ADDR).unwrap(), BLK_ERR_OK);
        assert_ne!(soc.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_DISK, 0);
        soc.bus_write_u32(EVT_ACK_ADDR, EVT_DISK).unwrap();
        assert_eq!(soc.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_DISK, 0);

        // Reopen in fresh Soc and read back
        let mut soc2 = Soc::new();
        soc2.attach_block_device(VirtBlockDevice::open_file(&path, true).unwrap());
        soc2.bus_write_u32(BLK_SECTOR_IDX_ADDR, 3).unwrap();
        soc2.bus_write_u32(BLK_CMD_ADDR, BLK_CMD_READ_SECTOR).unwrap();
        assert_eq!(soc2.bus_read_u32(BLK_DATA_BUF_BASE).unwrap(), 0x1122_3344);
        assert_eq!(soc2.bus_read_u16(BLK_DATA_BUF_BASE + 4).unwrap(), 0x5566);
        assert_eq!(soc2.bus_read_u8(BLK_DATA_BUF_BASE + 6).unwrap(), 0x77);
        assert_ne!(soc2.bus_read_u32(EVT_PENDING_ADDR).unwrap() & EVT_DISK, 0);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_telemetry_and_shutdown() {
        let mut soc = Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE);
        soc.set_backend_id(BACKEND_ID_CUDA_GPUVM_W8A16);
        assert_eq!(
            soc.bus_read_u32(SYS_BACKEND_ID_ADDR).unwrap(),
            BACKEND_ID_CUDA_GPUVM_W8A16
        );
        assert_eq!(
            soc.bus_read_u32(SYS_MIN_MARGIN_Q16_ADDR).unwrap(),
            i32::MAX as u32
        );
        soc.update_min_margin(2.5);
        assert_eq!(
            soc.bus_read_u32(SYS_MIN_MARGIN_Q16_ADDR).unwrap(),
            (2.5 * 65536.0) as u32
        );
        soc.update_min_margin(10.0); // higher margin must not overwrite min!
        assert_eq!(
            soc.bus_read_u32(SYS_MIN_MARGIN_Q16_ADDR).unwrap(),
            (2.5 * 65536.0) as u32
        );
        soc.record_shadow_mismatch();
        soc.record_shadow_mismatch();
        assert_eq!(soc.bus_read_u32(SYS_SHADOW_MISMATCHES_ADDR).unwrap(), 2);

        // Guest program writes val=4 to SYS_SHUTDOWN (0x1000_0234) -> halts with a0=3,
        // and trailing store to UART_TX in the SAME window must NOT execute!
        let code = [
            enc_u(0x10000, 5, 0x37),       // lui x5, 0x10000
            enc_i(4, 0, 0, 6, 0x13),       // addi x6, x0, 4
            enc_s(0x234, 6, 5, 2),         // sw x6, 0x234(x5) -> SYS_SHUTDOWN(4) -> a0=3
            enc_s(0x000, 6, 5, 0),         // sb x6, 0(x5) -> MUST NOT execute!
        ];
        for (i, inst) in code.iter().enumerate() {
            soc.write_u32((i * 4) as u32, *inst).unwrap();
        }
        let (outcome, _) = soc.run_reference_window(10, false);
        assert!(outcome.halted);
        assert_eq!(outcome.regs[10], 3);
        assert_eq!(soc.shutdown_code(), Some(3));
        assert!(outcome.uart_output.is_empty());
        assert_eq!(outcome.retired_insts, 3);
    }

    #[test]
    fn test_single_side_effect_and_shadow_consistency() {
        struct CountingBadBackend {
            calls: usize,
        }
        impl WindowBackend for CountingBadBackend {
            fn execute(&mut self, req: &WindowRequest) -> Result<WindowResponse, String> {
                self.calls += 1;
                let mut r = step_rv32i_window(req)?;
                // Corrupt lane 0 alu_out on the first call only to verify stop_on_mismatch suppresses MMIO!
                if self.calls == 1 {
                    r.alu_out[0] ^= 1;
                }
                Ok(r)
            }
            fn last_min_margin(&self) -> Option<f32> {
                Some(1.25)
            }
        }

        let mut soc = Soc::new();
        let tx_count = Arc::new(AtomicUsize::new(0));
        let tx_clone = Arc::clone(&tx_count);
        soc.set_uart_tx_hook(move |_| {
            tx_clone.fetch_add(1, Ordering::SeqCst);
        });
        soc.push_uart_rx(b"AB");

        // Program:
        // 0: lui x5, 0x10000
        // 1: lw  x10, 4(x5)      -> pop 'A' ONCE (load barrier!)
        // 2: beq x0, x0, +8      -> jump to 16 (squash lane 3!)
        // 3: sb  x10, 0(x5)      -> SQUASHED! must NOT print!
        // 4: sb  x10, 0(x5)      -> prints 'A' ONCE
        // 5: ebreak
        let prog = [
            enc_u(0x10000, 5, 0x37),
            enc_i(4, 5, 2, 10, 0x03),
            enc_b(8, 0, 0, 0),
            enc_s(0, 10, 5, 0),
            enc_s(0, 10, 5, 0),
            0x0010_0073,
        ];
        for (i, inst) in prog.iter().enumerate() {
            soc.write_u32((i * 4) as u32, *inst).unwrap();
        }

        // First run stops on mismatch -> ZERO side effects committed, shadow_mismatches == 1, min_margin updated!
        let mut backend = CountingBadBackend { calls: 0 };
        let (bad_out, _) = soc.run_window_loop(&mut backend, 10, true, true, false);
        assert_eq!(bad_out.shadow_mismatches, 1);
        assert_eq!(soc.shadow_mismatches(), 1);
        assert_eq!(soc.bus_read_u32(UART_RX_LEN_ADDR).unwrap(), 2); // NOT popped!
        assert_eq!(tx_count.load(Ordering::SeqCst), 0);
        assert_eq!(soc.min_margin_q16(), (1.25 * 65536.0) as i32);

        // Second run with reference shadow enabled -> pops 'A' exactly once ('B' remains!), prints 'A' exactly once!
        let mut ref_b = ReferenceWindowBackend;
        let (ok_out, trace) = soc.run_window_loop(&mut ref_b, 10, true, true, true);
        assert!(ok_out.halted);
        assert_eq!(ok_out.shadow_mismatches, 0);
        assert_eq!(ok_out.regs[10], b'A' as u32);
        assert_eq!(trace[0].mem_rdata[1], Some(b'A' as u32)); // shadow snapshot saw exact popped byte
        assert_eq!(soc.bus_read_u32(UART_RX_LEN_ADDR).unwrap(), 1); // 'B' still unread!
        assert_eq!(tx_count.load(Ordering::SeqCst), 1);
        assert_eq!(ok_out.uart_output, "A");

        // Verify squashed BLK_CMD store after taken branch never executes and EVT_WAIT runs once
        let mut bsoc = Soc::new();
        bsoc.attach_block_device(VirtBlockDevice::with_sectors(2));
        bsoc.bus_write_u32(EVT_SW_WAKE_ADDR, 1).unwrap();
        let bprog = [
            enc_u(0x10000, 5, 0x37),    // lui x5, 0x10000
            enc_i(1, 0, 0, 6, 0x13),    // addi x6, x0, 1 (READ_SECTOR)
            enc_b(8, 0, 0, 0),          // beq x0, x0, +8 -> skip squashed BLK_CMD
            enc_s(0x50C, 6, 5, 2),      // sw x6, 0x50C(x5) -> SQUASHED! must NOT run!
            enc_i(0x414, 5, 2, 10, 0x03), // lw x10, 0x414(x5) -> EVT_WAIT (load barrier)
            0x0010_0073,                // ebreak
        ];
        for (i, inst) in bprog.iter().enumerate() {
            bsoc.write_u32((i * 4) as u32, *inst).unwrap();
        }
        let mut ref_b2 = ReferenceWindowBackend;
        let (bout, _) = bsoc.run_window_loop(&mut ref_b2, 10, true, true, false);
        assert!(bout.halted);
        assert_eq!(bout.shadow_mismatches, 0);
        assert_eq!(bsoc.block.reads_completed, 0);
        assert_eq!(bout.regs[10] & EVT_WAKE, EVT_WAKE);
        assert_eq!(bsoc.bus_read_u32(SYS_IDLE_PAUSES_ADDR).unwrap(), 0);
    }

    #[test]
    fn test_checkpoint_save_and_restore() {
        let mut path = std::env::temp_dir();
        path.push(format!("lainv_ckpt_test_{}.bin", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let mut soc = Soc::with_ram_size(DEFAULT_NAVI_RAM_SIZE);
        soc.set_clock_mode(ClockMode::Virtual { insts_per_ms: 10 });
        soc.set_backend_id(BACKEND_ID_CUDA_FP16);
        soc.attach_block_device(VirtBlockDevice::with_sectors(4));
        soc.write_u32(0x1000, 0xCAFE_1234).unwrap();
        soc.write_u32(0x10_0000, 0xBEEF_5678).unwrap();
        soc.regs[5] = 42;
        soc.pc = 0x200;
        soc.cycles = 1234;
        soc.windows_executed = 400;
        soc.mdu_ops_executed = 17;
        soc.virtual_now_ms = 99;
        soc.timer_cmp_ms = 250;
        soc.timer_armed = true;
        soc.evt_latches = EVT_WAKE | EVT_DISK;
        soc.evt_wait_mask = EVT_TIMER | EVT_WAKE;
        soc.evt_wait_timeout_ms = 75;
        soc.shadow_mismatches = 1;
        soc.update_min_margin(0.75);
        soc.idle_pauses = 5;
        soc.idle_ms = 120;
        soc.bus_write_u8(UART_TX_ADDR, b'Z').unwrap();
        soc.bus_write_u32(BLK_SECTOR_IDX_ADDR, 2).unwrap();
        soc.bus_write_u32(BLK_DATA_BUF_BASE, 0x1357_2468).unwrap();

        soc.save_checkpoint(&path).unwrap();

        // Restore into a brand-new smaller SoC and verify every field round-trips identically
        let mut restored = Soc::new();
        restored.attach_block_device(VirtBlockDevice::with_sectors(4));
        restored.load_checkpoint(&path).unwrap();

        assert_eq!(restored.ram_len(), DEFAULT_NAVI_RAM_SIZE);
        assert_eq!(restored.read_u32(0x1000).unwrap(), 0xCAFE_1234);
        assert_eq!(restored.read_u32(0x10_0000).unwrap(), 0xBEEF_5678);
        assert_eq!(restored.regs[5], 42);
        assert_eq!(restored.pc, 0x200);
        assert_eq!(restored.cycles, 1234);
        assert_eq!(restored.windows_executed, 400);
        assert_eq!(restored.mdu_ops_executed, 17);
        assert_eq!(
            restored.clock_mode(),
            ClockMode::Virtual { insts_per_ms: 10 }
        );
        assert_eq!(restored.now_ms(), 99);
        assert_eq!(restored.bus_read_u32(TIMER_CMP_MS_LO_ADDR).unwrap(), 250);
        assert_eq!(restored.bus_read_u32(TIMER_CTRL_ADDR).unwrap(), TIMER_CTRL_ARMED);
        assert_eq!(
            restored.bus_read_u32(EVT_PENDING_ADDR).unwrap() & (EVT_WAKE | EVT_DISK),
            EVT_WAKE | EVT_DISK
        );
        assert_eq!(
            restored.bus_read_u32(EVT_WAIT_MASK_ADDR).unwrap(),
            EVT_TIMER | EVT_WAKE
        );
        assert_eq!(restored.bus_read_u32(EVT_WAIT_TIMEOUT_MS_ADDR).unwrap(), 75);
        assert_eq!(restored.backend_id(), BACKEND_ID_CUDA_FP16);
        assert_eq!(restored.shadow_mismatches(), 1);
        assert_eq!(restored.min_margin_q16(), (0.75 * 65536.0) as i32);
        assert_eq!(restored.idle_pauses(), 5);
        assert_eq!(restored.idle_ms(), 120);
        assert_eq!(restored.uart_text(), "Z");
        assert_eq!(restored.bus_read_u32(BLK_SECTOR_IDX_ADDR).unwrap(), 2);
        assert_eq!(restored.bus_read_u32(BLK_DATA_BUF_BASE).unwrap(), 0x1357_2468);

        let _ = std::fs::remove_file(&path);
    }
}
