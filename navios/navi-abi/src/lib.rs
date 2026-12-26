//! Stable cross-ELF C ABI for NAVI OS (`riscv32im-unknown-none-elf`).
//!
//! # ABI Guarantees
//! - Every type crossing the kernel <-> user ELF boundary is `#[repr(C)]` or `#[repr(u32)]`.
//! - Every cross-ELF entry point and syscall function pointer uses `extern "C"`.
//! - No Rust trait objects, `Future`, `Waker`, `&str`, slices, or unstable-layout types cross the boundary.
//! - Binary compatibility is guarded by [`NAVI_ABI_VERSION`] and explicit `struct_size` checks at init.

#![no_std]
#![deny(missing_debug_implementations)]

use core::mem::size_of;

// =============================================================================
// Version & Magic Constants
// =============================================================================

/// Current NAVI OS cross-ELF ABI version.
pub const NAVI_ABI_VERSION: u32 = 1;

/// Magic word identifying a NAVI OS ELF metadata header (`"NAVI"` in big-endian ASCII).
pub const NAVI_APP_MAGIC: u32 = 0x4E41_5649;

// =============================================================================
// Event Masks (matching SoC Event Controller + OS Scheduler Events)
// =============================================================================

/// UART RX FIFO has unread byte(s) or reached EOF.
pub const EVT_UART_RX: u32 = 1 << 0;
/// Virtual NIC has a pending Ethernet frame or TCP socket state change.
pub const EVT_NET_RX: u32 = 1 << 1;
/// Virtual timer deadline reached.
pub const EVT_TIMER: u32 = 1 << 2;
/// Block device operation completed.
pub const EVT_DISK: u32 = 1 << 3;
/// Explicit software wakeup.
pub const EVT_WAKE: u32 = 1 << 4;
/// A child process exited (reapable via `try_wait`).
pub const EVT_CHILD_EXIT: u32 = 1 << 5;

/// Bitmask covering all defined hardware + OS events.
pub const EVT_ALL: u32 =
    EVT_UART_RX | EVT_NET_RX | EVT_TIMER | EVT_DISK | EVT_WAKE | EVT_CHILD_EXIT;

// =============================================================================
// App Entry Commands (`_start` dispatcher)
// =============================================================================

/// Initialize app runtime:
/// - `arg0`: `*const NaviApiTable`
/// - `arg1`: `*const AppArgs` (may be null for defaults)
/// - `out`: unused (may be null)
/// - returns `0` on success, `< 0` on error (e.g. [`ERR_ABI_MISMATCH`]).
pub const APP_CMD_INIT: u32 = 0;

/// Poll cooperative app state machine once:
/// - `arg0`: `fired_events: u32` bitmask since previous poll
/// - `arg1`: `now_ms: u32` low 32 bits of current uptime in milliseconds
/// - `out`: `*mut PollOutcome` (must be non-null)
/// - returns `0` on success, `< 0` on error.
pub const APP_CMD_POLL: u32 = 1;

/// Tear down and drop app state on kill or exit cleanup:
/// - `arg0`: `0`
/// - `arg1`: `0`
/// - `out`: unused (may be null)
/// - returns `0`.
pub const APP_CMD_DROP: u32 = 2;

// =============================================================================
// Filesystem Constants (matching `navi-fs` inode kinds and write modes)
// =============================================================================

/// Truncate existing file to 0 bytes before writing.
pub const WRITE_TRUNCATE: u32 = 1 << 0;
/// Create the file if it does not already exist.
pub const WRITE_CREATE: u32 = 1 << 1;
/// Append data to the end of the file (ignores `offset`).
pub const WRITE_APPEND: u32 = 1 << 2;

pub const FS_KIND_FREE: u8 = 0;
pub const FS_KIND_FILE: u8 = 1;
pub const FS_KIND_DIR: u8 = 2;

/// Maximum filename bytes carried in [`AbiDirEntry`].
pub const ABI_DIR_NAME_MAX: usize = 32;

/// Maximum process name bytes carried in [`AbiProcInfo`].
pub const ABI_PROC_NAME_MAX: usize = 24;

// =============================================================================
// SoC Backend IDs (matching `SYS_BACKEND_ID` MMIO register)
// =============================================================================

pub const BACKEND_REF: u32 = 0;
pub const BACKEND_CUDA_FP16: u32 = 1;
pub const BACKEND_CUDA_W8A16: u32 = 2;
pub const BACKEND_CUDA_GPUVM_FP16: u32 = 3;
pub const BACKEND_CUDA_GPUVM_W8A16: u32 = 4;
pub const BACKEND_PYTORCH: u32 = 5;

// =============================================================================
// AppArgs Flags
// =============================================================================

/// Process was spawned in the background.
pub const APP_FLAG_BACKGROUND: u32 = 1 << 0;

// =============================================================================
// Standard Negative Error Codes (`i32`)
// =============================================================================

pub const ERR_OK: i32 = 0;
pub const ERR_PERM: i32 = -1;
pub const ERR_NOENT: i32 = -2;
pub const ERR_SRCH: i32 = -3;
pub const ERR_IO: i32 = -5;
pub const ERR_BADF: i32 = -9;
/// Operation would block; wait on relevant `EVT_*` and retry.
pub const ERR_AGAIN: i32 = -11;
pub const ERR_NOMEM: i32 = -12;
pub const ERR_EXIST: i32 = -17;
pub const ERR_NOTDIR: i32 = -20;
pub const ERR_ISDIR: i32 = -21;
pub const ERR_INVAL: i32 = -22;
pub const ERR_NOSPC: i32 = -28;
pub const ERR_ROFS: i32 = -30;
pub const ERR_NOSYS: i32 = -38;
pub const ERR_NOTEMPTY: i32 = -39;
pub const ERR_ADDRINUSE: i32 = -98;
pub const ERR_CONNRESET: i32 = -104;
pub const ERR_NOTCONN: i32 = -107;
/// End-of-file on non-blocking stream (e.g. `read_stdin` after stdin closed & drained).
pub const ERR_EOF: i32 = -1000;
/// Kernel/app `NAVI_ABI_VERSION` or `struct_size` mismatch.
pub const ERR_ABI_MISMATCH: i32 = -1001;
/// Kernel table full (process slots, sockets, listeners, etc.).
pub const ERR_NO_SLOTS: i32 = -1002;

// =============================================================================
// Cooperative App Polling ABI
// =============================================================================

/// Cooperative scheduling outcome reported by an app after `APP_CMD_POLL`.
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum PollStatus {
    /// App is immediately runnable (treat identically to `Yield` for round-robin fairness).
    Ready = 0,
    /// App voluntarily yields the CPU and wants to be polled again on the next scheduler pass.
    Yield = 1,
    /// App blocks until any bit in `PollOutcome::value` (`EVT_*`) fires or `timeout_ms` elapses.
    Wait = 2,
    /// App completed execution with exit code in `PollOutcome::value`.
    Exit = 3,
}

impl PollStatus {
    /// Convert a raw `u32` status tag back to [`PollStatus`].
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Ready),
            1 => Some(Self::Yield),
            2 => Some(Self::Wait),
            3 => Some(Self::Exit),
            _ => None,
        }
    }
}

/// Output structure written by `_start(APP_CMD_POLL, ...)`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PollOutcome {
    /// [`PollStatus`] discriminant (`0=Ready, 1=Yield, 2=Wait, 3=Exit`).
    pub status: u32,
    /// - For [`PollStatus::Wait`]: event bitmask (`EVT_*`) awaited (cast from `u32`).
    /// - For [`PollStatus::Exit`]: process exit code.
    /// - For [`PollStatus::Ready`] / [`PollStatus::Yield`]: `0`.
    pub value: i32,
    /// - For [`PollStatus::Wait`]: relative timeout in milliseconds (`0` = wait without timer).
    /// - Otherwise: `0`.
    pub timeout_ms: u32,
}

impl PollOutcome {
    #[inline]
    pub const fn ready() -> Self {
        Self {
            status: PollStatus::Ready as u32,
            value: 0,
            timeout_ms: 0,
        }
    }

    #[inline]
    pub const fn yield_now() -> Self {
        Self {
            status: PollStatus::Yield as u32,
            value: 0,
            timeout_ms: 0,
        }
    }

    #[inline]
    pub const fn wait(event_mask: u32, timeout_ms: u32) -> Self {
        Self {
            status: PollStatus::Wait as u32,
            value: event_mask as i32,
            timeout_ms,
        }
    }

    #[inline]
    pub const fn exit(exit_code: i32) -> Self {
        Self {
            status: PollStatus::Exit as u32,
            value: exit_code,
            timeout_ms: 0,
        }
    }

    #[inline]
    pub const fn status_enum(&self) -> Option<PollStatus> {
        PollStatus::from_u32(self.status)
    }

    #[inline]
    pub const fn wait_mask(&self) -> u32 {
        self.value as u32
    }
}

// =============================================================================
// App Metadata Header & Startup Arguments
// =============================================================================

/// Optional static header emitted into `.rodata.navi_header` by `#[navi_sdk::main]`.
///
/// The kernel only needs ELF `e_entry` (`_start`) to run an app, and may optionally
/// inspect `.rodata.navi_header` to pre-verify magic/ABI version or stack hint.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct NaviAppHeader {
    pub magic: u32,
    pub abi_version: u32,
    pub flags: u32,
    pub min_stack: u32,
}

impl NaviAppHeader {
    pub const fn new(min_stack: u32) -> Self {
        Self {
            magic: NAVI_APP_MAGIC,
            abi_version: NAVI_ABI_VERSION,
            flags: 0,
            min_stack,
        }
    }
}

/// Process launch arguments passed via `arg1` during [`APP_CMD_INIT`].
///
/// All pointers need only remain valid for the duration of the `APP_CMD_INIT` call;
/// `navi-sdk` copies `args` and `cwd` into the app's own `.bss`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct AppArgs {
    /// Must equal `core::mem::size_of::<AppArgs>() as u32` (or larger for forward-compatible extensions).
    pub struct_size: u32,
    /// Assigned process ID.
    pub pid: u32,
    /// Parent process ID (`0` if spawned by kernel init).
    pub ppid: u32,
    /// Stdout stream descriptor (`0` = kernel console).
    pub stdout_fd: u32,
    /// Stdin stream descriptor (`0` = kernel console).
    pub stdin_fd: u32,
    /// Launch flags (see `APP_FLAG_*`).
    pub flags: u32,
    /// UTF-8 argument byte buffer pointer (may be null if `args_len == 0`).
    pub args_ptr: *const u8,
    /// Length in bytes of `args_ptr`.
    pub args_len: usize,
    /// UTF-8 current working directory pointer (may be null if `cwd_len == 0`).
    pub cwd_ptr: *const u8,
    /// Length in bytes of `cwd_ptr`.
    pub cwd_len: usize,
}

impl AppArgs {
    pub const STRUCT_SIZE: u32 = size_of::<Self>() as u32;
}

/// Exact `extern "C"` signature of every NAVI ELF's `_start` entry point (`e_entry`).
pub type AppEntryFn =
    extern "C" fn(cmd: u32, arg0: usize, arg1: usize, out: *mut PollOutcome) -> i32;

// =============================================================================
// Syscall Data Transfer Structs
// =============================================================================

/// File/directory metadata returned by `fs_stat`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct AbiStat {
    pub inode: u32,
    pub size: u32,
    /// One of `FS_KIND_FILE` (1) or `FS_KIND_DIR` (2).
    pub kind: u8,
    pub flags: u8,
    pub _pad: u16,
    pub ctime: u32,
    pub mtime: u32,
}

/// Single directory entry returned by `fs_readdir`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct AbiDirEntry {
    pub inode: u32,
    pub size: u32,
    /// One of `FS_KIND_FILE` (1) or `FS_KIND_DIR` (2).
    pub kind: u8,
    /// Valid byte count in `name` (`<= ABI_DIR_NAME_MAX`).
    pub name_len: u8,
    pub _pad: u16,
    pub name: [u8; ABI_DIR_NAME_MAX],
}

impl Default for AbiDirEntry {
    fn default() -> Self {
        Self {
            inode: 0,
            size: 0,
            kind: FS_KIND_FREE,
            name_len: 0,
            _pad: 0,
            name: [0u8; ABI_DIR_NAME_MAX],
        }
    }
}

impl AbiDirEntry {
    #[inline]
    pub fn name_bytes(&self) -> &[u8] {
        let len = (self.name_len as usize).min(ABI_DIR_NAME_MAX);
        &self.name[..len]
    }

    #[inline]
    pub fn name_str(&self) -> &str {
        core::str::from_utf8(self.name_bytes()).unwrap_or("")
    }
}

/// Process state tag reported in [`AbiProcInfo`].
#[repr(u32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ProcState {
    Free = 0,
    Ready = 1,
    Running = 2,
    Waiting = 3,
    Exited = 4,
}

impl ProcState {
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Free),
            1 => Some(Self::Ready),
            2 => Some(Self::Running),
            3 => Some(Self::Waiting),
            4 => Some(Self::Exited),
            _ => None,
        }
    }
}

/// Process table entry returned by `proc_info`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct AbiProcInfo {
    pub pid: u32,
    pub ppid: u32,
    /// [`ProcState`] discriminant.
    pub state: u32,
    pub wait_mask: u32,
    pub exit_code: i32,
    pub mem_base: u32,
    pub mem_size: u32,
    pub polls: u32,
    pub name_len: u8,
    pub is_background: u8,
    pub _pad: u16,
    pub name: [u8; ABI_PROC_NAME_MAX],
}

impl Default for AbiProcInfo {
    fn default() -> Self {
        Self {
            pid: 0,
            ppid: 0,
            state: ProcState::Free as u32,
            wait_mask: 0,
            exit_code: 0,
            mem_base: 0,
            mem_size: 0,
            polls: 0,
            name_len: 0,
            is_background: 0,
            _pad: 0,
            name: [0u8; ABI_PROC_NAME_MAX],
        }
    }
}

impl AbiProcInfo {
    #[inline]
    pub fn name_bytes(&self) -> &[u8] {
        let len = (self.name_len as usize).min(ABI_PROC_NAME_MAX);
        &self.name[..len]
    }

    #[inline]
    pub fn name_str(&self) -> &str {
        core::str::from_utf8(self.name_bytes()).unwrap_or("")
    }
}

/// Network stack and NIC counters returned by `net_stats`.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct AbiNetStats {
    /// `1` if virtual NIC link is up, `0` otherwise.
    pub link_up: u32,
    pub mac: [u8; 6],
    pub _pad: u16,
    pub ip: [u8; 4],
    pub gateway_ip: [u8; 4],
    pub rx_packets: u32,
    pub tx_packets: u32,
    pub rx_bytes: u32,
    pub tx_bytes: u32,
    pub tcp_active_conns: u32,
    pub tcp_listeners: u32,
    pub rx_drops: u32,
}

/// Hardware + OS telemetry snapshot returned by `sys_info`.
///
/// Ordered with all `u64` fields first to avoid implicit padding on both RV32 and 64-bit hosts.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct AbiSysInfo {
    pub uptime_ms: u64,
    pub cycles: u64,
    pub windows_executed: u64,
    pub mdu_ops_executed: u64,
    pub ram_total_bytes: u32,
    pub ram_used_bytes: u32,
    /// One of `BACKEND_*` (see `SYS_BACKEND_ID` MMIO register).
    pub backend_id: u32,
    pub shadow_mismatches: u32,
    /// Minimum neural logit margin in Q16.16 fixed point (`0x7FFF_FFFF` if unset).
    pub min_margin_q16: i32,
    pub wall_ms: u32,
    pub idle_pauses: u32,
    pub idle_ms: u32,
    pub active_procs: u32,
    pub fs_total_blocks: u32,
    pub fs_used_blocks: u32,
    pub fs_total_inodes: u32,
    pub fs_used_inodes: u32,
    pub _reserved: u32,
}

// =============================================================================
// Kernel Syscall Function Table
// =============================================================================

/// Kernel API function table passed by pointer in `arg0` during [`APP_CMD_INIT`].
///
/// Both `abi_version` and `struct_size` MUST be validated by apps before calling any entry.
#[repr(C)]
#[derive(Copy, Clone)]
pub struct NaviApiTable {
    /// Must equal [`NAVI_ABI_VERSION`].
    pub abi_version: u32,
    /// Must be `>= core::mem::size_of::<NaviApiTable>() as u32`.
    pub struct_size: u32,

    // --- Console ---
    /// Write `len` bytes from `ptr` to stdout. Returns bytes written (`>= 0`) or `< 0` on error.
    pub write_stdout: extern "C" fn(ptr: *const u8, len: usize) -> i32,
    /// Non-blocking stdin read into `buf[..cap]`.
    /// Returns bytes read (`> 0`), `0` if FIFO is currently empty, or `< 0` on EOF (`ERR_EOF`) / error.
    pub read_stdin: extern "C" fn(buf: *mut u8, cap: usize) -> i32,

    // --- Process ---
    /// Return the current process ID.
    pub get_pid: extern "C" fn() -> u32,
    /// Spawn an ELF binary from filesystem `path` with command-line `args`.
    /// `background`: `0` = foreground, non-zero = background.
    /// Returns child PID (`> 0`) or `< 0` on error.
    pub spawn: extern "C" fn(
        path_ptr: *const u8,
        path_len: usize,
        args_ptr: *const u8,
        args_len: usize,
        background: u32,
    ) -> i32,
    /// Terminate process `pid`. Returns `0` on success or `< 0` on error.
    pub kill: extern "C" fn(pid: u32) -> i32,
    /// Advise the kernel that the current process intends to exit with `code`.
    /// This call returns normally; the app still concludes by returning `PollStatus::Exit`.
    pub exit_hint: extern "C" fn(code: i32),
    /// Non-blocking check whether child `pid` has exited.
    /// Returns `1` (and writes exit code to `*exit_code_out` if non-null) if exited & reaped,
    /// `0` if still running (wait on `EVT_CHILD_EXIT`), or `< 0` on error (`ERR_SRCH`).
    pub try_wait: extern "C" fn(pid: u32, exit_code_out: *mut i32) -> i32,
    /// Enumerate live/zombie processes by dense index `0, 1, 2, ...`.
    /// Returns `1` if populated into `*out`, `0` if past end, or `< 0` on error.
    pub proc_info: extern "C" fn(index: u32, out: *mut AbiProcInfo) -> i32,

    // --- Time ---
    /// Monotonic uptime in milliseconds.
    pub now_ms: extern "C" fn() -> u64,

    // --- Filesystem ---
    /// Read up to `cap` bytes starting at `offset` from file `path`.
    /// Returns bytes read (`>= 0`, `0` at EOF) or `< 0` on error.
    pub fs_read: extern "C" fn(
        path_ptr: *const u8,
        path_len: usize,
        offset: u32,
        buf: *mut u8,
        cap: usize,
    ) -> i32,
    /// Write `len` bytes to `path` at `offset` with `WRITE_*` flags.
    /// Returns bytes written (`>= 0`) or `< 0` on error.
    pub fs_write: extern "C" fn(
        path_ptr: *const u8,
        path_len: usize,
        offset: u32,
        data: *const u8,
        len: usize,
        flags: u32,
    ) -> i32,
    /// Query metadata for `path`. Returns `0` on success or `< 0` on error.
    pub fs_stat: extern "C" fn(path_ptr: *const u8, path_len: usize, out: *mut AbiStat) -> i32,
    /// Create directory `path`. Returns `0` on success or `< 0` on error.
    pub fs_mkdir: extern "C" fn(path_ptr: *const u8, path_len: usize) -> i32,
    /// Remove file or empty directory `path`. Returns `0` on success or `< 0` on error.
    pub fs_remove: extern "C" fn(path_ptr: *const u8, path_len: usize) -> i32,
    /// Read the `index`-th entry in directory `path`.
    /// Returns `1` if populated into `*out`, `0` if past end, or `< 0` on error.
    pub fs_readdir: extern "C" fn(
        path_ptr: *const u8,
        path_len: usize,
        index: u32,
        out: *mut AbiDirEntry,
    ) -> i32,

    // --- Network (Raw Ethernet + Kernel TCP) ---
    /// Non-blocking receive of one raw Ethernet frame into `buf[..cap]`.
    /// Returns frame length (`> 0`), `0` or `ERR_AGAIN` if none ready, or `< 0` on error.
    pub net_rx_frame: extern "C" fn(buf: *mut u8, cap: usize) -> i32,
    /// Transmit one raw Ethernet frame `data[..len]`.
    /// Returns bytes sent (`>= 0`) or `< 0` on error.
    pub net_tx_frame: extern "C" fn(data: *const u8, len: usize) -> i32,
    /// Open a TCP listener on `port`. Returns non-negative listener handle or `< 0` on error.
    pub net_tcp_listen: extern "C" fn(port: u16) -> i32,
    /// Non-blocking accept on `listener`.
    /// Returns non-negative connection handle, `ERR_AGAIN` (`-11`) if none pending, or `< 0` on error.
    pub net_tcp_accept: extern "C" fn(listener: i32) -> i32,
    /// Non-blocking TCP receive from `conn` into `buf[..cap]`.
    /// Returns bytes read (`> 0`), `0` on peer EOF/close, `ERR_AGAIN` (`-11`) if no data yet, or `< 0` on error.
    pub net_tcp_recv: extern "C" fn(conn: i32, buf: *mut u8, cap: usize) -> i32,
    /// Non-blocking TCP send of `data[..len]` on `conn`.
    /// Returns bytes accepted (`>= 0`), `ERR_AGAIN` (`-11`) if TX buffer full, or `< 0` on error.
    pub net_tcp_send: extern "C" fn(conn: i32, data: *const u8, len: usize) -> i32,
    /// Close a TCP listener or connection handle. Returns `0` on success or `< 0` on error.
    pub net_tcp_close: extern "C" fn(handle: i32) -> i32,
    /// Populate network stack and NIC statistics into `*out`. Returns `0` or `< 0`.
    pub net_stats: extern "C" fn(out: *mut AbiNetStats) -> i32,

    // --- Telemetry ---
    /// Populate hardware + kernel telemetry into `*out`. Returns `0` or `< 0`.
    pub sys_info: extern "C" fn(out: *mut AbiSysInfo) -> i32,
}

impl NaviApiTable {
    pub const STRUCT_SIZE: u32 = size_of::<Self>() as u32;

    /// Check whether this API table matches the current ABI version and minimum size.
    #[inline]
    pub const fn is_compatible(&self) -> bool {
        self.abi_version == NAVI_ABI_VERSION && self.struct_size >= Self::STRUCT_SIZE
    }
}

impl core::fmt::Debug for NaviApiTable {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NaviApiTable")
            .field("abi_version", &self.abi_version)
            .field("struct_size", &self.struct_size)
            .finish_non_exhaustive()
    }
}

// =============================================================================
// Compile-Time Layout Assertions
// =============================================================================

const _: () = {
    assert!(size_of::<PollStatus>() == 4);
    assert!(size_of::<PollOutcome>() == 12);
    assert!(size_of::<NaviAppHeader>() == 16);
    assert!(size_of::<AbiStat>() == 20);
    assert!(size_of::<AbiDirEntry>() == 44);
    assert!(size_of::<AbiProcInfo>() == 60);
    assert!(size_of::<AbiNetStats>() == 48);
    assert!(size_of::<AbiSysInfo>() == 88);
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of};

    #[test]
    fn poll_outcome_helpers_roundtrip() {
        let r = PollOutcome::ready();
        assert_eq!(r.status_enum(), Some(PollStatus::Ready));
        assert_eq!(r.value, 0);
        assert_eq!(r.timeout_ms, 0);

        let y = PollOutcome::yield_now();
        assert_eq!(y.status_enum(), Some(PollStatus::Yield));

        let w = PollOutcome::wait(EVT_NET_RX | EVT_TIMER, 250);
        assert_eq!(w.status_enum(), Some(PollStatus::Wait));
        assert_eq!(w.wait_mask(), EVT_NET_RX | EVT_TIMER);
        assert_eq!(w.timeout_ms, 250);

        let e = PollOutcome::exit(-42);
        assert_eq!(e.status_enum(), Some(PollStatus::Exit));
        assert_eq!(e.value, -42);
        assert_eq!(PollStatus::from_u32(99), None);
    }

    #[test]
    fn dir_and_proc_name_helpers_clamp_len() {
        let mut d = AbiDirEntry::default();
        d.name[..10].copy_from_slice(b"index.html");
        d.name_len = 10;
        assert_eq!(d.name_str(), "index.html");

        d.name_len = 255;
        assert_eq!(d.name_bytes().len(), ABI_DIR_NAME_MAX);

        let mut p = AbiProcInfo::default();
        p.name[..9].copy_from_slice(b"httpd.elf");
        p.name_len = 9;
        assert_eq!(p.name_str(), "httpd.elf");
    }

    #[test]
    fn repr_c_offsets_have_no_hidden_padding() {
        assert_eq!(align_of::<AbiSysInfo>(), 8);
        assert_eq!(offset_of!(AbiSysInfo, uptime_ms), 0);
        assert_eq!(offset_of!(AbiSysInfo, mdu_ops_executed), 24);
        assert_eq!(offset_of!(AbiSysInfo, ram_total_bytes), 32);
        assert_eq!(offset_of!(AbiSysInfo, _reserved), 84);

        assert_eq!(offset_of!(AbiNetStats, mac), 4);
        assert_eq!(offset_of!(AbiNetStats, ip), 12);
        assert_eq!(offset_of!(AbiNetStats, gateway_ip), 16);
        assert_eq!(offset_of!(AbiNetStats, rx_drops), 44);
    }
}
