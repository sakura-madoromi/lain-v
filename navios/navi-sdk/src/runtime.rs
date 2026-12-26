//! Self-contained single-task cooperative async runtime (zero heap, zero atomics).
//!
//! Designed strictly for single-core RV32IM (no `A` atomic instructions):
//! all process-local state lives inside the app's own `.bss` and is only accessed
//! while the kernel is actively polling this app inside `_start`.

use core::cell::UnsafeCell;
use core::future::Future;
use core::mem::{align_of, size_of, MaybeUninit};
use core::pin::Pin;
use core::ptr;
use core::task::{Context, Poll, Waker};

use navi_abi::{
    AppArgs, NaviApiTable, PollOutcome, APP_CMD_DROP, APP_CMD_INIT, APP_CMD_POLL,
    APP_FLAG_BACKGROUND, ERR_ABI_MISMATCH, ERR_INVAL, ERR_OK, NAVI_ABI_VERSION,
};

const MAX_ARGS_BYTES: usize = 256;
const MAX_CWD_BYTES: usize = 128;

/// Cooperative single-threaded cell (no atomic instructions required on RV32IM).
pub(crate) struct AppCell<T>(UnsafeCell<T>);

// SAFETY: Each NAVI app instance runs cooperatively on a single RV32IM hart
// with non-preemptive polling; there is no concurrent multi-thread access.
unsafe impl<T> Sync for AppCell<T> {}

impl<T> AppCell<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    #[inline]
    pub fn get(&self) -> *mut T {
        self.0.get()
    }
}

#[derive(Copy, Clone)]
struct AppMeta {
    pid: u32,
    ppid: u32,
    stdout_fd: u32,
    stdin_fd: u32,
    flags: u32,
    args_len: usize,
    args_buf: [u8; MAX_ARGS_BYTES],
    cwd_len: usize,
    cwd_buf: [u8; MAX_CWD_BYTES],
}

impl AppMeta {
    /// All-zero initializer so `APP_META` resides in `.bss` instead of inflating `.data`.
    const fn empty() -> Self {
        Self {
            pid: 0,
            ppid: 0,
            stdout_fd: 0,
            stdin_fd: 0,
            flags: 0,
            args_len: 0,
            args_buf: [0u8; MAX_ARGS_BYTES],
            cwd_len: 0,
            cwd_buf: [0u8; MAX_CWD_BYTES],
        }
    }
}

/// Trim `len` back if it lands in the middle of a UTF-8 multi-byte continuation sequence.
#[inline]
fn floor_utf8_boundary(bytes: &[u8], mut len: usize) -> usize {
    if len >= bytes.len() {
        return bytes.len();
    }
    while len > 0 && (bytes[len] & 0xC0) == 0x80 {
        len -= 1;
    }
    len
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum WaitHint {
    None,
    Yield,
    Wait { mask: u32, timeout_ms: u32 },
}

#[derive(Copy, Clone)]
struct PollState {
    fired_events: u32,
    poll_now_ms: u32,
    wait_hint: WaitHint,
    early_exit: Option<i32>,
}

impl PollState {
    const fn new() -> Self {
        Self {
            fired_events: 0,
            poll_now_ms: 0,
            wait_hint: WaitHint::None,
            early_exit: None,
        }
    }
}

static API_TABLE: AppCell<Option<NaviApiTable>> = AppCell::new(None);
static APP_META: AppCell<AppMeta> = AppCell::new(AppMeta::empty());
static POLL_STATE: AppCell<PollState> = AppCell::new(PollState::new());

/// Return types accepted by `#[navi_sdk::main]` functions.
pub trait Termination {
    fn into_exit_code(self) -> i32;
}

impl Termination for () {
    #[inline]
    fn into_exit_code(self) -> i32 {
        0
    }
}

impl Termination for i32 {
    #[inline]
    fn into_exit_code(self) -> i32 {
        self
    }
}

impl Termination for Result<(), i32> {
    #[inline]
    fn into_exit_code(self) -> i32 {
        match self {
            Ok(()) => 0,
            Err(code) => code,
        }
    }
}

impl Termination for Result<i32, i32> {
    #[inline]
    fn into_exit_code(self) -> i32 {
        match self {
            Ok(code) => code,
            Err(code) => code,
        }
    }
}

/// Access the validated kernel API table (panics if called before `APP_CMD_INIT`).
#[inline]
pub fn api() -> &'static NaviApiTable {
    unsafe { (*API_TABLE.get()).as_ref().expect("navi-sdk not initialized") }
}

/// Access the validated kernel API table if initialized.
#[inline]
pub fn try_api() -> Option<&'static NaviApiTable> {
    unsafe { (*API_TABLE.get()).as_ref() }
}

/// Events reported as fired on the current `APP_CMD_POLL` invocation.
#[inline]
pub fn fired_events() -> u32 {
    unsafe { (*POLL_STATE.get()).fired_events }
}

/// Low 32-bit uptime timestamp passed to the current `APP_CMD_POLL` invocation.
#[inline]
pub fn poll_now_ms() -> u32 {
    unsafe { (*POLL_STATE.get()).poll_now_ms }
}

/// Request immediate cooperative reschedule (`PollStatus::Yield`) if the root future returns `Pending`.
///
/// Takes precedence over `Wait` hints recorded during the same poll cycle.
#[inline]
pub fn request_yield() {
    unsafe {
        (*POLL_STATE.get()).wait_hint = WaitHint::Yield;
    }
}

/// Request blocking until any bit in `event_mask` fires or `timeout_ms` elapses (`0` = no timer).
///
/// Multiple calls within one poll cycle (e.g. via `select2`) are merged: event masks are ORed
/// and the shortest nonzero timeout is preserved.
#[inline]
pub fn request_wait(event_mask: u32, timeout_ms: u32) {
    unsafe {
        let state = &mut *POLL_STATE.get();
        state.wait_hint = match state.wait_hint {
            WaitHint::Yield => WaitHint::Yield,
            WaitHint::None => WaitHint::Wait {
                mask: event_mask,
                timeout_ms,
            },
            WaitHint::Wait {
                mask: prev_mask,
                timeout_ms: prev_to,
            } => {
                let merged_to = match (prev_to, timeout_ms) {
                    (0, t) | (t, 0) => t,
                    (a, b) => a.min(b),
                };
                WaitHint::Wait {
                    mask: prev_mask | event_mask,
                    timeout_ms: merged_to,
                }
            }
        };
    }
}

/// Mark the app as exiting with `code` and notify the kernel via `exit_hint`.
#[inline]
pub fn signal_early_exit(code: i32) {
    unsafe {
        (*POLL_STATE.get()).early_exit = Some(code);
    }
    if let Some(table) = try_api() {
        (table.exit_hint)(code);
    }
}

#[inline]
pub(crate) fn meta_pid() -> u32 {
    unsafe { (*APP_META.get()).pid }
}

#[inline]
pub(crate) fn meta_ppid() -> u32 {
    unsafe { (*APP_META.get()).ppid }
}

#[inline]
pub(crate) fn meta_is_background() -> bool {
    unsafe { ((*APP_META.get()).flags & APP_FLAG_BACKGROUND) != 0 }
}

#[inline]
pub(crate) fn meta_args() -> &'static str {
    unsafe {
        let meta = &*APP_META.get();
        let bytes = &meta.args_buf[..meta.args_len];
        core::str::from_utf8(bytes).unwrap_or("")
    }
}

#[inline]
pub(crate) fn meta_cwd() -> &'static str {
    unsafe {
        let meta = &*APP_META.get();
        if meta.cwd_len == 0 {
            return "/";
        }
        let bytes = &meta.cwd_buf[..meta.cwd_len];
        core::str::from_utf8(bytes).unwrap_or("/")
    }
}

/// Validate ABI handshake and copy `NaviApiTable` + `AppArgs` into `.bss`.
unsafe fn init_runtime(api_ptr: *const NaviApiTable, args_ptr: *const AppArgs) -> i32 {
    if api_ptr.is_null() {
        return ERR_INVAL;
    }

    // Read version & struct_size first before reading the full table to avoid OOB reads.
    let abi_version = ptr::addr_of!((*api_ptr).abi_version).read();
    let struct_size = ptr::addr_of!((*api_ptr).struct_size).read();
    if abi_version != NAVI_ABI_VERSION || struct_size < NaviApiTable::STRUCT_SIZE {
        return ERR_ABI_MISMATCH;
    }

    let table = api_ptr.read();
    *API_TABLE.get() = Some(table);

    let mut meta = AppMeta::empty();
    if !args_ptr.is_null() {
        let args_sz = ptr::addr_of!((*args_ptr).struct_size).read();
        if args_sz < AppArgs::STRUCT_SIZE {
            *API_TABLE.get() = None;
            return ERR_ABI_MISMATCH;
        }
        let args = args_ptr.read();
        meta.pid = args.pid;
        meta.ppid = args.ppid;
        meta.stdout_fd = args.stdout_fd;
        meta.stdin_fd = args.stdin_fd;
        meta.flags = args.flags;

        if !args.args_ptr.is_null() && args.args_len > 0 {
            let raw_slice = core::slice::from_raw_parts(args.args_ptr, args.args_len);
            let n = floor_utf8_boundary(raw_slice, MAX_ARGS_BYTES);
            ptr::copy_nonoverlapping(args.args_ptr, meta.args_buf.as_mut_ptr(), n);
            meta.args_len = n;
        }
        if !args.cwd_ptr.is_null() && args.cwd_len > 0 {
            let raw_slice = core::slice::from_raw_parts(args.cwd_ptr, args.cwd_len);
            let n = floor_utf8_boundary(raw_slice, MAX_CWD_BYTES);
            ptr::copy_nonoverlapping(args.cwd_ptr, meta.cwd_buf.as_mut_ptr(), n);
            meta.cwd_len = n;
        }
    } else {
        meta.pid = (table.get_pid)();
    }

    *APP_META.get() = meta;
    *POLL_STATE.get() = PollState::new();
    ERR_OK
}

unsafe fn reset_runtime() {
    *API_TABLE.get() = None;
    *APP_META.get() = AppMeta::empty();
    *POLL_STATE.get() = PollState::new();
}

#[inline]
unsafe fn begin_poll(fired_events: u32, now_ms: u32) {
    let st = &mut *POLL_STATE.get();
    st.fired_events = fired_events;
    st.poll_now_ms = now_ms;
    st.wait_hint = WaitHint::None;
}

#[inline]
unsafe fn take_poll_outcome_on_pending() -> PollOutcome {
    match (*POLL_STATE.get()).wait_hint {
        WaitHint::None | WaitHint::Yield => PollOutcome::yield_now(),
        WaitHint::Wait { mask, timeout_ms } => PollOutcome::wait(mask, timeout_ms),
    }
}

// =============================================================================
// Static Future Slot & Runners (used by `#[navi_sdk::main]`)
// =============================================================================

#[derive(Copy, Clone, PartialEq, Eq)]
enum AsyncState {
    Empty,
    Running,
    Done(i32),
}

#[repr(C, align(16))]
struct AlignedBuf<const N: usize> {
    bytes: MaybeUninit<[u8; N]>,
}

struct FutureSlot<const N: usize> {
    buf: AlignedBuf<N>,
    poll_fn: Option<unsafe fn(*mut u8, &mut Context<'_>) -> Poll<i32>>,
    drop_fn: Option<unsafe fn(*mut u8)>,
    state: AsyncState,
}

impl<const N: usize> FutureSlot<N> {
    const fn new() -> Self {
        Self {
            buf: AlignedBuf {
                bytes: MaybeUninit::uninit(),
            },
            poll_fn: None,
            drop_fn: None,
            state: AsyncState::Empty,
        }
    }

    #[inline(always)]
    unsafe fn init_with<F, Make>(&mut self, make: Make)
    where
        F: Future + 'static,
        F::Output: Termination,
        Make: FnOnce() -> F,
    {
        const {
            assert!(
                size_of::<F>() <= N,
                "async main() Future exceeds static FutureSlot size; increase with #[navi_sdk::main(future_bytes = ...)]"
            );
            assert!(
                align_of::<F>() <= 16,
                "async main() Future alignment exceeds 16 bytes"
            );
        }

        self.drop_in_place();
        let ptr = self.buf.bytes.as_mut_ptr().cast::<F>();
        ptr.write(make());
        self.poll_fn = Some(poll_erased::<F>);
        self.drop_fn = Some(drop_erased::<F>);
        self.state = AsyncState::Running;
    }

    unsafe fn drop_in_place(&mut self) {
        if self.state == AsyncState::Running {
            if let Some(drop_fn) = self.drop_fn.take() {
                self.poll_fn = None;
                let ptr = self.buf.bytes.as_mut_ptr().cast::<u8>();
                drop_fn(ptr);
            }
            self.state = AsyncState::Empty;
        }
    }
}

unsafe fn poll_erased<F>(ptr: *mut u8, cx: &mut Context<'_>) -> Poll<i32>
where
    F: Future,
    F::Output: Termination,
{
    let fut = Pin::new_unchecked(&mut *ptr.cast::<F>());
    match fut.poll(cx) {
        Poll::Ready(out) => Poll::Ready(out.into_exit_code()),
        Poll::Pending => Poll::Pending,
    }
}

unsafe fn drop_erased<F>(ptr: *mut u8) {
    ptr::drop_in_place(ptr.cast::<F>());
}

/// Static cooperative async application runner placed in `.bss` by `#[navi_sdk::main]`.
pub struct AsyncAppRunner<const N: usize> {
    slot: AppCell<FutureSlot<N>>,
}

impl<const N: usize> AsyncAppRunner<N> {
    pub const fn new() -> Self {
        Self {
            slot: AppCell::new(FutureSlot::new()),
        }
    }

    /// Dispatch a `_start(cmd, arg0, arg1, out)` invocation from the NAVI kernel.
    ///
    /// # Safety
    /// Must follow the NAVI ABI contract (`arg0`/`arg1`/`out` valid for `cmd`) and be called
    /// non-reentrantly on a single thread.
    #[inline]
    pub unsafe fn dispatch<F, Make>(
        &self,
        cmd: u32,
        arg0: usize,
        arg1: usize,
        out: *mut PollOutcome,
        make: Make,
    ) -> i32
    where
        F: Future + 'static,
        F::Output: Termination,
        Make: FnOnce() -> F,
    {
        let slot = &mut *self.slot.get();
        match cmd {
            APP_CMD_INIT => {
                slot.drop_in_place();
                let rc = init_runtime(arg0 as *const NaviApiTable, arg1 as *const AppArgs);
                if rc < 0 {
                    return rc;
                }
                slot.init_with(make);
                ERR_OK
            }
            APP_CMD_POLL => {
                if out.is_null() {
                    return ERR_INVAL;
                }
                begin_poll(arg0 as u32, arg1 as u32);

                match slot.state {
                    AsyncState::Empty => return ERR_INVAL,
                    AsyncState::Done(code) => {
                        out.write(PollOutcome::exit(code));
                        return ERR_OK;
                    }
                    AsyncState::Running => {}
                }

                if let Some(code) = (*POLL_STATE.get()).early_exit {
                    slot.drop_in_place();
                    slot.state = AsyncState::Done(code);
                    out.write(PollOutcome::exit(code));
                    return ERR_OK;
                }

                let poll_fn = match slot.poll_fn {
                    Some(f) => f,
                    None => return ERR_INVAL,
                };
                let mut cx = Context::from_waker(Waker::noop());
                let res = poll_fn(slot.buf.bytes.as_mut_ptr().cast::<u8>(), &mut cx);

                if let Some(code) = (*POLL_STATE.get()).early_exit {
                    slot.drop_in_place();
                    slot.state = AsyncState::Done(code);
                    out.write(PollOutcome::exit(code));
                    return ERR_OK;
                }

                match res {
                    Poll::Ready(code) => {
                        slot.drop_in_place();
                        slot.state = AsyncState::Done(code);
                        out.write(PollOutcome::exit(code));
                    }
                    Poll::Pending => {
                        out.write(take_poll_outcome_on_pending());
                    }
                }
                ERR_OK
            }
            APP_CMD_DROP => {
                slot.drop_in_place();
                slot.state = AsyncState::Empty;
                reset_runtime();
                ERR_OK
            }
            _ => ERR_INVAL,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum SyncState {
    Empty,
    Ready,
    Done(i32),
}

/// Static synchronous application runner placed in `.bss` by `#[navi_sdk::main]` for `fn main()`.
pub struct SyncAppRunner {
    state: AppCell<SyncState>,
}

impl SyncAppRunner {
    pub const fn new() -> Self {
        Self {
            state: AppCell::new(SyncState::Empty),
        }
    }

    /// Dispatch `_start` for a synchronous `fn main()`. Runs user `main` on the first `APP_CMD_POLL`.
    ///
    /// # Safety
    /// Must follow the NAVI ABI contract and be called non-reentrantly.
    #[inline]
    pub unsafe fn dispatch<R, F>(
        &self,
        cmd: u32,
        arg0: usize,
        arg1: usize,
        out: *mut PollOutcome,
        main_fn: F,
    ) -> i32
    where
        R: Termination,
        F: FnOnce() -> R,
    {
        let st = &mut *self.state.get();
        match cmd {
            APP_CMD_INIT => {
                let rc = init_runtime(arg0 as *const NaviApiTable, arg1 as *const AppArgs);
                if rc < 0 {
                    return rc;
                }
                *st = SyncState::Ready;
                ERR_OK
            }
            APP_CMD_POLL => {
                if out.is_null() {
                    return ERR_INVAL;
                }
                begin_poll(arg0 as u32, arg1 as u32);
                match *st {
                    SyncState::Empty => return ERR_INVAL,
                    SyncState::Done(code) => {
                        out.write(PollOutcome::exit(code));
                    }
                    SyncState::Ready => {
                        let ret_code = main_fn().into_exit_code();
                        let code = (*POLL_STATE.get()).early_exit.unwrap_or(ret_code);
                        *st = SyncState::Done(code);
                        out.write(PollOutcome::exit(code));
                    }
                }
                ERR_OK
            }
            APP_CMD_DROP => {
                *st = SyncState::Empty;
                reset_runtime();
                ERR_OK
            }
            _ => ERR_INVAL,
        }
    }
}
