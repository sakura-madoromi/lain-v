//! Process identity, arguments, lifecycle, spawning, and cooperative scheduling.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

use navi_abi::{AbiProcInfo, EVT_CHILD_EXIT};

use crate::runtime;

/// Current process ID (from kernel `get_pid`).
#[inline]
pub fn id() -> u32 {
    if let Some(api) = runtime::try_api() {
        (api.get_pid)()
    } else {
        runtime::meta_pid()
    }
}

/// Parent process ID captured from `AppArgs` at init.
#[inline]
pub fn ppid() -> u32 {
    runtime::meta_ppid()
}

/// Whether this process was launched in the background (`APP_FLAG_BACKGROUND`).
#[inline]
pub fn is_background() -> bool {
    runtime::meta_is_background()
}

/// Raw UTF-8 command-line argument string passed to this process.
#[inline]
pub fn args() -> &'static str {
    runtime::meta_args()
}

/// Current working directory passed to this process at startup (defaults to `"/"`).
#[inline]
pub fn cwd() -> &'static str {
    runtime::meta_cwd()
}

/// Zero-allocation iterator over whitespace-delimited command-line tokens (with simple `"..."` quoting).
pub struct ArgsIter<'a> {
    rest: &'a str,
}

impl<'a> ArgsIter<'a> {
    #[inline]
    pub const fn new(input: &'a str) -> Self {
        Self { rest: input }
    }
}

impl<'a> Iterator for ArgsIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let s = self.rest.trim_start_matches(|c: char| c.is_ascii_whitespace());
        if s.is_empty() {
            self.rest = "";
            return None;
        }
        let bytes = s.as_bytes();
        if bytes[0] == b'"' {
            let after_open = &s[1..];
            if let Some(end) = after_open.find('"') {
                let tok = &after_open[..end];
                self.rest = &after_open[end + 1..];
                return Some(tok);
            }
            self.rest = "";
            return Some(after_open);
        }
        match s.find(|c: char| c.is_ascii_whitespace()) {
            Some(pos) => {
                let tok = &s[..pos];
                self.rest = &s[pos..];
                Some(tok)
            }
            None => {
                self.rest = "";
                Some(s)
            }
        }
    }
}

/// Iterate over parsed tokens of [`args()`].
#[inline]
pub fn args_iter() -> ArgsIter<'static> {
    ArgsIter::new(args())
}

/// Spawn a child ELF process from filesystem `path` with raw command-line `args`.
///
/// Returns `Ok(child_pid)` on success or `Err(errno)` on failure.
#[inline]
pub fn spawn(path: &str, args: &str, background: bool) -> Result<u32, i32> {
    let api = runtime::api();
    let rc = (api.spawn)(
        path.as_ptr(),
        path.len(),
        args.as_ptr(),
        args.len(),
        u32::from(background),
    );
    if rc < 0 {
        Err(rc)
    } else {
        Ok(rc as u32)
    }
}

/// Request termination of process `pid`.
#[inline]
pub fn kill(pid: u32) -> Result<(), i32> {
    let api = runtime::api();
    let rc = (api.kill)(pid);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(())
    }
}

/// Signal early process exit with `code`.
///
/// Records the exit code in the app runtime and notifies the kernel via `exit_hint`.
/// On the current poll's return (or next await/yield), `_start` cleanly drops the app
/// and returns `PollOutcome::exit(code)`.
#[inline]
pub fn exit(code: i32) {
    runtime::signal_early_exit(code);
}

/// Future returned by [`exit_now`].
pub struct ExitNowFuture {
    code: i32,
}

impl Future for ExitNowFuture {
    type Output = i32;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        runtime::signal_early_exit(self.code);
        Poll::Pending
    }
}

/// Cooperatively exit immediately from anywhere inside an `async fn`.
///
/// `_start` intercepts the early-exit flag on this poll, drops the root Future,
/// and returns `PollOutcome::exit(code)` to the kernel.
#[inline]
pub fn exit_now(code: i32) -> ExitNowFuture {
    ExitNowFuture { code }
}

/// Future returned by [`yield_now`].
pub struct YieldNowFuture {
    yielded: bool,
}

impl Future for YieldNowFuture {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            runtime::request_yield();
            Poll::Pending
        }
    }
}

/// Voluntarily yield the CPU for one scheduler turn (`PollStatus::Yield`).
#[inline]
pub fn yield_now() -> YieldNowFuture {
    YieldNowFuture { yielded: false }
}

/// Non-blocking check whether child `pid` has exited.
///
/// Returns `Ok(Some(exit_code))` if exited and reaped, `Ok(None)` if still running,
/// or `Err(errno)` if `pid` is unknown.
#[inline]
pub fn try_wait(pid: u32) -> Result<Option<i32>, i32> {
    let api = runtime::api();
    let mut exit_code: i32 = 0;
    let rc = (api.try_wait)(pid, &mut exit_code);
    if rc < 0 {
        Err(rc)
    } else if rc == 0 {
        Ok(None)
    } else {
        Ok(Some(exit_code))
    }
}

/// Future returned by [`wait`].
pub struct WaitChildFuture {
    pid: u32,
}

impl Future for WaitChildFuture {
    type Output = Result<i32, i32>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        match try_wait(self.pid) {
            Ok(Some(code)) => Poll::Ready(Ok(code)),
            Ok(None) => {
                runtime::request_wait(EVT_CHILD_EXIT, 0);
                Poll::Pending
            }
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Asynchronously wait until child process `pid` exits, suspending on `EVT_CHILD_EXIT`.
#[inline]
pub fn wait(pid: u32) -> WaitChildFuture {
    WaitChildFuture { pid }
}

/// Read the `index`-th entry in the kernel process table (`0, 1, 2, ...`).
///
/// Returns `Ok(Some(info))` if populated, `Ok(None)` when `index` is past the end.
#[inline]
pub fn info(index: u32) -> Result<Option<AbiProcInfo>, i32> {
    let api = runtime::api();
    let mut out = AbiProcInfo::default();
    let rc = (api.proc_info)(index, &mut out);
    if rc < 0 {
        Err(rc)
    } else if rc == 0 {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}
