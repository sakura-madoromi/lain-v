//! Process table, slot manager, app invocation trampoline, and `NaviApiTable` syscalls.

use crate::block;
use crate::loader;
use crate::mmio;
use crate::net;
use core::cell::UnsafeCell;
use core::ptr;
use navi_abi::{
    AbiDirEntry, AbiNetStats, AbiProcInfo, AbiStat, AbiSysInfo, AppArgs, NaviApiTable,
    PollOutcome, PollStatus, ProcState, ABI_DIR_NAME_MAX, ABI_PROC_NAME_MAX, APP_CMD_DROP,
    APP_CMD_INIT, APP_CMD_POLL, APP_FLAG_BACKGROUND, ERR_BADF, ERR_EOF, ERR_INVAL, ERR_NOENT,
    ERR_NO_SLOTS, ERR_OK, ERR_SRCH, EVT_CHILD_EXIT, EVT_NET_RX, EVT_TIMER, EVT_UART_RX,
    NAVI_ABI_VERSION, WRITE_APPEND, WRITE_CREATE, WRITE_TRUNCATE,
};
use navi_fs::{NodeKind, PathBuf};

pub const MAX_PROCS: usize = mmio::SLOT_COUNT;
const MAX_CWD_LEN: usize = 128;
const MAX_REDIRECT_LEN: usize = 128;

#[derive(Clone, Copy)]
pub struct ProcSlot {
    pub pid: u32,
    pub ppid: u32,
    pub state: ProcState,
    pub is_background: bool,
    pub wait_mask: u32,
    pub wake_deadline_ms: u64, // 0 means no timer deadline
    pub pending_events: u32,
    pub exit_code: i32,
    pub exit_hint: Option<i32>,
    pub mem_base: usize,
    pub mem_size: usize,
    pub entry_addr: usize,
    pub app_stack_top: usize,
    pub polls: u32,
    pub name: [u8; ABI_PROC_NAME_MAX],
    pub name_len: u8,
    pub cwd: [u8; MAX_CWD_LEN],
    pub cwd_len: u8,
    pub redirect_path: [u8; MAX_REDIRECT_LEN],
    pub redirect_len: u8,
    pub redirect_active: bool,
}

impl ProcSlot {
    const fn empty() -> Self {
        Self {
            pid: 0,
            ppid: 0,
            state: ProcState::Free,
            is_background: false,
            wait_mask: 0,
            wake_deadline_ms: 0,
            pending_events: 0,
            exit_code: 0,
            exit_hint: None,
            mem_base: 0,
            mem_size: 0,
            entry_addr: 0,
            app_stack_top: 0,
            polls: 0,
            name: [0u8; ABI_PROC_NAME_MAX],
            name_len: 0,
            cwd: [0u8; MAX_CWD_LEN],
            cwd_len: 0,
            redirect_path: [0u8; MAX_REDIRECT_LEN],
            redirect_len: 0,
            redirect_active: false,
        }
    }

    pub fn name_str(&self) -> &str {
        let n = (self.name_len as usize).min(ABI_PROC_NAME_MAX);
        core::str::from_utf8(&self.name[..n]).unwrap_or("")
    }
}

struct ProcManager {
    slots: [ProcSlot; MAX_PROCS],
    next_pid: u32,
    current_pid: u32,
    fg_pid: u32,
    prev_fg_pid: u32,
}

impl ProcManager {
    const fn new() -> Self {
        Self {
            slots: [ProcSlot::empty(); MAX_PROCS],
            next_pid: 1,
            current_pid: 0,
            fg_pid: 0,
            prev_fg_pid: 0,
        }
    }
}

struct ProcCell(UnsafeCell<ProcManager>);
unsafe impl Sync for ProcCell {}

static PROCS: ProcCell = ProcCell(UnsafeCell::new(ProcManager::new()));

#[inline]
fn pm() -> &'static mut ProcManager {
    unsafe { &mut *PROCS.0.get() }
}

pub fn slot_base(idx: usize) -> usize {
    mmio::APP_REGION_BASE + idx * mmio::SLOT_SIZE
}

pub fn slot_stack_top(idx: usize) -> usize {
    slot_base(idx) + mmio::SLOT_SIZE
}

pub fn current_pid() -> u32 {
    pm().current_pid
}

pub fn fg_pid() -> u32 {
    pm().fg_pid
}

#[inline(never)]
fn is_live_state(s: ProcState) -> bool {
    let t = core::hint::black_box(s as u32);
    if t == ProcState::Free as u32 {
        return false;
    }
    if t == ProcState::Exited as u32 {
        return false;
    }
    true
}

pub fn active_count() -> u32 {
    let m = pm();
    let mut c = 0u32;
    for s in &m.slots {
        if is_live_state(s.state) {
            c += 1;
        }
    }
    c
}

pub fn has_background_active() -> bool {
    let m = pm();
    for s in &m.slots {
        if s.is_background && is_live_state(s.state) {
            return true;
        }
    }
    false
}

pub fn app_ram_used_bytes() -> u32 {
    let m = pm();
    let mut used = 0usize;
    for s in &m.slots {
        if is_live_state(s.state) {
            used += mmio::SLOT_SIZE;
        }
    }
    used as u32
}

pub fn snapshot_slot(idx: usize) -> Option<ProcSlot> {
    let m = pm();
    if idx >= MAX_PROCS || m.slots[idx].state == ProcState::Free {
        return None;
    }
    Some(m.slots[idx])
}

fn find_slot_by_pid(pid: u32) -> Option<usize> {
    let m = pm();
    for i in 0..MAX_PROCS {
        if m.slots[i].state != ProcState::Free && m.slots[i].pid == pid {
            return Some(i);
        }
    }
    None
}

fn extract_basename(path: &str) -> &str {
    let bytes = path.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'/' {
            start = i + 1;
        }
        i += 1;
    }
    &path[start..]
}

fn resolve_for_cwd(cwd: &str, raw: &str, out: &mut PathBuf) -> Result<(), i32> {
    if raw.is_empty() {
        return Err(ERR_INVAL);
    }
    let resolved = if raw.starts_with('/') {
        navi_fs::resolve_path_to_buf("/", raw)
    } else {
        navi_fs::resolve_path_to_buf(cwd, raw)
    }
    .map_err(block::errno_from_fs)?;
    *out = resolved;
    Ok(())
}

fn current_cwd_copy(buf: &mut [u8; MAX_CWD_LEN]) -> usize {
    let pid = current_pid();
    if pid == 0 {
        buf[0] = b'/';
        return 1;
    }
    if let Some(idx) = find_slot_by_pid(pid) {
        let s = &pm().slots[idx];
        let n = (s.cwd_len as usize).min(MAX_CWD_LEN);
        if n == 0 {
            buf[0] = b'/';
            1
        } else {
            buf[..n].copy_from_slice(&s.cwd[..n]);
            n
        }
    } else {
        buf[0] = b'/';
        1
    }
}

fn invoke_app(
    entry: usize,
    cmd: u32,
    arg0: usize,
    arg1: usize,
    out: *mut PollOutcome,
    app_sp: usize,
    pid: u32,
) -> i32 {
    let m = pm();
    let prev = m.current_pid;
    m.current_pid = pid;
    #[cfg(target_arch = "riscv32")]
    let res = unsafe { crate::boot::navios_app_call(entry, cmd, arg0, arg1, out, app_sp) };
    #[cfg(not(target_arch = "riscv32"))]
    let res = {
        let _ = (entry, cmd, arg0, arg1, out, app_sp);
        ERR_INVAL
    };
    pm().current_pid = prev;
    res
}

fn wake_parent_child_exit(ppid: u32) {
    if ppid == 0 {
        return;
    }
    if let Some(pidx) = find_slot_by_pid(ppid) {
        let p = &mut pm().slots[pidx];
        if p.state == ProcState::Waiting && (p.wait_mask & EVT_CHILD_EXIT) != 0 {
            p.pending_events |= EVT_CHILD_EXIT;
            p.state = ProcState::Ready;
        }
    }
}

fn cleanup_finished_proc(idx: usize, exit_code: i32, run_drop: bool, reap_immediately: bool) {
    let (pid, ppid, entry, app_sp, redirect_active) = {
        let s = &pm().slots[idx];
        (s.pid, s.ppid, s.entry_addr, s.app_stack_top, s.redirect_active)
    };

    if run_drop {
        let _ = invoke_app(entry, APP_CMD_DROP, 0, 0, ptr::null_mut(), app_sp, pid);
    }

    net::tcp_close_by_owner(pid);
    if redirect_active {
        block::flush();
    }

    // Reap any zombie children left by this process.
    {
        let m = pm();
        for c in &mut m.slots {
            if c.ppid == pid && c.state == ProcState::Exited {
                *c = ProcSlot::empty();
            }
        }
    }

    let m = pm();
    if m.fg_pid == pid {
        m.fg_pid = m.prev_fg_pid;
        m.prev_fg_pid = 0;
    }

    if reap_immediately {
        m.slots[idx] = ProcSlot::empty();
    } else {
        let s = &mut m.slots[idx];
        s.state = ProcState::Exited;
        s.exit_code = exit_code;
        s.wait_mask = 0;
        s.wake_deadline_ms = 0;
        s.pending_events = 0;
        wake_parent_child_exit(ppid);
    }
}

/// Spawn a PIE ELF app from `raw_path` (resolved relative to `cwd`).
/// Returns assigned `pid` or error message/errno.
pub fn spawn(
    ppid: u32,
    raw_path: &str,
    cwd: &str,
    args: &str,
    background: bool,
    redirect: Option<(&str, bool)>,
) -> Result<u32, i32> {
    if !block::is_mounted() {
        return Err(navi_abi::ERR_IO);
    }

    let mut path_buf = PathBuf::new();
    resolve_for_cwd(cwd, raw_path, &mut path_buf)?;
    let abs_path = path_buf.as_str();

    // Optional redirect path resolution + truncation for `>`.
    let mut redir_buf = PathBuf::new();
    let mut redir_len = 0usize;
    if let Some((rpath, append)) = redirect {
        resolve_for_cwd(cwd, rpath, &mut redir_buf)?;
        let rstr = redir_buf.as_str();
        if rstr.len() > MAX_REDIRECT_LEN {
            return Err(ERR_INVAL);
        }
        if !append {
            let res = block::with_fs(|fs| {
                match fs.stat(rstr) {
                    Ok(st) if st.kind == NodeKind::Dir => Err(navi_fs::FsError::IsADirectory),
                    Ok(_) => fs.truncate(rstr, 0),
                    Err(navi_fs::FsError::NotFound) => fs.create_file(rstr).map(|_| ()),
                    Err(e) => Err(e),
                }
            });
            res.map_err(block::errno_from_fs)?;
        } else {
            let res = block::with_fs(|fs| match fs.stat(rstr) {
                Ok(st) if st.kind == NodeKind::Dir => Err(navi_fs::FsError::IsADirectory),
                Ok(_) => Ok(()),
                Err(navi_fs::FsError::NotFound) => fs.create_file(rstr).map(|_| ()),
                Err(e) => Err(e),
            });
            res.map_err(block::errno_from_fs)?;
        }
        redir_len = rstr.len();
    }

    // Reserve a free slot.
    let slot_idx = {
        let m = pm();
        let mut found = None;
        for i in 0..MAX_PROCS {
            if m.slots[i].state == ProcState::Free {
                found = Some(i);
                break;
            }
        }
        found.ok_or(ERR_NO_SLOTS)?
    };

    let mem_base = slot_base(slot_idx);
    let app_sp = slot_stack_top(slot_idx);

    let img = loader::load_elf(abs_path, mem_base, mmio::APP_MEM_LIMIT).map_err(|e| {
        crate::kprintln!("run: {}: {}", abs_path, e.as_str());
        e.to_errno()
    })?;

    let pid = {
        let m = pm();
        let p = m.next_pid;
        m.next_pid = m.next_pid.wrapping_add(1).max(1);
        let s = &mut m.slots[slot_idx];
        *s = ProcSlot::empty();
        s.pid = p;
        s.ppid = ppid;
        s.state = ProcState::Ready;
        s.is_background = background;
        s.mem_base = img.mem_base;
        s.mem_size = img.mem_size;
        s.entry_addr = img.entry_addr;
        s.app_stack_top = app_sp;

        let base = extract_basename(abs_path).as_bytes();
        let nlen = base.len().min(ABI_PROC_NAME_MAX);
        s.name[..nlen].copy_from_slice(&base[..nlen]);
        s.name_len = nlen as u8;

        let clen = cwd.len().min(MAX_CWD_LEN);
        s.cwd[..clen].copy_from_slice(&cwd.as_bytes()[..clen]);
        s.cwd_len = clen as u8;

        if redir_len > 0 {
            s.redirect_path[..redir_len].copy_from_slice(redir_buf.as_str().as_bytes());
            s.redirect_len = redir_len as u8;
            s.redirect_active = true;
        }
        p
    };

    let args_bytes = args.as_bytes();
    let cwd_bytes = cwd.as_bytes();
    let app_args = AppArgs {
        struct_size: AppArgs::STRUCT_SIZE,
        pid,
        ppid,
        stdout_fd: 0,
        stdin_fd: 0,
        flags: if background { APP_FLAG_BACKGROUND } else { 0 },
        args_ptr: if args_bytes.is_empty() {
            ptr::null()
        } else {
            args_bytes.as_ptr()
        },
        args_len: args_bytes.len(),
        cwd_ptr: if cwd_bytes.is_empty() {
            ptr::null()
        } else {
            cwd_bytes.as_ptr()
        },
        cwd_len: cwd_bytes.len(),
    };

    let init_rc = invoke_app(
        img.entry_addr,
        APP_CMD_INIT,
        &API_TABLE as *const NaviApiTable as usize,
        &app_args as *const AppArgs as usize,
        ptr::null_mut(),
        app_sp,
        pid,
    );

    if init_rc < 0 {
        net::tcp_close_by_owner(pid);
        pm().slots[slot_idx] = ProcSlot::empty();
        return Err(init_rc);
    }

    if !background {
        let m = pm();
        if ppid == 0 {
            m.prev_fg_pid = 0;
            m.fg_pid = pid;
        } else if ppid == m.fg_pid {
            m.prev_fg_pid = m.fg_pid;
            m.fg_pid = pid;
        }
    }

    Ok(pid)
}

/// Kill process `pid`, invoking `APP_CMD_DROP`, reclaiming sockets, and freeing/marking slot.
pub fn kill(pid: u32, caller_is_shell: bool) -> i32 {
    if pid == 0 {
        return navi_abi::ERR_PERM;
    }
    let Some(idx) = find_slot_by_pid(pid) else {
        return ERR_SRCH;
    };
    let (state, ppid) = {
        let s = &pm().slots[idx];
        (s.state, s.ppid)
    };
    if state == ProcState::Exited {
        if caller_is_shell || ppid == 0 {
            pm().slots[idx] = ProcSlot::empty();
            return ERR_OK;
        }
        return ERR_SRCH;
    }
    let reap = caller_is_shell || ppid == 0;
    cleanup_finished_proc(idx, -9, true, reap);
    ERR_OK
}

/// Reap exited process `pid` if it has finished.
pub fn try_wait(pid: u32, exit_code_out: *mut i32) -> i32 {
    let Some(idx) = find_slot_by_pid(pid) else {
        return ERR_SRCH;
    };
    let s = &pm().slots[idx];
    if s.state == ProcState::Exited {
        if !exit_code_out.is_null() {
            unsafe {
                *exit_code_out = s.exit_code;
            }
        }
        pm().slots[idx] = ProcSlot::empty();
        1
    } else {
        0
    }
}

/// Reap any exited background process spawned by shell (`ppid == 0`).
/// Returns `(pid, exit_code, name_buf, name_len)` if one was reaped.
pub fn reap_bg_exit() -> Option<(u32, i32, [u8; ABI_PROC_NAME_MAX], u8)> {
    let m = pm();
    for i in 0..MAX_PROCS {
        let s = &m.slots[i];
        if s.state == ProcState::Exited && s.ppid == 0 && s.is_background {
            let info = (s.pid, s.exit_code, s.name, s.name_len);
            m.slots[i] = ProcSlot::empty();
            return Some(info);
        }
    }
    None
}

/// Poll all runnable/woken app slots once cooperatively.
/// Returns `true` if any app still wants to be polled immediately (`Ready`/`Yield`).
pub fn poll_all(hw_events: u32, now_ms: u64) -> bool {
    let mut any_runnable = false;

    for i in 0..MAX_PROCS {
        let (state, pid, wait_mask, deadline, pending, entry, app_sp, is_fg) = {
            let s = &mut pm().slots[i];
            if !is_live_state(s.state) {
                continue;
            }
            let fg = s.pid == pm().fg_pid;
            (
                s.state,
                s.pid,
                s.wait_mask,
                s.wake_deadline_ms,
                s.pending_events,
                s.entry_addr,
                s.app_stack_top,
                fg,
            )
        };

        let mut fired = pending;
        if state == ProcState::Waiting {
            if (wait_mask & EVT_UART_RX) != 0 && is_fg && (hw_events & mmio::EVT_HW_UART_RX) != 0 {
                fired |= EVT_UART_RX;
            }
            if (wait_mask & EVT_NET_RX) != 0
                && ((hw_events & mmio::EVT_HW_NET_RX) != 0 || net::owner_has_pending_event(pid))
            {
                fired |= EVT_NET_RX;
            }
            if (wait_mask & EVT_TIMER) != 0 && deadline != 0 && !mmio::u64_lt(now_ms, deadline) {
                fired |= EVT_TIMER;
            }
            // Also wake if an explicit non-0 timeout elapsed even if EVT_TIMER bit wasn't set.
            if deadline != 0 && !mmio::u64_lt(now_ms, deadline) {
                fired |= EVT_TIMER;
            }
            if fired == 0 {
                continue;
            }
        } else {
            if is_fg && (hw_events & mmio::EVT_HW_UART_RX) != 0 {
                fired |= EVT_UART_RX;
            }
            if net::owner_has_pending_event(pid) || (hw_events & mmio::EVT_HW_NET_RX) != 0 {
                fired |= EVT_NET_RX;
            }
        }

        {
            let s = &mut pm().slots[i];
            s.state = ProcState::Running;
            s.pending_events = 0;
            s.polls = s.polls.wrapping_add(1);
        }

        let mut outcome = PollOutcome::yield_now();
        let rc = invoke_app(
            entry,
            APP_CMD_POLL,
            fired as usize,
            now_ms as u32 as usize,
            &mut outcome as *mut PollOutcome,
            app_sp,
            pid,
        );

        if rc < 0 {
            cleanup_finished_proc(i, rc, true, false);
            continue;
        }

        match outcome.status_enum() {
            Some(PollStatus::Ready) | Some(PollStatus::Yield) => {
                let s = &mut pm().slots[i];
                s.state = ProcState::Ready;
                s.wait_mask = 0;
                s.wake_deadline_ms = 0;
                any_runnable = true;
            }
            Some(PollStatus::Wait) => {
                let mask = outcome.wait_mask();
                let timeout = outcome.timeout_ms;
                let s = &mut pm().slots[i];
                s.state = ProcState::Waiting;
                s.wait_mask = mask;
                s.wake_deadline_ms = if timeout > 0 {
                    mmio::u64_sat_add(now_ms, timeout as u64)
                } else {
                    0
                };
            }
            Some(PollStatus::Exit) => {
                let code = outcome.value;
                cleanup_finished_proc(i, code, true, false);
            }
            None => {
                cleanup_finished_proc(i, ERR_INVAL, true, false);
            }
        }
    }

    any_runnable
}

/// Compute combined hardware event wait mask and earliest timer deadline across all waiting apps.
#[inline(never)]
pub fn wait_requirements() -> (u32, Option<u64>) {
    let m = pm();
    let mut mask = 0u32;
    let mut earliest: Option<u64> = None;

    for s in &m.slots {
        if s.state != ProcState::Waiting {
            continue;
        }
        if (s.wait_mask & EVT_UART_RX) != 0 && s.pid == m.fg_pid {
            mask |= mmio::EVT_HW_UART_RX;
        }
        if (s.wait_mask & EVT_NET_RX) != 0 {
            mask |= mmio::EVT_HW_NET_RX;
        }
        if s.wake_deadline_ms != 0 {
            earliest = Some(match earliest {
                Some(prev) => mmio::u64_min(prev, s.wake_deadline_ms),
                None => s.wake_deadline_ms,
            });
        }
    }

    (mask, earliest)
}

#[inline(never)]
pub fn any_ready() -> bool {
    let m = pm();
    for s in &m.slots {
        if s.state == ProcState::Ready {
            return true;
        }
    }
    false
}

/// Return `true` if any foreground or background app currently owns an active TCP event.
#[inline(never)]
pub fn any_net_pending() -> bool {
    let m = pm();
    for s in &m.slots {
        if is_live_state(s.state)
            && (s.wait_mask & EVT_NET_RX) != 0
            && net::owner_has_pending_event(s.pid)
        {
            return true;
        }
    }
    false
}

// =============================================================================
// `NaviApiTable` (All 24 `extern "C"` Syscall Implementations)
// =============================================================================

unsafe fn slice_from_raw<'a>(ptr: *const u8, len: usize) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(core::slice::from_raw_parts(ptr, len))
}

unsafe fn slice_mut_from_raw<'a>(ptr: *mut u8, len: usize) -> Option<&'a mut [u8]> {
    if len == 0 {
        return Some(&mut []);
    }
    if ptr.is_null() {
        return None;
    }
    Some(core::slice::from_raw_parts_mut(ptr, len))
}

extern "C" fn sys_write_stdout(ptr: *const u8, len: usize) -> i32 {
    let Some(bytes) = (unsafe { slice_from_raw(ptr, len) }) else {
        return ERR_INVAL;
    };
    if bytes.is_empty() {
        return 0;
    }

    let pid = current_pid();
    if pid != 0 {
        if let Some(idx) = find_slot_by_pid(pid) {
            let s = &pm().slots[idx];
            if s.redirect_active {
                let mut rpath_buf = [0u8; MAX_REDIRECT_LEN];
                let rlen = (s.redirect_len as usize).min(MAX_REDIRECT_LEN);
                rpath_buf[..rlen].copy_from_slice(&s.redirect_path[..rlen]);
                let Ok(rpath) = core::str::from_utf8(&rpath_buf[..rlen]) else {
                    return ERR_INVAL;
                };
                let res = block::with_fs(|fs| {
                    let st = fs.stat(rpath)?;
                    fs.write_at_inode(st.inode, st.size, bytes)
                });
                return match res {
                    Ok(n) => n as i32,
                    Err(e) => block::errno_from_fs(e),
                };
            }
        }
    }

    mmio::uart_write_bytes(bytes);
    bytes.len() as i32
}

extern "C" fn sys_read_stdin(buf: *mut u8, cap: usize) -> i32 {
    let Some(out) = (unsafe { slice_mut_from_raw(buf, cap) }) else {
        return ERR_INVAL;
    };
    if out.is_empty() {
        return 0;
    }
    let pid = current_pid();
    if pid == 0 || pid != fg_pid() {
        return ERR_EOF;
    }

    let mut read = 0usize;
    while read < out.len() {
        match mmio::uart_try_getc() {
            Some(b) => {
                out[read] = b;
                read += 1;
            }
            None => break,
        }
    }
    if read == 0 && mmio::uart_rx_eof() {
        return ERR_EOF;
    }
    read as i32
}

extern "C" fn sys_get_pid() -> u32 {
    current_pid()
}

extern "C" fn sys_spawn(
    path_ptr: *const u8,
    path_len: usize,
    args_ptr: *const u8,
    args_len: usize,
    background: u32,
) -> i32 {
    let Some(pbytes) = (unsafe { slice_from_raw(path_ptr, path_len) }) else {
        return ERR_INVAL;
    };
    let Some(abytes) = (unsafe { slice_from_raw(args_ptr, args_len) }) else {
        return ERR_INVAL;
    };
    let Ok(path_str) = core::str::from_utf8(pbytes) else {
        return ERR_INVAL;
    };
    let Ok(args_str) = core::str::from_utf8(abytes) else {
        return ERR_INVAL;
    };
    let mut cwd_buf = [0u8; MAX_CWD_LEN];
    let cwd_len = current_cwd_copy(&mut cwd_buf);
    let cwd_str = core::str::from_utf8(&cwd_buf[..cwd_len]).unwrap_or("/");
    match spawn(current_pid(), path_str, cwd_str, args_str, background != 0, None) {
        Ok(pid) => pid as i32,
        Err(e) => e,
    }
}

extern "C" fn sys_kill(pid: u32) -> i32 {
    kill(pid, false)
}

extern "C" fn sys_exit_hint(code: i32) {
    let pid = current_pid();
    if let Some(idx) = find_slot_by_pid(pid) {
        pm().slots[idx].exit_hint = Some(code);
    }
}

extern "C" fn sys_try_wait(pid: u32, exit_code_out: *mut i32) -> i32 {
    try_wait(pid, exit_code_out)
}

extern "C" fn sys_proc_info(index: u32, out: *mut AbiProcInfo) -> i32 {
    if out.is_null() {
        return ERR_INVAL;
    }
    let m = pm();
    let mut seen = 0u32;
    for s in &m.slots {
        if s.state == ProcState::Free {
            continue;
        }
        if seen == index {
            unsafe {
                *out = AbiProcInfo {
                    pid: s.pid,
                    ppid: s.ppid,
                    state: s.state as u32,
                    wait_mask: s.wait_mask,
                    exit_code: s.exit_code,
                    mem_base: s.mem_base as u32,
                    mem_size: s.mem_size as u32,
                    polls: s.polls,
                    name_len: s.name_len,
                    is_background: if s.is_background { 1 } else { 0 },
                    _pad: 0,
                    name: s.name,
                };
            }
            return 1;
        }
        seen += 1;
    }
    0
}

extern "C" fn sys_now_ms() -> u64 {
    mmio::timer_now_ms()
}

fn resolve_syscall_path(path_ptr: *const u8, path_len: usize, out: &mut PathBuf) -> Result<(), i32> {
    let Some(bytes) = (unsafe { slice_from_raw(path_ptr, path_len) }) else {
        return Err(ERR_INVAL);
    };
    let Ok(s) = core::str::from_utf8(bytes) else {
        return Err(ERR_INVAL);
    };
    let mut cwd_buf = [0u8; MAX_CWD_LEN];
    let cwd_len = current_cwd_copy(&mut cwd_buf);
    let cwd_str = core::str::from_utf8(&cwd_buf[..cwd_len]).unwrap_or("/");
    resolve_for_cwd(cwd_str, s, out)
}

extern "C" fn sys_fs_read(
    path_ptr: *const u8,
    path_len: usize,
    offset: u32,
    buf: *mut u8,
    cap: usize,
) -> i32 {
    let Some(out) = (unsafe { slice_mut_from_raw(buf, cap) }) else {
        return ERR_INVAL;
    };
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_syscall_path(path_ptr, path_len, &mut pbuf) {
        return e;
    }
    match block::with_fs(|fs| fs.read_at(pbuf.as_str(), offset, out)) {
        Ok(n) => n as i32,
        Err(e) => block::errno_from_fs(e),
    }
}

extern "C" fn sys_fs_write(
    path_ptr: *const u8,
    path_len: usize,
    offset: u32,
    data: *const u8,
    len: usize,
    flags: u32,
) -> i32 {
    let Some(bytes) = (unsafe { slice_from_raw(data, len) }) else {
        return ERR_INVAL;
    };
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_syscall_path(path_ptr, path_len, &mut pbuf) {
        return e;
    }
    let path = pbuf.as_str();
    let res = block::with_fs(|fs| {
        let ino = match fs.stat(path) {
            Ok(st) => {
                if st.kind == NodeKind::Dir {
                    return Err(navi_fs::FsError::IsADirectory);
                }
                if (flags & WRITE_TRUNCATE) != 0 {
                    fs.truncate_inode(st.inode, 0)?;
                }
                st.inode
            }
            Err(navi_fs::FsError::NotFound) => {
                if (flags & WRITE_CREATE) != 0 {
                    fs.create_file(path)?
                } else {
                    return Err(navi_fs::FsError::NotFound);
                }
            }
            Err(e) => return Err(e),
        };
        let write_off = if (flags & WRITE_APPEND) != 0 {
            fs.stat_inode(ino)?.size
        } else {
            offset
        };
        if bytes.is_empty() {
            Ok(0)
        } else {
            fs.write_at_inode(ino, write_off, bytes)
        }
    });
    match res {
        Ok(n) => n as i32,
        Err(e) => block::errno_from_fs(e),
    }
}

extern "C" fn sys_fs_stat(path_ptr: *const u8, path_len: usize, out: *mut AbiStat) -> i32 {
    if out.is_null() {
        return ERR_INVAL;
    }
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_syscall_path(path_ptr, path_len, &mut pbuf) {
        return e;
    }
    match block::with_fs(|fs| fs.stat(pbuf.as_str())) {
        Ok(st) => {
            unsafe {
                *out = AbiStat {
                    inode: st.inode,
                    size: st.size,
                    kind: st.kind as u8,
                    flags: st.flags,
                    _pad: 0,
                    ctime: st.ctime,
                    mtime: st.mtime,
                };
            }
            ERR_OK
        }
        Err(e) => block::errno_from_fs(e),
    }
}

extern "C" fn sys_fs_mkdir(path_ptr: *const u8, path_len: usize) -> i32 {
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_syscall_path(path_ptr, path_len, &mut pbuf) {
        return e;
    }
    match block::with_fs(|fs| fs.mkdir(pbuf.as_str()).map(|_| ())) {
        Ok(()) => ERR_OK,
        Err(e) => block::errno_from_fs(e),
    }
}

extern "C" fn sys_fs_remove(path_ptr: *const u8, path_len: usize) -> i32 {
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_syscall_path(path_ptr, path_len, &mut pbuf) {
        return e;
    }
    match block::with_fs(|fs| fs.remove(pbuf.as_str())) {
        Ok(()) => ERR_OK,
        Err(e) => block::errno_from_fs(e),
    }
}

extern "C" fn sys_fs_readdir(
    path_ptr: *const u8,
    path_len: usize,
    index: u32,
    out: *mut AbiDirEntry,
) -> i32 {
    if out.is_null() {
        return ERR_INVAL;
    }
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_syscall_path(path_ptr, path_len, &mut pbuf) {
        return e;
    }
    let res = block::with_fs(|fs| {
        let Some(ent) = fs.read_dir_at(pbuf.as_str(), index)? else {
            return Ok(None);
        };
        let size = fs.stat_inode(ent.inode).map(|st| st.size).unwrap_or(0);
        Ok(Some((ent, size)))
    });
    match res {
        Ok(Some((ent, size))) => {
            let mut abi = AbiDirEntry::default();
            abi.inode = ent.inode;
            abi.size = size;
            abi.kind = ent.kind as u8;
            let nlen = (ent.name_len as usize).min(ABI_DIR_NAME_MAX).min(ent.name.len());
            abi.name[..nlen].copy_from_slice(&ent.name[..nlen]);
            abi.name_len = nlen as u8;
            unsafe {
                *out = abi;
            }
            1
        }
        Ok(None) => 0,
        Err(e) => block::errno_from_fs(e),
    }
}

extern "C" fn sys_net_rx_frame(buf: *mut u8, cap: usize) -> i32 {
    let Some(out) = (unsafe { slice_mut_from_raw(buf, cap) }) else {
        return ERR_INVAL;
    };
    net::raw_rx_frame(out)
}

extern "C" fn sys_net_tx_frame(data: *const u8, len: usize) -> i32 {
    let Some(bytes) = (unsafe { slice_from_raw(data, len) }) else {
        return ERR_INVAL;
    };
    net::raw_tx_frame(bytes)
}

extern "C" fn sys_net_tcp_listen(port: u16) -> i32 {
    net::tcp_listen(current_pid(), port)
}

extern "C" fn sys_net_tcp_accept(listener: i32) -> i32 {
    net::tcp_accept(current_pid(), listener)
}

extern "C" fn sys_net_tcp_recv(conn: i32, buf: *mut u8, cap: usize) -> i32 {
    let Some(out) = (unsafe { slice_mut_from_raw(buf, cap) }) else {
        return ERR_INVAL;
    };
    net::tcp_recv(current_pid(), conn, out)
}

extern "C" fn sys_net_tcp_send(conn: i32, data: *const u8, len: usize) -> i32 {
    let Some(bytes) = (unsafe { slice_from_raw(data, len) }) else {
        return ERR_INVAL;
    };
    net::tcp_send(current_pid(), conn, bytes)
}

extern "C" fn sys_net_tcp_close(handle: i32) -> i32 {
    net::tcp_close(current_pid(), handle)
}

extern "C" fn sys_net_stats(out: *mut AbiNetStats) -> i32 {
    if out.is_null() {
        return ERR_INVAL;
    }
    unsafe {
        *out = net::stats();
    }
    ERR_OK
}

extern "C" fn sys_sys_info(out: *mut AbiSysInfo) -> i32 {
    if out.is_null() {
        return ERR_INVAL;
    }
    let fs_st = block::stats();
    let (fs_total_blocks, fs_used_blocks, fs_total_inodes, fs_used_inodes) = match fs_st {
        Some(s) => (s.data_sectors, s.used_blocks, s.total_inodes, s.used_inodes),
        None => (0, 0, 0, 0),
    };
    let ram_used = (mmio::KERNEL_RAM_BYTES as u32).saturating_add(app_ram_used_bytes());
    let info = AbiSysInfo {
        uptime_ms: mmio::sys_uptime_ms(),
        cycles: mmio::sys_cycles(),
        windows_executed: mmio::sys_windows(),
        mdu_ops_executed: mmio::sys_mdu_ops(),
        ram_total_bytes: mmio::sys_ram_bytes(),
        ram_used_bytes: ram_used,
        backend_id: mmio::sys_backend_id(),
        shadow_mismatches: mmio::sys_shadow_mismatches(),
        min_margin_q16: mmio::sys_min_margin_q16(),
        wall_ms: mmio::sys_wall_ms(),
        idle_pauses: mmio::sys_idle_pauses(),
        idle_ms: mmio::sys_idle_ms(),
        active_procs: active_count(),
        fs_total_blocks,
        fs_used_blocks,
        fs_total_inodes,
        fs_used_inodes,
        _reserved: 0,
    };
    unsafe {
        *out = info;
    }
    ERR_OK
}

pub static API_TABLE: NaviApiTable = NaviApiTable {
    abi_version: NAVI_ABI_VERSION,
    struct_size: NaviApiTable::STRUCT_SIZE,
    write_stdout: sys_write_stdout,
    read_stdin: sys_read_stdin,
    get_pid: sys_get_pid,
    spawn: sys_spawn,
    kill: sys_kill,
    exit_hint: sys_exit_hint,
    try_wait: sys_try_wait,
    proc_info: sys_proc_info,
    now_ms: sys_now_ms,
    fs_read: sys_fs_read,
    fs_write: sys_fs_write,
    fs_stat: sys_fs_stat,
    fs_mkdir: sys_fs_mkdir,
    fs_remove: sys_fs_remove,
    fs_readdir: sys_fs_readdir,
    net_rx_frame: sys_net_rx_frame,
    net_tx_frame: sys_net_tx_frame,
    net_tcp_listen: sys_net_tcp_listen,
    net_tcp_accept: sys_net_tcp_accept,
    net_tcp_recv: sys_net_tcp_recv,
    net_tcp_send: sys_net_tcp_send,
    net_tcp_close: sys_net_tcp_close,
    net_stats: sys_net_stats,
    sys_info: sys_sys_info,
};

#[allow(dead_code)]
pub fn error_name(errno: i32) -> &'static str {
    match errno {
        ERR_OK => "OK",
        ERR_NOENT => "No such file or directory",
        ERR_SRCH => "No such process",
        ERR_EOF => "EOF",
        ERR_BADF => "Bad handle",
        ERR_INVAL => "Invalid argument",
        ERR_NO_SLOTS => "No free slots",
        navi_abi::ERR_NOMEM => "Out of memory",
        navi_abi::ERR_ABI_MISMATCH => "ABI mismatch",
        navi_abi::ERR_ISDIR => "Is a directory",
        navi_abi::ERR_NOTDIR => "Not a directory",
        navi_abi::ERR_EXIST => "Already exists",
        navi_abi::ERR_NOTEMPTY => "Directory not empty",
        navi_abi::ERR_NOSPC => "No space left",
        navi_abi::ERR_ROFS => "Read-only filesystem",
        _ => "I/O error",
    }
}
