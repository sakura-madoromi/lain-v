//! Interactive async UART Shell with line editing, redirection (`>`, `>>`),
//! background execution (`&`), filesystem commands, process control, and Lain-V diagnostics.

use crate::block;
use crate::boot;
use crate::fmt::{self, BufWriter};
use crate::mmio;
use crate::net;
use crate::proc;
use core::cell::UnsafeCell;
use core::fmt::Write as _;
use core::ptr::{read_volatile, write_volatile};
use navi_abi::ProcState;
use navi_fs::{DirEntry, NodeKind, PathBuf};

const LINE_BUF_CAP: usize = 256;
const MAX_CWD_LEN: usize = 128;
const MAX_TOKENS: usize = 24;
const PROMPT_PREFIX: &str = "navi:";
const PROMPT_SUFFIX: &str = "$ ";

#[derive(Clone, Copy)]
enum RedirectMode {
    None,
    Truncate,
    Append,
}

struct OutputSink {
    mode: RedirectMode,
    path: PathBuf,
    error: bool,
}

impl OutputSink {
    fn uart() -> Self {
        Self {
            mode: RedirectMode::None,
            path: PathBuf::new(),
            error: false,
        }
    }

    fn file(path: PathBuf, append: bool) -> Result<Self, navi_fs::FsError> {
        let mode = if append {
            RedirectMode::Append
        } else {
            RedirectMode::Truncate
        };
        block::with_fs(|fs| match fs.stat(path.as_str()) {
            Ok(st) if st.kind == NodeKind::Dir => Err(navi_fs::FsError::IsADirectory),
            Ok(st) => {
                if !append {
                    fs.truncate_inode(st.inode, 0)?;
                }
                Ok(())
            }
            Err(navi_fs::FsError::NotFound) => fs.create_file(path.as_str()).map(|_| ()),
            Err(e) => Err(e),
        })?;
        Ok(Self {
            mode,
            path,
            error: false,
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        if bytes.is_empty() || self.error {
            return;
        }
        match self.mode {
            RedirectMode::None => mmio::uart_write_bytes(bytes),
            RedirectMode::Truncate | RedirectMode::Append => {
                let res = block::with_fs(|fs| {
                    let st = fs.stat(self.path.as_str())?;
                    fs.write_at_inode(st.inode, st.size, bytes)
                });
                if let Err(e) = res {
                    crate::kprintln!("redirect: {}: {}", self.path.as_str(), block::fs_err_str(e));
                    self.error = true;
                }
            }
        }
    }

    fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    fn finish(self) {
        if !matches!(self.mode, RedirectMode::None) {
            block::flush();
        }
    }
}

impl core::fmt::Write for OutputSink {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        OutputSink::write_str(self, s);
        Ok(())
    }
}

struct ShellState {
    line: [u8; LINE_BUF_CAP],
    line_len: usize,
    cwd: [u8; MAX_CWD_LEN],
    cwd_len: usize,
    waiting_fg_pid: u32,
    prompt_visible: bool,
    stdin_eof: bool,
    shutdown_code: Option<i32>,
    last_was_cr: bool,
}

impl ShellState {
    const fn new() -> Self {
        Self {
            line: [0u8; LINE_BUF_CAP],
            line_len: 0,
            cwd: [0u8; MAX_CWD_LEN],
            cwd_len: 0,
            waiting_fg_pid: 0,
            prompt_visible: false,
            stdin_eof: false,
            shutdown_code: None,
            last_was_cr: false,
        }
    }

    fn cwd_str(&self) -> &str {
        if self.cwd_len == 0 {
            "/"
        } else {
            core::str::from_utf8(&self.cwd[..self.cwd_len]).unwrap_or("/")
        }
    }

    fn set_cwd(&mut self, path: &str) {
        let bytes = path.as_bytes();
        let n = bytes.len().min(MAX_CWD_LEN);
        self.cwd[..n].copy_from_slice(&bytes[..n]);
        self.cwd_len = n;
    }
}

struct ShellCell(UnsafeCell<ShellState>);
unsafe impl Sync for ShellCell {}

static SHELL: ShellCell = ShellCell(UnsafeCell::new(ShellState::new()));

#[inline]
fn sh() -> &'static mut ShellState {
    unsafe { &mut *SHELL.0.get() }
}

pub fn init() {
    sh().set_cwd("/");
    print_prompt();
}

pub fn stdin_eof() -> bool {
    sh().stdin_eof
}

pub fn take_shutdown_code() -> Option<i32> {
    sh().shutdown_code.take()
}

pub fn is_eof_idle() -> bool {
    let s = sh();
    s.stdin_eof && s.waiting_fg_pid == 0 && proc::fg_pid() == 0 && !proc::has_background_active()
}

fn print_prompt() {
    let s = sh();
    if s.stdin_eof || s.shutdown_code.is_some() || s.waiting_fg_pid != 0 {
        return;
    }
    mmio::uart_write_str(PROMPT_PREFIX);
    mmio::uart_write_str(s.cwd_str());
    mmio::uart_write_str(PROMPT_SUFFIX);
    s.prompt_visible = true;
}

/// Consume UART RX bytes when shell owns stdin (no foreground app running).
pub fn poll_input(_hw_events: u32) {
    let s = sh();
    if s.shutdown_code.is_some() || s.waiting_fg_pid != 0 || proc::fg_pid() != 0 {
        return;
    }
    if s.stdin_eof {
        return;
    }

    while let Some(b) = mmio::uart_try_getc() {
        if b == b'\n' && s.last_was_cr {
            s.last_was_cr = false;
            continue;
        }
        s.last_was_cr = b == b'\r';

        if b == b'\r' || b == b'\n' {
            mmio::uart_write_str("\n");
            s.prompt_visible = false;
            let len = s.line_len;
            let mut cmd_copy = [0u8; LINE_BUF_CAP];
            cmd_copy[..len].copy_from_slice(&s.line[..len]);
            s.line_len = 0;

            if let Ok(line_str) = core::str::from_utf8(&cmd_copy[..len]) {
                execute_line(line_str);
            } else {
                crate::kprintln!("shell: invalid UTF-8 input");
            }

            if s.shutdown_code.is_some() || s.waiting_fg_pid != 0 {
                return;
            }
            print_prompt();
        } else if b == 0x08 || b == 0x7F {
            if s.line_len > 0 {
                s.line_len -= 1;
                mmio::uart_write_str("\x08 \x08");
            }
        } else if b == 0x03 {
            // Ctrl-C clears current line.
            mmio::uart_write_str("^C\n");
            s.line_len = 0;
            s.prompt_visible = false;
            print_prompt();
        } else if b >= 0x20 || b == b'\t' {
            if s.line_len < LINE_BUF_CAP {
                s.line[s.line_len] = b;
                s.line_len += 1;
                mmio::uart_putc(b);
            }
        }
    }

    if mmio::uart_rx_eof() {
        // Execute trailing unterminated command if present.
        if s.line_len > 0 {
            let len = s.line_len;
            let mut cmd_copy = [0u8; LINE_BUF_CAP];
            cmd_copy[..len].copy_from_slice(&s.line[..len]);
            s.line_len = 0;
            if let Ok(line_str) = core::str::from_utf8(&cmd_copy[..len]) {
                execute_line(line_str);
            }
        }
        s.stdin_eof = true;
    }
}

/// Reap exited foreground/background processes and redraw prompt when foreground finishes.
pub fn post_poll() {
    while let Some((pid, code, name, nlen)) = proc::reap_bg_exit() {
        let len = (nlen as usize).min(name.len());
        let nstr = core::str::from_utf8(&name[..len]).unwrap_or("");
        crate::kprintln!("[bg] pid={} ({}) exited (code={})", pid, nstr, code);
    }

    let s = sh();
    if s.waiting_fg_pid != 0 {
        let mut code = 0i32;
        let rc = proc::try_wait(s.waiting_fg_pid, &mut code as *mut i32);
        if rc == 1 {
            s.waiting_fg_pid = 0;
            if code != 0 {
                crate::kprintln!("[exit {}]", code);
            }
            print_prompt();
        } else if rc < 0 {
            s.waiting_fg_pid = 0;
            print_prompt();
        }
    }
}

// --- Command Line Tokenizer (supports quotes, `>`, `>>`, trailing `&`) ---

struct ParsedCmd {
    tokens: [(usize, usize); MAX_TOKENS],
    token_buf: [u8; LINE_BUF_CAP],
    token_count: usize,
    background: bool,
    redirect_path: Option<(usize, usize)>,
    redirect_append: bool,
}

impl ParsedCmd {
    fn new() -> Self {
        Self {
            tokens: [(0, 0); MAX_TOKENS],
            token_buf: [0u8; LINE_BUF_CAP],
            token_count: 0,
            background: false,
            redirect_path: None,
            redirect_append: false,
        }
    }

    fn tok(&self, idx: usize) -> &str {
        let (st, end) = self.tokens[idx];
        core::str::from_utf8(&self.token_buf[st..end]).unwrap_or("")
    }

    fn redir_str(&self) -> Option<(&str, bool)> {
        let (st, end) = self.redirect_path?;
        let s = core::str::from_utf8(&self.token_buf[st..end]).unwrap_or("");
        Some((s, self.redirect_append))
    }
}

fn parse_line(input: &str) -> Result<ParsedCmd, &'static str> {
    let bytes = input.as_bytes();
    let mut cmd = ParsedCmd::new();
    let mut out_pos = 0usize;
    let mut i = 0usize;
    let mut pending_redir: Option<bool> = None; // Some(append)

    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'#' {
            break;
        }

        // Handle unquoted operators: `>>`, `>`, `&`
        if bytes[i] == b'>' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                pending_redir = Some(true);
                i += 2;
            } else {
                pending_redir = Some(false);
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'&' {
            cmd.background = true;
            i += 1;
            continue;
        }

        let start = out_pos;
        let mut quote: u8 = 0;
        while i < bytes.len() {
            let c = bytes[i];
            if quote != 0 {
                if c == quote {
                    quote = 0;
                    i += 1;
                    continue;
                }
                if c == b'\\' && quote == b'"' && i + 1 < bytes.len() {
                    i += 1;
                    if out_pos < LINE_BUF_CAP {
                        cmd.token_buf[out_pos] = bytes[i];
                        out_pos += 1;
                    }
                    i += 1;
                    continue;
                }
                if out_pos < LINE_BUF_CAP {
                    cmd.token_buf[out_pos] = c;
                    out_pos += 1;
                }
                i += 1;
            } else {
                if c == b' ' || c == b'\t' || c == b'>' || c == b'&' {
                    break;
                }
                if c == b'\'' || c == b'"' {
                    quote = c;
                    i += 1;
                    continue;
                }
                if out_pos < LINE_BUF_CAP {
                    cmd.token_buf[out_pos] = c;
                    out_pos += 1;
                }
                i += 1;
            }
        }
        if quote != 0 {
            return Err("unterminated quote");
        }
        let end = out_pos;

        if let Some(append) = pending_redir.take() {
            cmd.redirect_path = Some((start, end));
            cmd.redirect_append = append;
        } else if cmd.token_count < MAX_TOKENS {
            cmd.tokens[cmd.token_count] = (start, end);
            cmd.token_count += 1;
        } else {
            return Err("too many arguments");
        }
    }

    if pending_redir.is_some() {
        return Err("missing redirection path");
    }
    Ok(cmd)
}

fn resolve_shell_path(raw: &str, out: &mut PathBuf) -> Result<(), navi_fs::FsError> {
    let cwd = sh().cwd_str();
    let resolved = if raw.starts_with('/') {
        navi_fs::resolve_path_to_buf("/", raw)?
    } else {
        navi_fs::resolve_path_to_buf(cwd, raw)?
    };
    *out = resolved;
    Ok(())
}

fn open_sink(cmd: &ParsedCmd) -> Option<OutputSink> {
    match cmd.redir_str() {
        None => Some(OutputSink::uart()),
        Some((raw_path, append)) => {
            if !block::is_mounted() {
                crate::kprintln!("redirect: filesystem not mounted");
                return None;
            }
            let mut pbuf = PathBuf::new();
            if let Err(e) = resolve_shell_path(raw_path, &mut pbuf) {
                crate::kprintln!("redirect: {}: {}", raw_path, block::fs_err_str(e));
                return None;
            }
            match OutputSink::file(pbuf, append) {
                Ok(sink) => Some(sink),
                Err(e) => {
                    crate::kprintln!("redirect: {}: {}", raw_path, block::fs_err_str(e));
                    None
                }
            }
        }
    }
}

fn execute_line(raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return;
    }

    let cmd = match parse_line(trimmed) {
        Ok(c) => c,
        Err(msg) => {
            crate::kprintln!("shell: {}", msg);
            return;
        }
    };
    if cmd.token_count == 0 {
        return;
    }

    let name = cmd.tok(0);

    // Commands that manage their own redirection or have no stdout sink.
    match name {
        "cd" => return cmd_cd(&cmd),
        "touch" => return cmd_touch(&cmd),
        "mkdir" => return cmd_mkdir(&cmd),
        "rm" => return cmd_rm(&cmd),
        "kill" => return cmd_kill(&cmd),
        "run" => return cmd_run(&cmd),
        "clear" => {
            mmio::uart_write_str("\x1b[2J\x1b[H");
            return;
        }
        "shutdown" => return cmd_shutdown(&cmd),
        _ => {}
    }

    let Some(mut sink) = open_sink(&cmd) else {
        return;
    };

    match name {
        "help" => cmd_help(&mut sink),
        "uname" => cmd_uname(&mut sink),
        "pwd" => cmd_pwd(&mut sink),
        "echo" => cmd_echo(&cmd, &mut sink),
        "ls" => cmd_ls(&cmd, &mut sink),
        "cat" => cmd_cat(&cmd, &mut sink),
        "ps" => cmd_ps(&mut sink),
        "free" => cmd_free(&mut sink),
        "uptime" => cmd_uptime(&mut sink),
        "fsck" => cmd_fsck(&mut sink),
        "netstat" => cmd_netstat(&mut sink),
        "neural" => cmd_neural(&mut sink),
        "ipc" => cmd_ipc(&mut sink),
        "margin" => cmd_margin(&mut sink),
        "shadow" => cmd_shadow(&mut sink),
        "bench" => cmd_bench(&cmd, &mut sink),
        _ => {
            crate::kprintln!("shell: unknown command '{}' (try 'help')", name);
        }
    }

    sink.finish();
}

// --- Built-in Commands ---

fn cmd_help(out: &mut OutputSink) {
    out.write_str(
        "NAVI OS Shell commands:\n\
         \x20 help                 show this help\n\
         \x20 uname                kernel, platform, RAM, and backend info\n\
         \x20 ls [path]            list directory entries\n\
         \x20 cd [path]            change working directory\n\
         \x20 pwd                  print working directory\n\
         \x20 cat <path>           print file contents\n\
         \x20 echo [text...]       print text (supports > and >>)\n\
         \x20 mkdir <path>         create directory\n\
         \x20 touch <path>         create empty file\n\
         \x20 rm <path>            remove file or empty directory\n\
         \x20 ps                   list processes\n\
         \x20 kill <pid>           terminate process and reclaim sockets\n\
         \x20 run <elf> [args] [&] execute PIE app (supports >, >>, &)\n\
         \x20 free                 memory and NAVI FS usage\n\
         \x20 uptime               uptime, cycles, windows, idle stats\n\
         \x20 fsck                 check NAVI FS consistency\n\
         \x20 netstat              network config and socket counters\n\
         \x20 neural               neural backend telemetry\n\
         \x20 ipc                  instructions per window & throughput\n\
         \x20 margin               minimum neural logit margin\n\
         \x20 shadow               shadow verification mismatch count\n\
         \x20 bench [n]            run in-guest RV32IM microbenchmark\n\
         \x20 clear                clear terminal\n\
         \x20 shutdown [code]      flush disk and halt SoC\n",
    );
}

fn cmd_uname(out: &mut OutputSink) {
    let ram_kib = mmio::sys_ram_bytes() / 1024;
    let fs_tag = if block::is_mounted() { "NAVIFS01" } else { "none" };
    let bid = mmio::sys_backend_id();
    let _ = writeln!(
        out,
        "NAVI OS 0.1.0 Lain-V riscv32im RAM={}KiB FS={} backend={}",
        ram_kib,
        fs_tag,
        mmio::backend_name(bid)
    );
}

fn cmd_pwd(out: &mut OutputSink) {
    out.write_str(sh().cwd_str());
    out.write_str("\n");
}

fn cmd_echo(cmd: &ParsedCmd, out: &mut OutputSink) {
    for i in 1..cmd.token_count {
        if i > 1 {
            out.write_str(" ");
        }
        out.write_str(cmd.tok(i));
    }
    out.write_str("\n");
}

fn cmd_cd(cmd: &ParsedCmd) {
    if !block::is_mounted() {
        crate::kprintln!("cd: filesystem not mounted");
        return;
    }
    let target = if cmd.token_count >= 2 { cmd.tok(1) } else { "/" };
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_shell_path(target, &mut pbuf) {
        crate::kprintln!("cd: {}: {}", target, block::fs_err_str(e));
        return;
    }
    match block::with_fs(|fs| fs.stat(pbuf.as_str())) {
        Ok(st) if st.kind == NodeKind::Dir => sh().set_cwd(pbuf.as_str()),
        Ok(_) => crate::kprintln!("cd: {}: not a directory", pbuf.as_str()),
        Err(e) => crate::kprintln!("cd: {}: {}", pbuf.as_str(), block::fs_err_str(e)),
    }
}

fn cmd_ls(cmd: &ParsedCmd, out: &mut OutputSink) {
    if !block::is_mounted() {
        crate::kprintln!("ls: filesystem not mounted");
        return;
    }
    let target = if cmd.token_count >= 2 {
        cmd.tok(1)
    } else {
        sh().cwd_str()
    };
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_shell_path(target, &mut pbuf) {
        crate::kprintln!("ls: {}: {}", target, block::fs_err_str(e));
        return;
    }

    let path = pbuf.as_str();
    let st = match block::with_fs(|fs| fs.stat(path)) {
        Ok(s) => s,
        Err(e) => {
            crate::kprintln!("ls: {}: {}", path, block::fs_err_str(e));
            return;
        }
    };

    if st.kind == NodeKind::File {
        let _ = writeln!(out, "f {:>8}  {}", st.size, path);
        return;
    }

    let mut idx = 0u32;
    loop {
        let next: Result<Option<(DirEntry, u32)>, navi_fs::FsError> = block::with_fs(|fs| {
            let Some(ent) = fs.read_dir_at(path, idx)? else {
                return Ok(None);
            };
            let size = fs.stat_inode(ent.inode).map(|s| s.size).unwrap_or(0);
            Ok(Some((ent, size)))
        });
        match next {
            Ok(Some((ent, size))) => {
                let kind_ch = if ent.kind == NodeKind::Dir { 'd' } else { 'f' };
                let nlen = (ent.name_len as usize).min(ent.name.len());
                let name = core::str::from_utf8(&ent.name[..nlen]).unwrap_or("?");
                let suffix = if ent.kind == NodeKind::Dir { "/" } else { "" };
                let _ = writeln!(out, "{} {:>8}  {}{}", kind_ch, size, name, suffix);
                idx += 1;
            }
            Ok(None) => break,
            Err(e) => {
                crate::kprintln!("ls: {}: {}", path, block::fs_err_str(e));
                break;
            }
        }
    }
}

fn cmd_cat(cmd: &ParsedCmd, out: &mut OutputSink) {
    if cmd.token_count < 2 {
        crate::kprintln!("usage: cat <path>");
        return;
    }
    if !block::is_mounted() {
        crate::kprintln!("cat: filesystem not mounted");
        return;
    }
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_shell_path(cmd.tok(1), &mut pbuf) {
        crate::kprintln!("cat: {}: {}", cmd.tok(1), block::fs_err_str(e));
        return;
    }
    let path = pbuf.as_str();
    let st = match block::with_fs(|fs| fs.stat(path)) {
        Ok(s) => s,
        Err(e) => {
            crate::kprintln!("cat: {}: {}", path, block::fs_err_str(e));
            return;
        }
    };
    if st.kind == NodeKind::Dir {
        crate::kprintln!("cat: {}: is a directory", path);
        return;
    }

    let mut off = 0u32;
    let mut buf = [0u8; 512];
    loop {
        match block::with_fs(|fs| fs.read_at_inode(st.inode, off, &mut buf)) {
            Ok(0) => break,
            Ok(n) => {
                out.write_bytes(&buf[..n]);
                off = off.saturating_add(n as u32);
            }
            Err(e) => {
                crate::kprintln!("cat: {}: {}", path, block::fs_err_str(e));
                break;
            }
        }
    }
}

fn cmd_mkdir(cmd: &ParsedCmd) {
    if cmd.token_count < 2 {
        crate::kprintln!("usage: mkdir <path>");
        return;
    }
    if !block::is_mounted() {
        crate::kprintln!("mkdir: filesystem not mounted");
        return;
    }
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_shell_path(cmd.tok(1), &mut pbuf) {
        crate::kprintln!("mkdir: {}: {}", cmd.tok(1), block::fs_err_str(e));
        return;
    }
    if let Err(e) = block::with_fs(|fs| fs.mkdir(pbuf.as_str()).map(|_| ())) {
        crate::kprintln!("mkdir: {}: {}", pbuf.as_str(), block::fs_err_str(e));
    } else {
        block::flush();
    }
}

fn cmd_touch(cmd: &ParsedCmd) {
    if cmd.token_count < 2 {
        crate::kprintln!("usage: touch <path>");
        return;
    }
    if !block::is_mounted() {
        crate::kprintln!("touch: filesystem not mounted");
        return;
    }
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_shell_path(cmd.tok(1), &mut pbuf) {
        crate::kprintln!("touch: {}: {}", cmd.tok(1), block::fs_err_str(e));
        return;
    }
    let res = block::with_fs(|fs| match fs.stat(pbuf.as_str()) {
        Ok(_) => fs.set_timestamp(pbuf.as_str(), (mmio::timer_now_ms() / 1000) as u32),
        Err(navi_fs::FsError::NotFound) => fs.create_file(pbuf.as_str()).map(|_| ()),
        Err(e) => Err(e),
    });
    if let Err(e) = res {
        crate::kprintln!("touch: {}: {}", pbuf.as_str(), block::fs_err_str(e));
    } else {
        block::flush();
    }
}

fn cmd_rm(cmd: &ParsedCmd) {
    if cmd.token_count < 2 {
        crate::kprintln!("usage: rm <path>");
        return;
    }
    if !block::is_mounted() {
        crate::kprintln!("rm: filesystem not mounted");
        return;
    }
    let mut pbuf = PathBuf::new();
    if let Err(e) = resolve_shell_path(cmd.tok(1), &mut pbuf) {
        crate::kprintln!("rm: {}: {}", cmd.tok(1), block::fs_err_str(e));
        return;
    }
    if let Err(e) = block::with_fs(|fs| fs.remove(pbuf.as_str())) {
        crate::kprintln!("rm: {}: {}", pbuf.as_str(), block::fs_err_str(e));
    } else {
        block::flush();
    }
}

fn cmd_ps(out: &mut OutputSink) {
    out.write_str("PID  PPID  STATE    MODE  POLLS    MEM_B  WAIT    NAME\n");
    let kused = boot::kernel_image_end();
    let _ = writeln!(
        out,
        "{:<4} {:<5} {:<8} {:<5} {:<6} {:>7}  0x{:04x}  {}",
        0, 0, "Running", "kern", 0, kused, 0, "navi-shell"
    );
    for idx in 0..proc::MAX_PROCS {
        let Some(p) = proc::snapshot_slot(idx) else {
            continue;
        };
        let state = match p.state {
            ProcState::Free => "Free",
            ProcState::Ready => "Ready",
            ProcState::Running => "Running",
            ProcState::Waiting => "Waiting",
            ProcState::Exited => "Exited",
        };
        let mode = if p.is_background { "bg" } else { "fg" };
        let _ = writeln!(
            out,
            "{:<4} {:<5} {:<8} {:<5} {:<6} {:>7}  0x{:04x}  {}",
            p.pid, p.ppid, state, mode, p.polls, p.mem_size, p.wait_mask, p.name_str()
        );
    }
}

fn cmd_kill(cmd: &ParsedCmd) {
    if cmd.token_count < 2 {
        crate::kprintln!("usage: kill <pid>");
        return;
    }
    let Some(pid) = fmt::parse_u32(cmd.tok(1)) else {
        crate::kprintln!("kill: invalid pid '{}'", cmd.tok(1));
        return;
    };
    let rc = proc::kill(pid, true);
    if rc == 0 {
        crate::kprintln!("killed pid={}", pid);
    } else {
        crate::kprintln!("kill: pid {}: {}", pid, proc::error_name(rc));
    }
}

fn cmd_run(cmd: &ParsedCmd) {
    if cmd.token_count < 2 {
        crate::kprintln!("usage: run <elf_path> [args...] [&]");
        return;
    }
    let elf_path = cmd.tok(1);

    // Join remaining args with single spaces into a fixed buffer.
    let mut arg_buf = [0u8; LINE_BUF_CAP];
    let mut arg_len = 0usize;
    for i in 2..cmd.token_count {
        if i > 2 && arg_len < LINE_BUF_CAP {
            arg_buf[arg_len] = b' ';
            arg_len += 1;
        }
        let b = cmd.tok(i).as_bytes();
        let take = b.len().min(LINE_BUF_CAP.saturating_sub(arg_len));
        arg_buf[arg_len..arg_len + take].copy_from_slice(&b[..take]);
        arg_len += take;
    }
    let args_str = core::str::from_utf8(&arg_buf[..arg_len]).unwrap_or("");
    let cwd = sh().cwd_str();

    match proc::spawn(0, elf_path, cwd, args_str, cmd.background, cmd.redir_str()) {
        Ok(pid) => {
            if cmd.background {
                crate::kprintln!("[bg] pid={}", pid);
            } else {
                sh().waiting_fg_pid = pid;
            }
        }
        Err(rc) => {
            crate::kprintln!("run: failed ({}: {})", rc, proc::error_name(rc));
        }
    }
}

fn cmd_free(out: &mut OutputSink) {
    let ram_total = mmio::sys_ram_bytes();
    let kern_img = boot::kernel_image_end() as u32;
    let kern_reserved = mmio::KERNEL_RAM_BYTES as u32;
    let apps_used = proc::app_ram_used_bytes();
    let total_used = kern_reserved.saturating_add(apps_used);
    let ram_free = ram_total.saturating_sub(total_used);
    let _ = writeln!(
        out,
        "RAM: total={} B ({} KiB), kernel_reserved={} B (image={} B), app_slots_used={} B, free={} B ({} KiB)",
        ram_total,
        ram_total / 1024,
        kern_reserved,
        kern_img,
        apps_used,
        ram_free,
        ram_free / 1024
    );
    let _ = writeln!(
        out,
        "Slots: {}/{} active ({} KiB each)",
        proc::active_count(),
        proc::MAX_PROCS,
        mmio::SLOT_SIZE / 1024
    );

    if let Some(fs) = block::stats() {
        let _ = writeln!(
            out,
            "FS (NAVIFS01): blocks={}/{} ({} free), inodes={}/{} ({} free), bytes={}/{}",
            fs.used_blocks,
            fs.data_sectors,
            fs.free_blocks,
            fs.used_inodes,
            fs.total_inodes,
            fs.free_inodes,
            fs.used_bytes,
            fs.total_bytes
        );
    } else {
        out.write_str("FS: not mounted\n");
    }
}

fn cmd_uptime(out: &mut OutputSink) {
    let up = mmio::sys_uptime_ms();
    let cyc = mmio::sys_cycles();
    let win = mmio::sys_windows();
    let mdu = mmio::sys_mdu_ops();
    let wall = mmio::sys_wall_ms();
    let pauses = mmio::sys_idle_pauses();
    let idle = mmio::sys_idle_ms();
    let _ = writeln!(
        out,
        "uptime_ms={} cycles={} windows={} mdu_ops={} wall_ms={} idle_pauses={} idle_ms={}",
        up, cyc, win, mdu, wall, pauses, idle
    );
}

fn cmd_fsck(out: &mut OutputSink) {
    if !block::is_mounted() {
        crate::kprintln!("fsck: filesystem not mounted");
        return;
    }
    match block::run_fsck() {
        Ok(rep) => {
            let status = if rep.is_clean() { "CLEAN" } else { "ERRORS" };
            let _ = writeln!(
                out,
                "fsck: {} (files={} dirs={} live_inodes={} claimed_blocks={} dup={} oor={} leaked_blk={} unmarked_blk={} orphan={})",
                status,
                rep.live_files,
                rep.live_dirs,
                rep.live_inodes,
                rep.claimed_blocks,
                rep.duplicate_blocks,
                rep.out_of_range_blocks,
                rep.leaked_blocks,
                rep.unmarked_blocks,
                rep.orphan_inodes
            );
        }
        Err(e) => crate::kprintln!("fsck: {}", block::fs_err_str(e)),
    }
}

fn cmd_netstat(out: &mut OutputSink) {
    let st = net::stats();
    let (arp, icmp, udp, tcp) = net::protocol_counters();
    let _ = writeln!(
        out,
        "link={} mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x} ip={}.{}.{}.{} gw={}.{}.{}.{}",
        if st.link_up != 0 { "UP" } else { "DOWN" },
        st.mac[0],
        st.mac[1],
        st.mac[2],
        st.mac[3],
        st.mac[4],
        st.mac[5],
        st.ip[0],
        st.ip[1],
        st.ip[2],
        st.ip[3],
        st.gateway_ip[0],
        st.gateway_ip[1],
        st.gateway_ip[2],
        st.gateway_ip[3],
    );
    let _ = writeln!(
        out,
        "rx_pkts={} rx_bytes={} tx_pkts={} tx_bytes={} drops={} listeners={} conns={}",
        st.rx_packets,
        st.rx_bytes,
        st.tx_packets,
        st.tx_bytes,
        st.rx_drops,
        st.tcp_listeners,
        st.tcp_active_conns
    );
    let _ = writeln!(out, "arp={} icmp={} udp={} tcp_syn={}", arp, icmp, udp, tcp);
}

// --- 5 Lain-V Hardware Diagnostic Commands ---

fn cmd_neural(out: &mut OutputSink) {
    let bid = mmio::sys_backend_id();
    let mdu = mmio::sys_mdu_ops();
    let cyc = mmio::sys_cycles();
    let win = mmio::sys_windows();
    let ram = mmio::sys_ram_bytes();
    let pauses = mmio::sys_idle_pauses();
    let idle = mmio::sys_idle_ms();
    let _ = writeln!(
        out,
        "backend={} (id={}) mdu_ops={} cycles={} windows={} ram_bytes={} idle_pauses={} idle_ms={}",
        mmio::backend_name(bid),
        bid,
        mdu,
        cyc,
        win,
        ram,
        pauses,
        idle
    );
}

fn fmt_ratio_2(num: u64, den: u64, buf: &mut [u8; 32]) -> &str {
    let mut w = BufWriter::new(buf);
    if den == 0 {
        w.push_str("0.00");
    } else {
        let whole = num / den;
        let frac = ((num % den) * 100) / den;
        w.push_u64(whole);
        w.push_str(".");
        if frac < 10 {
            w.push_str("0");
        }
        w.push_u64(frac);
    }
    let len = w.len();
    core::str::from_utf8(&buf[..len]).unwrap_or("0.00")
}

fn cmd_ipc(out: &mut OutputSink) {
    let cyc = mmio::sys_cycles();
    let win = mmio::sys_windows();
    let up = mmio::sys_uptime_ms();
    let wall = mmio::sys_wall_ms() as u64;
    let denom_ms = if wall > 0 { wall } else { up };
    let ips = if denom_ms > 0 {
        (cyc.saturating_mul(1000)) / denom_ms
    } else {
        0
    };
    let mut ratio_buf = [0u8; 32];
    let ratio = fmt_ratio_2(cyc, win, &mut ratio_buf);
    let _ = writeln!(
        out,
        "ipc={} cycles={} windows={} uptime_ms={} wall_ms={} inst_per_s={}",
        ratio, cyc, win, up, wall, ips
    );
}

fn cmd_margin(out: &mut OutputSink) {
    let raw = mmio::sys_min_margin_q16();
    if raw == 0x7FFF_FFFF {
        let bid = mmio::sys_backend_id();
        let _ = writeln!(
            out,
            "min_margin: N/A ({} backend, raw=0x7fffffff)",
            mmio::backend_name(bid)
        );
        return;
    }
    let sign = if raw < 0 { "-" } else { "+" };
    let abs = raw.unsigned_abs();
    let whole = abs >> 16;
    let frac = (((abs & 0xFFFF) as u64) * 1000 + 32768) >> 16;
    let (w_adj, f_adj) = if frac >= 1000 {
        (whole + 1, frac - 1000)
    } else {
        (whole, frac)
    };
    let _ = writeln!(
        out,
        "min_margin={}{}.{:03} (raw_q16=0x{:08x})",
        sign, w_adj, f_adj, raw as u32
    );
}

fn cmd_shadow(out: &mut OutputSink) {
    let bid = mmio::sys_backend_id();
    let mm = mmio::sys_shadow_mismatches();
    let status = if mm == 0 { "PASS" } else { "MISMATCH" };
    let _ = writeln!(
        out,
        "shadow: backend={} mismatches={} status={}",
        mmio::backend_name(bid),
        mm,
        status
    );
}

fn cmd_bench(cmd: &ParsedCmd, out: &mut OutputSink) {
    let iters = if cmd.token_count >= 2 {
        match fmt::parse_u32(cmd.tok(1)) {
            Some(n) if n >= 1 && n <= 100_000 => n,
            _ => {
                crate::kprintln!("bench: iterations must be 1..=100000");
                return;
            }
        }
    } else {
        200
    };

    let mut scratch = [0u32; 16];
    for (i, slot) in scratch.iter_mut().enumerate() {
        *slot = (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
    }

    let c0 = mmio::sys_cycles();
    let w0 = mmio::sys_windows();
    let m0 = mmio::sys_mdu_ops();
    let t0 = mmio::sys_uptime_ms();

    let mut acc: u32 = 0x1234_5678;
    for i in 0..iters {
        let idx = (i as usize) & 15;
        let v = unsafe { read_volatile(&scratch[idx]) };
        let prod = acc.wrapping_mul(v | 1);
        let q = prod / ((i % 7) + 3);
        let r = prod % ((i % 5) + 2);
        acc = acc.wrapping_add(q ^ r ^ i);
        unsafe { write_volatile(&mut scratch[(idx + 3) & 15], acc) };
    }

    let c1 = mmio::sys_cycles();
    let w1 = mmio::sys_windows();
    let m1 = mmio::sys_mdu_ops();
    let t1 = mmio::sys_uptime_ms();

    let dc = c1.saturating_sub(c0);
    let dw = w1.saturating_sub(w0);
    let dm = m1.saturating_sub(m0);
    let dt = t1.saturating_sub(t0);
    let ips = if dt > 0 {
        dc.saturating_mul(1000) / dt
    } else {
        0
    };

    let mut ratio_buf = [0u8; 32];
    let ratio = fmt_ratio_2(dc, dw, &mut ratio_buf);
    let _ = writeln!(
        out,
        "bench: iters={} checksum=0x{:08x} cycles={} windows={} mdu_ops={} ipc={} elapsed_ms={} inst_per_s={}",
        iters, acc, dc, dw, dm, ratio, dt, ips
    );
}

fn cmd_shutdown(cmd: &ParsedCmd) {
    let code = if cmd.token_count >= 2 {
        fmt::parse_i32(cmd.tok(1)).unwrap_or(0)
    } else {
        0
    };
    crate::kprintln!("NAVI OS shutting down (code={})", code);
    sh().shutdown_code = Some(code);
}
