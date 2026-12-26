#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use core::cell::UnsafeCell;
use core::fmt::{self, Write};

use navi_sdk::abi::{
    BACKEND_CUDA_FP16, BACKEND_CUDA_GPUVM_FP16, BACKEND_CUDA_GPUVM_W8A16, BACKEND_CUDA_W8A16,
    BACKEND_PYTORCH, BACKEND_REF, ERR_NOENT, FS_KIND_FILE,
};
use navi_sdk::net::{TcpListener, TcpStream};
use navi_sdk::{fs, net, println, process, sys};

const DEFAULT_PORT: u16 = 80;
const REQ_READ_TIMEOUT_MS: u32 = 3000;
const REQ_BUF_LEN: usize = 1024;
const FILE_CHUNK_LEN: usize = 512;
const HDR_BUF_LEN: usize = 256;
const BODY_BUF_LEN: usize = 768;
const PATH_BUF_LEN: usize = 128;

struct BssCell<T>(UnsafeCell<T>);
// SAFETY: Single-hart cooperative RV32IM app; buffers are never aliased across awaits.
unsafe impl<T> Sync for BssCell<T> {}

impl<T> BssCell<T> {
    const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    #[inline]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

static REQ_BUF: BssCell<[u8; REQ_BUF_LEN]> = BssCell::new([0u8; REQ_BUF_LEN]);
static FILE_BUF: BssCell<[u8; FILE_CHUNK_LEN]> = BssCell::new([0u8; FILE_CHUNK_LEN]);
static HDR_BUF: BssCell<[u8; HDR_BUF_LEN]> = BssCell::new([0u8; HDR_BUF_LEN]);
static BODY_BUF: BssCell<[u8; BODY_BUF_LEN]> = BssCell::new([0u8; BODY_BUF_LEN]);
static PATH_BUF: BssCell<[u8; PATH_BUF_LEN]> = BssCell::new([0u8; PATH_BUF_LEN]);

struct SliceWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> SliceWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl Write for SliceWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        let avail = self.buf.len().saturating_sub(self.len);
        if bytes.len() > avail {
            return Err(fmt::Error);
        }
        self.buf[self.len..self.len + bytes.len()].copy_from_slice(bytes);
        self.len += bytes.len();
        Ok(())
    }
}

struct Config {
    port: u16,
    quiet: bool,
}

fn parse_u16_strict(s: &str) -> Option<u16> {
    if s.is_empty() {
        return None;
    }
    let mut val: u32 = 0;
    for &b in s.as_bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (b - b'0') as u32;
        if val > u16::MAX as u32 {
            return None;
        }
    }
    if val == 0 {
        None
    } else {
        Some(val as u16)
    }
}

fn parse_config() -> Result<Config, ()> {
    let mut port = DEFAULT_PORT;
    let mut quiet = false;
    let mut saw_port = false;
    for tok in process::args_iter() {
        if tok == "-q" || tok == "--quiet" {
            quiet = true;
        } else if !saw_port {
            port = parse_u16_strict(tok).ok_or(())?;
            saw_port = true;
        } else {
            return Err(());
        }
    }
    Ok(Config { port, quiet })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    if buf.len() >= 4 {
        let mut i = 0;
        while i + 3 < buf.len() {
            if buf[i] == b'\r' && buf[i + 1] == b'\n' && buf[i + 2] == b'\r' && buf[i + 3] == b'\n'
            {
                return Some(i + 4);
            }
            i += 1;
        }
    }
    if buf.len() >= 2 {
        let mut i = 0;
        while i + 1 < buf.len() {
            if buf[i] == b'\n' && buf[i + 1] == b'\n' {
                return Some(i + 2);
            }
            i += 1;
        }
    }
    None
}

fn is_unsafe_path(path: &[u8]) -> bool {
    if path.is_empty() || path[0] != b'/' {
        return true;
    }
    let mut i = 0;
    while i < path.len() {
        let b = path[i];
        if b < 0x20 || b == 0x7f || b == b'\\' {
            return true;
        }
        if b == b'.' && i + 1 < path.len() && path[i + 1] == b'.' {
            return true;
        }
        if b == b'%' && i + 2 < path.len() {
            let h1 = path[i + 1].to_ascii_lowercase();
            let h2 = path[i + 2].to_ascii_lowercase();
            if (h1 == b'2' && h2 == b'e')
                || (h1 == b'5' && h2 == b'c')
                || (h1 == b'0' && h2 == b'0')
            {
                return true;
            }
        }
        i += 1;
    }
    false
}

enum Route {
    StaticFile(usize),
    Status,
    Quit,
}

#[inline(never)]
fn find_byte(bytes: &[u8], needle: u8, start: usize) -> Option<usize> {
    if start >= bytes.len() {
        return None;
    }
    #[cfg(all(target_arch = "riscv32", target_os = "none"))]
    {
        let mut idx = start;
        let ptr = unsafe { bytes.as_ptr().add(start) };
        let end = unsafe { bytes.as_ptr().add(bytes.len()) };
        let found: u32;
        // SAFETY: `start < bytes.len()`, so `ptr..end` is a valid non-empty byte slice.
        unsafe {
            core::arch::asm!(
                "1:",
                "    lbu  {b}, 0({p})",
                "    addi {p}, {p}, 1",
                "    beq  {b}, {n}, 2f",
                "    addi {i}, {i}, 1",
                "    bltu {p}, {e}, 1b",
                "    li   {f}, 0",
                "    j    3f",
                "2:",
                "    li   {f}, 1",
                "3:",
                p = inout(reg) ptr => _,
                e = in(reg) end,
                n = in(reg) needle as u32,
                i = inout(reg) idx,
                b = out(reg) _,
                f = out(reg) found,
                options(nostack, readonly),
            );
        }
        if found != 0 {
            Some(idx)
        } else {
            None
        }
    }
    #[cfg(not(all(target_arch = "riscv32", target_os = "none")))]
    {
        let mut i = start;
        while i < bytes.len() {
            if bytes[i] == needle {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

fn parse_request_route(req: &[u8], path_out: &mut [u8]) -> Result<Route, ()> {
    let line_end = find_byte(req, b'\n', 0).ok_or(())?;
    let mut line = &req[..line_end];
    if let Some((&b'\r', rest)) = line.split_last() {
        line = rest;
    }
    let _ = core::str::from_utf8(line).map_err(|_| ())?;
    let sp1 = find_byte(line, b' ', 0).ok_or(())?;
    let method = &line[..sp1];
    let sp2 = find_byte(line, b' ', sp1 + 1).ok_or(())?;
    let raw_target = &line[sp1 + 1..sp2];
    if find_byte(line, b' ', sp2 + 1).is_some() {
        return Err(());
    }
    let version = &line[sp2 + 1..];
    if method != b"GET" {
        return Err(());
    }
    if version.len() != 8 || &version[..7] != b"HTTP/1." || !version[7].is_ascii_digit() {
        return Err(());
    }

    let mut cut = raw_target.len();
    let mut i = 0;
    while i < raw_target.len() {
        let b = raw_target[i];
        if b == b'?' || b == b'#' {
            cut = i;
            break;
        }
        i += 1;
    }
    let clean_target = &raw_target[..cut];

    if is_unsafe_path(clean_target) {
        return Err(());
    }
    if clean_target == b"/status" {
        return Ok(Route::Status);
    }
    if clean_target == b"/quit" {
        return Ok(Route::Quit);
    }

    let mapped_suffix = if clean_target == b"/" {
        b"/index.html" as &[u8]
    } else {
        clean_target
    };
    const PREFIX: &[u8] = b"/www";
    let total = PREFIX.len() + mapped_suffix.len();
    if total > path_out.len() {
        return Err(());
    }
    path_out[..PREFIX.len()].copy_from_slice(PREFIX);
    path_out[PREFIX.len()..total].copy_from_slice(mapped_suffix);
    Ok(Route::StaticFile(total))
}

fn ends_with_ascii_ci(haystack: &[u8], suffix: &[u8]) -> bool {
    if suffix.len() > haystack.len() {
        return false;
    }
    let start = haystack.len() - suffix.len();
    let mut i = 0;
    while i < suffix.len() {
        if haystack[start + i].to_ascii_lowercase() != suffix[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn content_type_for(path: &[u8]) -> &'static str {
    if ends_with_ascii_ci(path, b".html") || ends_with_ascii_ci(path, b".htm") {
        "text/html; charset=utf-8"
    } else if ends_with_ascii_ci(path, b".css") {
        "text/css; charset=utf-8"
    } else if ends_with_ascii_ci(path, b".js") {
        "application/javascript; charset=utf-8"
    } else if ends_with_ascii_ci(path, b".json") {
        "application/json; charset=utf-8"
    } else if ends_with_ascii_ci(path, b".txt") || ends_with_ascii_ci(path, b".log") {
        "text/plain; charset=utf-8"
    } else if ends_with_ascii_ci(path, b".svg") {
        "image/svg+xml"
    } else {
        "application/octet-stream"
    }
}

fn backend_name(id: u32) -> &'static str {
    match id {
        BACKEND_REF => "ref",
        BACKEND_CUDA_FP16 => "cuda-fp16",
        BACKEND_CUDA_W8A16 => "cuda-w8a16",
        BACKEND_CUDA_GPUVM_FP16 => "cuda-gpuvm-fp16",
        BACKEND_CUDA_GPUVM_W8A16 => "cuda-gpuvm-w8a16",
        BACKEND_PYTORCH => "pytorch",
        _ => "unknown",
    }
}

fn format_header(buf: &mut [u8], status_line: &str, content_type: &str, len: u32) -> usize {
    let mut w = SliceWriter::new(buf);
    let _ = write!(
        w,
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status_line, content_type, len
    );
    w.as_bytes().len()
}

fn format_status_body(buf: &mut [u8], port: u16, requests: u32) -> usize {
    let mut w = SliceWriter::new(buf);
    let _ = writeln!(w, "NAVI OS httpd status");
    let _ = writeln!(w, "pid={} port={} requests={}", process::id(), port, requests);
    match sys::info() {
        Ok(si) => {
            let _ = writeln!(
                w,
                "backend={} ({})",
                backend_name(si.backend_id),
                si.backend_id
            );
            let _ = writeln!(
                w,
                "uptime_ms={} wall_ms={} idle_pauses={} idle_ms={}",
                si.uptime_ms, si.wall_ms, si.idle_pauses, si.idle_ms
            );
            let _ = writeln!(
                w,
                "cycles={} windows={} mdu_ops={}",
                si.cycles, si.windows_executed, si.mdu_ops_executed
            );
            let _ = writeln!(
                w,
                "ram={}/{} B procs={}",
                si.ram_used_bytes, si.ram_total_bytes, si.active_procs
            );
            let _ = writeln!(
                w,
                "fs_blocks={}/{} fs_inodes={}/{}",
                si.fs_used_blocks, si.fs_total_blocks, si.fs_used_inodes, si.fs_total_inodes
            );
            if si.min_margin_q16 == i32::MAX {
                let _ = writeln!(w, "shadow_mismatches={} min_margin_q16=unset", si.shadow_mismatches);
            } else {
                let _ = writeln!(
                    w,
                    "shadow_mismatches={} min_margin_q16={}",
                    si.shadow_mismatches, si.min_margin_q16
                );
            }
        }
        Err(e) => {
            let _ = writeln!(w, "sys_info_err={}", e);
        }
    }
    match net::stats() {
        Ok(ns) => {
            let _ = writeln!(
                w,
                "net link={} ip={}.{}.{}.{} gw={}.{}.{}.{}",
                ns.link_up,
                ns.ip[0],
                ns.ip[1],
                ns.ip[2],
                ns.ip[3],
                ns.gateway_ip[0],
                ns.gateway_ip[1],
                ns.gateway_ip[2],
                ns.gateway_ip[3]
            );
            let _ = writeln!(
                w,
                "mac={:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                ns.mac[0], ns.mac[1], ns.mac[2], ns.mac[3], ns.mac[4], ns.mac[5]
            );
            let _ = writeln!(
                w,
                "rx={}/{}B tx={}/{}B drops={} conns={} listeners={}",
                ns.rx_packets,
                ns.rx_bytes,
                ns.tx_packets,
                ns.tx_bytes,
                ns.rx_drops,
                ns.tcp_active_conns,
                ns.tcp_listeners
            );
        }
        Err(e) => {
            let _ = writeln!(w, "net_stats_err={}", e);
        }
    }
    w.as_bytes().len()
}

async fn send_simple(
    stream: &TcpStream,
    status_line: &str,
    content_type: &str,
    body: &[u8],
) -> Result<(), i32> {
    let hdr_len = unsafe { format_header(&mut *HDR_BUF.get(), status_line, content_type, body.len() as u32) };
    let hdr = unsafe { &(&*HDR_BUF.get())[..hdr_len] };
    stream.write_all(hdr).await?;
    if !body.is_empty() {
        stream.write_all(body).await?;
    }
    Ok(())
}

async fn read_request(stream: &TcpStream) -> Result<Option<usize>, i32> {
    let mut total = 0usize;
    while total < REQ_BUF_LEN {
        let slot = unsafe { &mut (&mut *REQ_BUF.get())[total..] };
        match stream.read_timeout(slot, REQ_READ_TIMEOUT_MS).await? {
            None => {
                if total == 0 {
                    return Ok(None);
                }
                break;
            }
            Some(0) => {
                if total == 0 {
                    return Ok(None);
                }
                break;
            }
            Some(n) => {
                total += n;
                let filled = unsafe { &(&*REQ_BUF.get())[..total] };
                if find_header_end(filled).is_some() {
                    break;
                }
            }
        }
    }
    Ok(Some(total))
}

async fn handle_client(stream: TcpStream, port: u16, requests: &mut u32, quiet: bool) -> bool {
    let req_len = match read_request(&stream).await {
        Ok(Some(n)) => n,
        Ok(None) => {
            let _ = stream.close();
            return false;
        }
        Err(e) => {
            if !quiet {
                println!("[httpd] read err={}", e);
            }
            let _ = stream.close();
            return false;
        }
    };

    let route = unsafe {
        let req = &(&*REQ_BUF.get())[..req_len];
        let path_out = &mut *PATH_BUF.get();
        parse_request_route(req, path_out)
    };

    let mut should_quit = false;
    match route {
        Err(()) => {
            const BODY: &[u8] = b"400 Bad Request\n";
            let _ = send_simple(&stream, "400 Bad Request", "text/plain; charset=utf-8", BODY).await;
            if !quiet {
                println!("[httpd] BAD -> 400");
            }
        }
        Ok(Route::Quit) => {
            const BODY: &[u8] = b"BYE\n";
            let _ = send_simple(&stream, "200 OK", "text/plain; charset=utf-8", BODY).await;
            *requests += 1;
            should_quit = true;
            if !quiet {
                println!("[httpd] GET /quit -> 200 (4 B)");
            }
        }
        Ok(Route::Status) => {
            *requests += 1;
            let body_len = unsafe { format_status_body(&mut *BODY_BUF.get(), port, *requests) };
            let body = unsafe { &(&*BODY_BUF.get())[..body_len] };
            if send_simple(&stream, "200 OK", "text/plain; charset=utf-8", body).await.is_ok()
                && !quiet
            {
                println!("[httpd] GET /status -> 200 ({} B)", body_len);
            }
        }
        Ok(Route::StaticFile(path_len)) => {
            let path_bytes = unsafe { &(&*PATH_BUF.get())[..path_len] };
            let path = match core::str::from_utf8(path_bytes) {
                Ok(s) => s,
                Err(_) => {
                    const BODY: &[u8] = b"400 Bad Request\n";
                    let _ = send_simple(&stream, "400 Bad Request", "text/plain; charset=utf-8", BODY).await;
                    let _ = stream.close();
                    return false;
                }
            };
            match fs::stat(path) {
                Ok(st) if st.kind == FS_KIND_FILE => {
                    *requests += 1;
                    let ctype = content_type_for(path_bytes);
                    let hdr_len = unsafe {
                        format_header(&mut *HDR_BUF.get(), "200 OK", ctype, st.size)
                    };
                    let hdr = unsafe { &(&*HDR_BUF.get())[..hdr_len] };
                    if stream.write_all(hdr).await.is_ok() {
                        let mut offset: u32 = 0;
                        let mut sent: u32 = 0;
                        while offset < st.size {
                            let file_buf = unsafe { &mut *FILE_BUF.get() };
                            let n = match fs::read_at(path, offset, file_buf) {
                                Ok(0) => break,
                                Ok(n) => n,
                                Err(_) => break,
                            };
                            let chunk = unsafe { &(&*FILE_BUF.get())[..n] };
                            if stream.write_all(chunk).await.is_err() {
                                break;
                            }
                            offset = offset.saturating_add(n as u32);
                            sent = sent.saturating_add(n as u32);
                        }
                        if !quiet {
                            println!("[httpd] GET {} -> 200 ({} B)", path, sent);
                        }
                    }
                }
                Ok(_) | Err(ERR_NOENT) => {
                    const BODY: &[u8] = b"404 Not Found\n";
                    let _ = send_simple(&stream, "404 Not Found", "text/plain; charset=utf-8", BODY).await;
                    if !quiet {
                        println!("[httpd] GET {} -> 404", path);
                    }
                }
                Err(e) => {
                    const BODY: &[u8] = b"500 Internal Server Error\n";
                    let _ = send_simple(
                        &stream,
                        "500 Internal Server Error",
                        "text/plain; charset=utf-8",
                        BODY,
                    )
                    .await;
                    if !quiet {
                        println!("[httpd] GET {} -> 500 (fs err={})", path, e);
                    }
                }
            }
        }
    }

    let _ = stream.close();
    should_quit
}

#[navi_sdk::main(future_bytes = 2048, stack = 8192)]
async fn main() -> i32 {
    let cfg = match parse_config() {
        Ok(c) => c,
        Err(()) => {
            println!("usage: httpd.elf [port] [-q]");
            return 1;
        }
    };

    let listener = match TcpListener::bind(cfg.port) {
        Ok(l) => l,
        Err(e) => {
            println!("[httpd] bind port {} failed: {}", cfg.port, e);
            return 1;
        }
    };

    if !cfg.quiet {
        println!("[httpd] listening on port {} (pid={})", cfg.port, process::id());
    }

    let mut requests: u32 = 0;
    loop {
        match listener.accept().await {
            Ok(stream) => {
                if handle_client(stream, cfg.port, &mut requests, cfg.quiet).await {
                    if !cfg.quiet {
                        println!("[httpd] quit requested, exiting");
                    }
                    break;
                }
            }
            Err(e) => {
                println!("[httpd] accept failed: {}", e);
                let _ = listener.close();
                return 1;
            }
        }
    }

    let _ = listener.close();
    0
}
