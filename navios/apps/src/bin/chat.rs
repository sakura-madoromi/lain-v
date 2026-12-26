#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use core::cell::UnsafeCell;
use core::fmt::{self, Write};

use navi_sdk::abi::{ERR_NO_SLOTS, EVT_NET_RX};
use navi_sdk::net::{TcpListener, TcpStream};
use navi_sdk::{net, println, process, sys, time};

const DEFAULT_PORT: u16 = 2323;
const MAX_CLIENTS: usize = 4;
const LINE_BUF_LEN: usize = 128;
const RX_BUF_LEN: usize = 128;
const TX_BUF_LEN: usize = 256;
const GREETING: &[u8] = b"NAVI OS Chat (type /quit to exit)\n";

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

static RX_BUF: BssCell<[u8; RX_BUF_LEN]> = BssCell::new([0u8; RX_BUF_LEN]);
static TX_BUF: BssCell<[u8; TX_BUF_LEN]> = BssCell::new([0u8; TX_BUF_LEN]);
static MSG_BUF: BssCell<[u8; LINE_BUF_LEN]> = BssCell::new([0u8; LINE_BUF_LEN]);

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

struct ClientSlot {
    stream: TcpStream,
    id: u32,
    line: [u8; LINE_BUF_LEN],
    line_len: usize,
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

fn active_count(clients: &[Option<ClientSlot>; MAX_CLIENTS]) -> usize {
    let mut n = 0;
    for c in clients {
        if c.is_some() {
            n += 1;
        }
    }
    n
}

fn format_status(buf: &mut [u8], clients: usize, seq: u32) -> usize {
    let mut w = SliceWriter::new(buf);
    match sys::info() {
        Ok(si) => {
            let _ = writeln!(
                w,
                "[status] uptime={}ms cycles={} clients={} seq={}",
                si.uptime_ms, si.cycles, clients, seq
            );
        }
        Err(e) => {
            let _ = writeln!(w, "[status] sys_info_err={} clients={} seq={}", e, clients, seq);
        }
    }
    if let Ok(ns) = net::stats() {
        let _ = writeln!(
            w,
            "[net] rx={} tx={} conns={}",
            ns.rx_packets, ns.tx_packets, ns.tcp_active_conns
        );
    }
    w.as_bytes().len()
}

fn format_msg(buf: &mut [u8], client_id: u32, seq: u32, msg: &[u8]) -> usize {
    let mut w = SliceWriter::new(buf);
    let _ = write!(w, "[#{}:{}] ", client_id, seq);
    let remain = w.buf.len().saturating_sub(w.len).saturating_sub(1);
    let take = msg.len().min(remain);
    let pos = w.len;
    w.buf[pos..pos + take].copy_from_slice(&msg[..take]);
    w.len += take;
    if w.len < w.buf.len() {
        w.buf[w.len] = b'\n';
        w.len += 1;
    }
    w.as_bytes().len()
}

fn close_slot(slot: &mut Option<ClientSlot>) {
    if let Some(c) = slot.take() {
        let _ = c.stream.close();
    }
}

async fn broadcast(clients: &mut [Option<ClientSlot>; MAX_CLIENTS], payload: &[u8]) {
    let mut i = 0;
    while i < MAX_CLIENTS {
        let failed = if let Some(c) = clients[i].as_ref() {
            c.stream.write_all(payload).await.is_err()
        } else {
            false
        };
        if failed {
            close_slot(&mut clients[i]);
        }
        i += 1;
    }
}

enum LineAction {
    None,
    Disconnect,
    Shutdown,
    Status,
    Message { id: u32, len: usize },
}

fn classify_line(client_id: u32, raw: &[u8]) -> LineAction {
    let mut s = raw;
    while let Some((&b, rest)) = s.split_first() {
        if b.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((&b, rest)) = s.split_last() {
        if b.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    if s.is_empty() {
        LineAction::None
    } else if s == b"/quit" {
        LineAction::Disconnect
    } else if s == b"/shutdown" {
        LineAction::Shutdown
    } else if s == b"/status" {
        LineAction::Status
    } else {
        unsafe {
            let msg = &mut *MSG_BUF.get();
            let copy_len = s.len().min(LINE_BUF_LEN);
            msg[..copy_len].copy_from_slice(&s[..copy_len]);
        }
        LineAction::Message {
            id: client_id,
            len: s.len().min(LINE_BUF_LEN),
        }
    }
}

#[navi_sdk::main(future_bytes = 4096, stack = 8192)]
async fn main() -> i32 {
    let cfg = match parse_config() {
        Ok(c) => c,
        Err(()) => {
            println!("usage: chat.elf [port] [-q]");
            return 1;
        }
    };

    let listener = match TcpListener::bind(cfg.port) {
        Ok(l) => l,
        Err(e) => {
            println!("[chat] bind port {} failed: {}", cfg.port, e);
            return 1;
        }
    };

    if !cfg.quiet {
        println!("[chat] listening on port {} (pid={})", cfg.port, process::id());
    }

    let mut clients: [Option<ClientSlot>; MAX_CLIENTS] = [None, None, None, None];
    let mut next_id: u32 = 1;
    let mut seq: u32 = 0;

    let mut shutdown = false;
    while !shutdown {
        let mut progressed = false;

        // Accept new clients whenever a slot is free.
        if let Some(free_idx) = clients.iter().position(|c| c.is_none()) {
            match listener.try_accept() {
                Ok(Some(stream)) => {
                    progressed = true;
                    let id = next_id;
                    next_id = next_id.wrapping_add(1);
                    if stream.write_all(GREETING).await.is_ok() {
                        if !cfg.quiet {
                            println!("[chat] client #{} connected", id);
                        }
                        clients[free_idx] = Some(ClientSlot {
                            stream,
                            id,
                            line: [0u8; LINE_BUF_LEN],
                            line_len: 0,
                        });
                    } else {
                        let _ = stream.close();
                    }
                }
                Ok(None) | Err(ERR_NO_SLOTS) => {}
                Err(e) => {
                    println!("[chat] accept failed: {}", e);
                    break;
                }
            }
        }

        // Poll connected clients for incoming bytes.
        let mut idx = 0usize;
        while idx < MAX_CLIENTS {
            let rx_result = if let Some(c) = clients[idx].as_ref() {
                let buf = unsafe { &mut *RX_BUF.get() };
                c.stream.try_read(buf)
            } else {
                idx += 1;
                continue;
            };

            match rx_result {
                Ok(None) => {}
                Ok(Some(0)) | Err(_) => {
                    progressed = true;
                    if let Some(c) = clients[idx].as_ref() {
                        if !cfg.quiet {
                            println!("[chat] client #{} disconnected", c.id);
                        }
                    }
                    close_slot(&mut clients[idx]);
                }
                Ok(Some(n)) => {
                    progressed = true;
                    let mut byte_i = 0usize;
                    while byte_i < n {
                        let b = unsafe { (&*RX_BUF.get())[byte_i] };
                        byte_i += 1;
                        if b == b'\r' {
                            continue;
                        }
                        let mut pending_action = LineAction::None;
                        if let Some(c) = clients[idx].as_mut() {
                            if b == b'\n' {
                                pending_action = classify_line(c.id, &c.line[..c.line_len]);
                                c.line_len = 0;
                            } else if c.line_len < LINE_BUF_LEN {
                                c.line[c.line_len] = b;
                                c.line_len += 1;
                            }
                        }

                        match pending_action {
                            LineAction::None => {}
                            LineAction::Disconnect => {
                                if let Some(c) = clients[idx].as_ref() {
                                    let _ = c.stream.write_all(b"BYE\n").await;
                                    if !cfg.quiet {
                                        println!("[chat] client #{} quit", c.id);
                                    }
                                }
                                close_slot(&mut clients[idx]);
                                break;
                            }
                            LineAction::Shutdown => {
                                if let Some(c) = clients[idx].as_ref() {
                                    let _ = c.stream.write_all(b"BYE\n").await;
                                }
                                if !cfg.quiet {
                                    println!("[chat] shutdown requested");
                                }
                                shutdown = true;
                                break;
                            }
                            LineAction::Status => {
                                let count = active_count(&clients);
                                let len = unsafe { format_status(&mut *TX_BUF.get(), count, seq) };
                                let data = unsafe { &(&*TX_BUF.get())[..len] };
                                let failed = if let Some(c) = clients[idx].as_ref() {
                                    c.stream.write_all(data).await.is_err()
                                } else {
                                    false
                                };
                                if failed {
                                    close_slot(&mut clients[idx]);
                                    break;
                                }
                            }
                            LineAction::Message { id, len } => {
                                seq = seq.wrapping_add(1);
                                let out_len = unsafe {
                                    let msg = &(&*MSG_BUF.get())[..len];
                                    format_msg(&mut *TX_BUF.get(), id, seq, msg)
                                };
                                let payload = unsafe { &(&*TX_BUF.get())[..out_len] };
                                broadcast(&mut clients, payload).await;
                            }
                        }
                    }
                    if shutdown {
                        break;
                    }
                }
            }
            idx += 1;
        }

        if !shutdown && !progressed {
            let _ = time::wait_events(EVT_NET_RX, 0).await;
        }
    }

    let mut i = 0;
    while i < MAX_CLIENTS {
        close_slot(&mut clients[i]);
        i += 1;
    }
    let _ = listener.close();
    0
}
