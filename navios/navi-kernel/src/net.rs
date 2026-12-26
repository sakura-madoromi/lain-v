//! Strict-aligned `no_std` Ethernet / ARP / IPv4 / ICMP / UDP / Multi-socket TCP stack.
//!
//! Designed specifically for Lain-V RV32IM (zero unaligned word accesses, single-RAW
//! checksum fold/pseudo-header sequences safe on the frozen W=4 neural CPU).

use crate::mmio;
use core::cell::UnsafeCell;
use navi_abi::AbiNetStats;

pub const GUEST_IP: [u8; 4] = [10, 0, 2, 15];
pub const GATEWAY_IP: [u8; 4] = [10, 0, 2, 2];
const GUEST_IP_BE: u32 = 0x0A00_020F;

const ETH_HDR_LEN: usize = 14;
const ETH_MAX_FRAME: usize = 1514;
const ETHERTYPE_IPV4: u16 = 0x0800;
const ETHERTYPE_ARP: u16 = 0x0806;

const ARP_FRAME_LEN: usize = ETH_HDR_LEN + 28;
const IP_HDR_LEN: usize = 20;
const IP_PROTO_ICMP: u8 = 1;
const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;

const ICMP_HDR_LEN: usize = 8;
const TCP_HDR_LEN: usize = 20;
const TCP_MSS: usize = 1460;

const TCP_FLAG_FIN: u8 = 0x01;
const TCP_FLAG_SYN: u8 = 0x02;
const TCP_FLAG_RST: u8 = 0x04;
const TCP_FLAG_PSH: u8 = 0x08;
const TCP_FLAG_ACK: u8 = 0x10;

pub const MAX_LISTENERS: usize = 4;
pub const MAX_CONNS: usize = 8;
const TCP_RX_BUF: usize = 2048;
const TCP_TX_BUF: usize = 2048;

const LISTENER_HANDLE_BASE: i32 = 1;
const CONN_HANDLE_BASE: i32 = 100;

const TCP_RTX_MS: u32 = 500;
const TCP_CLOSE_TIMEOUT_MS: u32 = 2000;
const TCP_TIME_WAIT_MS: u32 = 500;
const TCP_MAX_RETRIES: u8 = 4;

const MAX_FRAMES_PER_POLL: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TcpState {
    Free,
    SynRcvd,
    Established,
    CloseWait,
    FinWait1,
    FinWait2,
    LastAck,
    TimeWait,
}

#[derive(Clone, Copy)]
struct TcpListener {
    used: bool,
    port: u16,
    owner_pid: u32,
}

impl TcpListener {
    const fn empty() -> Self {
        Self {
            used: false,
            port: 0,
            owner_pid: 0,
        }
    }
}

struct TcpConn {
    state: TcpState,
    owner_pid: u32,
    listener_idx: usize,
    accepted: bool,
    app_closed: bool,
    peer_fin: bool,
    fin_sent: bool,
    rst_rcvd: bool,
    peer_mac: [u8; 6],
    peer_ip: [u8; 4],
    local_port: u16,
    peer_port: u16,
    snd_una: u32,
    snd_nxt: u32,
    peer_seq: u32,
    last_tx_ms: u32,
    close_ms: u32,
    retries: u8,
    rx_buf: [u8; TCP_RX_BUF],
    rx_len: usize,
    tx_buf: [u8; TCP_TX_BUF],
    tx_len: usize,
    tx_sent: usize,
}

impl TcpConn {
    const fn empty() -> Self {
        Self {
            state: TcpState::Free,
            owner_pid: 0,
            listener_idx: 0,
            accepted: false,
            app_closed: false,
            peer_fin: false,
            fin_sent: false,
            rst_rcvd: false,
            peer_mac: [0u8; 6],
            peer_ip: [0u8; 4],
            local_port: 0,
            peer_port: 0,
            snd_una: 0,
            snd_nxt: 0,
            peer_seq: 0,
            last_tx_ms: 0,
            close_ms: 0,
            retries: 0,
            rx_buf: [0u8; TCP_RX_BUF],
            rx_len: 0,
            tx_buf: [0u8; TCP_TX_BUF],
            tx_len: 0,
            tx_sent: 0,
        }
    }

    fn reset(&mut self) {
        self.state = TcpState::Free;
        self.owner_pid = 0;
        self.listener_idx = 0;
        self.accepted = false;
        self.app_closed = false;
        self.peer_fin = false;
        self.fin_sent = false;
        self.rst_rcvd = false;
        self.local_port = 0;
        self.peer_port = 0;
        self.snd_una = 0;
        self.snd_nxt = 0;
        self.peer_seq = 0;
        self.last_tx_ms = 0;
        self.close_ms = 0;
        self.retries = 0;
        self.rx_len = 0;
        self.tx_len = 0;
        self.tx_sent = 0;
    }

    fn rx_window(&self) -> u16 {
        (TCP_RX_BUF.saturating_sub(self.rx_len)) as u16
    }

    fn send_seq_end(&self) -> u32 {
        self.snd_una
            .wrapping_add(self.tx_len as u32)
            .wrapping_add(if self.fin_sent { 1 } else { 0 })
    }
}

struct NetState {
    mac: [u8; 6],
    link_up: bool,
    ip_id: u16,
    isn_seq: u32,
    rx_packets: u32,
    tx_packets: u32,
    rx_bytes: u32,
    tx_bytes: u32,
    rx_drops: u32,
    arp_cnt: u32,
    icmp_cnt: u32,
    udp_cnt: u32,
    tcp_cnt: u32,
    listeners: [TcpListener; MAX_LISTENERS],
    conns: [TcpConn; MAX_CONNS],
    dirty: bool,
}

impl NetState {
    const fn new() -> Self {
        Self {
            mac: [0u8; 6],
            link_up: false,
            ip_id: 0,
            isn_seq: 0,
            rx_packets: 0,
            tx_packets: 0,
            rx_bytes: 0,
            tx_bytes: 0,
            rx_drops: 0,
            arp_cnt: 0,
            icmp_cnt: 0,
            udp_cnt: 0,
            tcp_cnt: 0,
            listeners: [TcpListener::empty(); MAX_LISTENERS],
            conns: [
                TcpConn::empty(),
                TcpConn::empty(),
                TcpConn::empty(),
                TcpConn::empty(),
                TcpConn::empty(),
                TcpConn::empty(),
                TcpConn::empty(),
                TcpConn::empty(),
            ],
            dirty: false,
        }
    }
}

struct NetCell(UnsafeCell<NetState>);
unsafe impl Sync for NetCell {}

static NET: NetCell = NetCell(UnsafeCell::new(NetState::new()));

#[inline]
fn net_mut() -> &'static mut NetState {
    unsafe { &mut *NET.0.get() }
}

// --- Alignment-safe MMIO buffer helpers ---

#[inline]
fn rx_u8(off: usize) -> u8 {
    mmio::read_u8(mmio::NIC_RX_BUF_BASE + off as u32)
}

#[inline]
fn tx_u8(off: usize, val: u8) {
    mmio::write_u8(mmio::NIC_TX_BUF_BASE + off as u32, val);
}

#[inline]
fn rx_be16(off: usize) -> u16 {
    ((rx_u8(off) as u16) << 8) | (rx_u8(off + 1) as u16)
}

#[inline]
fn rx_be32(off: usize) -> u32 {
    ((rx_u8(off) as u32) << 24)
        | ((rx_u8(off + 1) as u32) << 16)
        | ((rx_u8(off + 2) as u32) << 8)
        | (rx_u8(off + 3) as u32)
}

#[inline]
fn tx_be16(off: usize, v: u16) {
    tx_u8(off, (v >> 8) as u8);
    tx_u8(off + 1, (v & 0xFF) as u8);
}

#[inline]
fn tx_be32(off: usize, v: u32) {
    tx_u8(off, (v >> 24) as u8);
    tx_u8(off + 1, ((v >> 16) & 0xFF) as u8);
    tx_u8(off + 2, ((v >> 8) & 0xFF) as u8);
    tx_u8(off + 3, (v & 0xFF) as u8);
}

#[inline]
fn tx_u16_le_even(off: usize, v: u16) {
    mmio::write_u16(mmio::NIC_TX_BUF_BASE + off as u32, v);
}

fn rx_copy_to_ram(off: usize, dst: &mut [u8]) {
    let mut i = 0usize;
    let n = dst.len();
    if (off & 3) == 0 && ((dst.as_ptr() as usize) & 3) == 0 {
        while i + 4 <= n {
            let w = mmio::read_u32(mmio::NIC_RX_BUF_BASE + (off + i) as u32);
            let b = w.to_le_bytes();
            dst[i] = b[0];
            dst[i + 1] = b[1];
            dst[i + 2] = b[2];
            dst[i + 3] = b[3];
            i += 4;
        }
    }
    while i < n {
        dst[i] = rx_u8(off + i);
        i += 1;
    }
}

fn ram_copy_to_tx(off: usize, src: &[u8]) {
    let mut i = 0usize;
    let n = src.len();
    if (off & 3) == 0 && ((src.as_ptr() as usize) & 3) == 0 {
        while i + 4 <= n {
            let w = u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
            mmio::write_u32(mmio::NIC_TX_BUF_BASE + (off + i) as u32, w);
            i += 4;
        }
    }
    while i < n {
        tx_u8(off + i, src[i]);
        i += 1;
    }
}

fn rx_copy_to_tx(tx_off: usize, rx_off: usize, len: usize) {
    for i in 0..len {
        tx_u8(tx_off + i, rx_u8(rx_off + i));
    }
}

// --- Neural-CPU-safe RFC 1071 Checksum Helpers (mirrors examples/net/lain_netd.c) ---

#[inline(never)]
fn csum_fold16(mut sum: u32) -> u32 {
    #[cfg(target_arch = "riscv32")]
    unsafe {
        core::arch::asm!(
            "slli {lo}, {sum}, 16",
            "srli {lo}, {lo}, 16",
            "srli {hi}, {sum}, 16",
            "add  {sum}, {lo}, {hi}",
            "slli {lo}, {sum}, 16",
            "srli {lo}, {lo}, 16",
            "srli {hi}, {sum}, 16",
            "add  {sum}, {lo}, {hi}",
            "slli {sum}, {sum}, 16",
            "srli {sum}, {sum}, 16",
            sum = inout(reg) sum,
            lo = out(reg) _,
            hi = out(reg) _,
            options(nomem, nostack, preserves_flags),
        );
        sum
    }
    #[cfg(not(target_arch = "riscv32"))]
    {
        sum = (sum & 0xFFFF) + (sum >> 16);
        sum = (sum & 0xFFFF) + (sum >> 16);
        sum & 0xFFFF
    }
}

#[inline(never)]
fn csum_add_mmio_le(mut sum: u32, addr: u32, len: usize) -> u32 {
    if (addr & 1) == 0 {
        let pairs = len >> 1;
        for i in 0..pairs {
            sum = sum.wrapping_add(mmio::read_u16(addr + (i as u32) * 2) as u32);
        }
        if (len & 1) != 0 {
            sum = sum.wrapping_add(mmio::read_u8(addr + (len - 1) as u32) as u32);
        }
    } else {
        let mut i = 0usize;
        while i + 1 < len {
            let lo = mmio::read_u8(addr + i as u32) as u32;
            let hi = mmio::read_u8(addr + (i + 1) as u32) as u32;
            sum = sum.wrapping_add(lo);
            sum = sum.wrapping_add(hi << 8);
            i += 2;
        }
        if i < len {
            sum = sum.wrapping_add(mmio::read_u8(addr + i as u32) as u32);
        }
    }
    sum
}

#[inline(never)]
fn csum_pseudo_le(src_addr: u32, dst_addr: u32, proto: u8, l4_len: u16) -> u32 {
    let mut sum = csum_add_mmio_le(0, src_addr, 4);
    sum = csum_add_mmio_le(sum, dst_addr, 4);
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let proto_u32 = proto as u32;
        let len_u32 = l4_len as u32;
        core::arch::asm!(
            "slli {t}, {p}, 8",
            "add  {sum}, {sum}, {t}",
            "slli {t}, {l}, 24",
            "srli {t}, {t}, 16",
            "add  {sum}, {sum}, {t}",
            "srli {t}, {l}, 8",
            "addi x0, x0, 0",
            "addi x0, x0, 0",
            "add  {sum}, {sum}, {t}",
            sum = inout(reg) sum,
            t = out(reg) _,
            p = in(reg) proto_u32,
            l = in(reg) len_u32,
            options(nomem, nostack, preserves_flags),
        );
    }
    #[cfg(not(target_arch = "riscv32"))]
    {
        sum = sum.wrapping_add((proto as u32) << 8);
        sum = sum.wrapping_add(((l4_len as u32) & 0xFF) << 8);
        sum = sum.wrapping_add((l4_len as u32) >> 8);
    }
    sum
}

// --- Public Initialization & Link Status ---

pub fn init() -> bool {
    let st = net_mut();
    st.ip_id = 1;
    st.isn_seq = 0x1000_0000;
    let status = mmio::read_u32(mmio::NIC_STATUS_ADDR);
    st.link_up = (status & mmio::NIC_STATUS_LINK_UP) != 0;
    let lo = mmio::read_u32(mmio::NIC_MAC_LO_ADDR);
    let hi = mmio::read_u32(mmio::NIC_MAC_HI_ADDR);
    st.mac = [
        (lo & 0xFF) as u8,
        ((lo >> 8) & 0xFF) as u8,
        ((lo >> 16) & 0xFF) as u8,
        ((lo >> 24) & 0xFF) as u8,
        (hi & 0xFF) as u8,
        ((hi >> 8) & 0xFF) as u8,
    ];
    st.link_up
}

#[inline]
pub fn link_up() -> bool {
    let status = mmio::read_u32(mmio::NIC_STATUS_ADDR);
    let up = (status & mmio::NIC_STATUS_LINK_UP) != 0;
    net_mut().link_up = up;
    up
}

pub fn mac_addr() -> [u8; 6] {
    net_mut().mac
}

pub fn protocol_counters() -> (u32, u32, u32, u32) {
    let st = net_mut();
    (st.arp_cnt, st.icmp_cnt, st.udp_cnt, st.tcp_cnt)
}

pub fn has_active_sockets() -> bool {
    let st = net_mut();
    for l in &st.listeners {
        if l.used {
            return true;
        }
    }
    for c in &st.conns {
        if c.state != TcpState::Free {
            return true;
        }
    }
    false
}

pub fn stats() -> AbiNetStats {
    let st = net_mut();
    let up = link_up();
    let mut tcp_active_conns = 0u32;
    let mut tcp_listeners = 0u32;
    for l in &st.listeners {
        if l.used {
            tcp_listeners += 1;
        }
    }
    for c in &st.conns {
        if c.state != TcpState::Free {
            tcp_active_conns += 1;
        }
    }
    AbiNetStats {
        link_up: if up { 1 } else { 0 },
        mac: st.mac,
        _pad: 0,
        ip: GUEST_IP,
        gateway_ip: GATEWAY_IP,
        rx_packets: st.rx_packets,
        tx_packets: st.tx_packets,
        rx_bytes: st.rx_bytes,
        tx_bytes: st.tx_bytes,
        tcp_active_conns,
        tcp_listeners,
        rx_drops: st.rx_drops,
    }
}

// --- TX Helpers ---

fn nic_send(len: usize) {
    mmio::write_u32(mmio::NIC_TX_LEN_ADDR, len as u32);
    mmio::write_u32(mmio::NIC_CMD_ADDR, mmio::NIC_CMD_TX_SEND);
    let st = net_mut();
    st.tx_packets = st.tx_packets.wrapping_add(1);
    st.tx_bytes = st.tx_bytes.wrapping_add(len as u32);
}

fn eth_write_hdr(dst_mac: &[u8; 6], ethertype: u16) {
    let my_mac = net_mut().mac;
    for i in 0..6 {
        tx_u8(i, dst_mac[i]);
        tx_u8(6 + i, my_mac[i]);
    }
    tx_be16(12, ethertype);
}

fn ip_write_hdr(total_len: u16, proto: u8, dst_ip: &[u8; 4]) {
    let st = net_mut();
    st.ip_id = st.ip_id.wrapping_add(1);
    let id = st.ip_id;

    let base = ETH_HDR_LEN;
    tx_u8(base, 0x45);
    tx_u8(base + 1, 0);
    tx_be16(base + 2, total_len);
    tx_be16(base + 4, id);
    tx_be16(base + 6, 0);
    tx_u8(base + 8, 64);
    tx_u8(base + 9, proto);
    tx_u16_le_even(base + 10, 0);
    for i in 0..4 {
        tx_u8(base + 12 + i, GUEST_IP[i]);
        tx_u8(base + 16 + i, dst_ip[i]);
    }
    let sum = csum_fold16(csum_add_mmio_le(
        0,
        mmio::NIC_TX_BUF_BASE + base as u32,
        IP_HDR_LEN,
    ));
    tx_u16_le_even(base + 10, (!sum) as u16);
}

#[allow(clippy::too_many_arguments)]
fn send_tcp_segment(
    dst_mac: &[u8; 6],
    dst_ip: &[u8; 4],
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    window: u16,
    payload: &[u8],
) {
    let tcp_len = TCP_HDR_LEN + payload.len();
    let ip_len = IP_HDR_LEN + tcp_len;
    let tx_len = ETH_HDR_LEN + ip_len;
    if tx_len > ETH_MAX_FRAME {
        return;
    }

    eth_write_hdr(dst_mac, ETHERTYPE_IPV4);
    ip_write_hdr(ip_len as u16, IP_PROTO_TCP, dst_ip);

    let seg = ETH_HDR_LEN + IP_HDR_LEN;
    tx_be16(seg, src_port);
    tx_be16(seg + 2, dst_port);
    tx_be32(seg + 4, seq);
    tx_be32(seg + 8, ack);
    tx_u8(seg + 12, 0x50); // data offset = 5 (20 B)
    tx_u8(seg + 13, flags);
    tx_be16(seg + 14, window);
    tx_u16_le_even(seg + 16, 0);
    tx_be16(seg + 18, 0);

    if !payload.is_empty() {
        ram_copy_to_tx(seg + TCP_HDR_LEN, payload);
    }

    let psum = csum_pseudo_le(
        mmio::NIC_TX_BUF_BASE + 26,
        mmio::NIC_TX_BUF_BASE + 30,
        IP_PROTO_TCP,
        tcp_len as u16,
    );
    let csum = csum_fold16(csum_add_mmio_le(
        psum,
        mmio::NIC_TX_BUF_BASE + seg as u32,
        tcp_len,
    ));
    tx_u16_le_even(seg + 16, (!csum) as u16);

    nic_send(tx_len);
}

fn send_tcp_rst(
    dst_mac: &[u8; 6],
    dst_ip: &[u8; 4],
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    with_ack: bool,
) {
    let flags = if with_ack {
        TCP_FLAG_RST | TCP_FLAG_ACK
    } else {
        TCP_FLAG_RST
    };
    send_tcp_segment(dst_mac, dst_ip, src_port, dst_port, seq, ack, flags, 0, &[]);
}

// --- ARP / ICMP / UDP ---

fn handle_arp(frame_len: usize) {
    if frame_len < ARP_FRAME_LEN {
        return;
    }
    let req = ETH_HDR_LEN;
    if rx_be16(req) != 1
        || rx_be16(req + 2) != ETHERTYPE_IPV4
        || rx_u8(req + 4) != 6
        || rx_u8(req + 5) != 4
        || rx_be16(req + 6) != 1
    {
        return;
    }
    if rx_be32(req + 24) != GUEST_IP_BE {
        return;
    }

    let mut sha = [0u8; 6];
    let mut spa = [0u8; 4];
    for i in 0..6 {
        sha[i] = rx_u8(req + 8 + i);
    }
    for i in 0..4 {
        spa[i] = rx_u8(req + 14 + i);
    }
    let my_mac = net_mut().mac;

    eth_write_hdr(&sha, ETHERTYPE_ARP);
    let rep = ETH_HDR_LEN;
    tx_be16(rep, 1);
    tx_be16(rep + 2, ETHERTYPE_IPV4);
    tx_u8(rep + 4, 6);
    tx_u8(rep + 5, 4);
    tx_be16(rep + 6, 2);
    for i in 0..6 {
        tx_u8(rep + 8 + i, my_mac[i]);
        tx_u8(rep + 18 + i, sha[i]);
    }
    for i in 0..4 {
        tx_u8(rep + 14 + i, GUEST_IP[i]);
        tx_u8(rep + 24 + i, spa[i]);
    }

    let st = net_mut();
    st.arp_cnt = st.arp_cnt.wrapping_add(1);
    nic_send(ARP_FRAME_LEN);
}

fn handle_icmp(l4_off: usize, l4_len: usize) {
    if l4_len < ICMP_HDR_LEN {
        return;
    }
    if rx_u8(l4_off) != 8 || rx_u8(l4_off + 1) != 0 {
        return;
    }
    if csum_fold16(csum_add_mmio_le(
        0,
        mmio::NIC_RX_BUF_BASE + l4_off as u32,
        l4_len,
    )) != 0xFFFF
    {
        return;
    }
    let tx_len = ETH_HDR_LEN + IP_HDR_LEN + l4_len;
    if tx_len > ETH_MAX_FRAME {
        return;
    }

    let mut dst_mac = [0u8; 6];
    let mut dst_ip = [0u8; 4];
    for i in 0..6 {
        dst_mac[i] = rx_u8(6 + i);
    }
    for i in 0..4 {
        dst_ip[i] = rx_u8(26 + i);
    }

    eth_write_hdr(&dst_mac, ETHERTYPE_IPV4);
    ip_write_hdr((IP_HDR_LEN + l4_len) as u16, IP_PROTO_ICMP, &dst_ip);

    let rep = ETH_HDR_LEN + IP_HDR_LEN;
    rx_copy_to_tx(rep, l4_off, l4_len);
    tx_u8(rep, 0); // Echo Reply
    tx_u8(rep + 1, 0);
    tx_u16_le_even(rep + 2, 0);
    let csum = csum_fold16(csum_add_mmio_le(
        0,
        mmio::NIC_TX_BUF_BASE + rep as u32,
        l4_len,
    ));
    tx_u16_le_even(rep + 2, (!csum) as u16);

    let st = net_mut();
    st.icmp_cnt = st.icmp_cnt.wrapping_add(1);
    nic_send(tx_len);
}

fn handle_udp(_l4_off: usize, _l4_len: usize) {
    let st = net_mut();
    st.udp_cnt = st.udp_cnt.wrapping_add(1);
}

// --- TCP State Machine ---

fn tcp_flush_tx(idx: usize, now_ms: u32) {
    let st = net_mut();
    let c = &mut st.conns[idx];
    if c.state == TcpState::Free {
        return;
    }

    while c.tx_sent < c.tx_len {
        let rem = c.tx_len - c.tx_sent;
        let chunk = rem.min(TCP_MSS);
        let is_last = c.tx_sent + chunk == c.tx_len;
        let mut flags = TCP_FLAG_PSH | TCP_FLAG_ACK;
        if is_last && c.app_closed && !c.fin_sent {
            flags |= TCP_FLAG_FIN;
        }

        let seq = c.snd_una.wrapping_add(c.tx_sent as u32);
        let dst_mac = c.peer_mac;
        let dst_ip = c.peer_ip;
        let src_port = c.local_port;
        let dst_port = c.peer_port;
        let ack = c.peer_seq;
        let win = c.rx_window();
        let slice = &c.tx_buf[c.tx_sent..c.tx_sent + chunk];

        send_tcp_segment(&dst_mac, &dst_ip, src_port, dst_port, seq, ack, flags, win, slice);
        c.tx_sent += chunk;
        c.snd_nxt = c.snd_una.wrapping_add(c.tx_sent as u32);
        c.last_tx_ms = now_ms;
        c.retries = 0;

        if (flags & TCP_FLAG_FIN) != 0 {
            c.fin_sent = true;
            c.snd_nxt = c.snd_nxt.wrapping_add(1);
            c.close_ms = now_ms;
            c.state = match c.state {
                TcpState::CloseWait => TcpState::LastAck,
                _ => TcpState::FinWait1,
            };
        }
    }

    // Send standalone FIN when app closed and all TX bytes were already sent.
    if c.app_closed && !c.fin_sent && c.tx_sent == c.tx_len {
        let seq = c.snd_nxt;
        let dst_mac = c.peer_mac;
        let dst_ip = c.peer_ip;
        let src_port = c.local_port;
        let dst_port = c.peer_port;
        let ack = c.peer_seq;
        let win = c.rx_window();
        send_tcp_segment(
            &dst_mac,
            &dst_ip,
            src_port,
            dst_port,
            seq,
            ack,
            TCP_FLAG_FIN | TCP_FLAG_ACK,
            win,
            &[],
        );
        c.fin_sent = true;
        c.snd_nxt = c.snd_nxt.wrapping_add(1);
        c.last_tx_ms = now_ms;
        c.close_ms = now_ms;
        c.retries = 0;
        c.state = match c.state {
            TcpState::CloseWait => TcpState::LastAck,
            _ => TcpState::FinWait1,
        };
    }
}

fn tcp_send_ack(c: &TcpConn) {
    send_tcp_segment(
        &c.peer_mac,
        &c.peer_ip,
        c.local_port,
        c.peer_port,
        c.snd_nxt,
        c.peer_seq,
        TCP_FLAG_ACK,
        c.rx_window(),
        &[],
    );
}

fn handle_tcp(l4_off: usize, l4_len: usize, now_ms: u32) {
    if l4_len < TCP_HDR_LEN {
        return;
    }
    let src_port = rx_be16(l4_off);
    let dst_port = rx_be16(l4_off + 2);
    let seq = rx_be32(l4_off + 4);
    let ack = rx_be32(l4_off + 8);
    let doff = ((rx_u8(l4_off + 12) >> 4) as usize) << 2;
    let flags = rx_u8(l4_off + 13);

    if doff < TCP_HDR_LEN || doff > l4_len {
        return;
    }

    let psum = csum_pseudo_le(
        mmio::NIC_RX_BUF_BASE + 26,
        mmio::NIC_RX_BUF_BASE + 30,
        IP_PROTO_TCP,
        l4_len as u16,
    );
    if csum_fold16(csum_add_mmio_le(
        psum,
        mmio::NIC_RX_BUF_BASE + l4_off as u32,
        l4_len,
    )) != 0xFFFF
    {
        net_mut().rx_drops = net_mut().rx_drops.wrapping_add(1);
        return;
    }

    let mut src_mac = [0u8; 6];
    let mut src_ip = [0u8; 4];
    for i in 0..6 {
        src_mac[i] = rx_u8(6 + i);
    }
    for i in 0..4 {
        src_ip[i] = rx_u8(26 + i);
    }
    let payload_off = l4_off + doff;
    let payload_len = l4_len - doff;

    let st = net_mut();

    // Find matching active connection (same 4-tuple).
    let mut conn_idx: Option<usize> = None;
    for i in 0..MAX_CONNS {
        let c = &st.conns[i];
        if c.state != TcpState::Free
            && c.local_port == dst_port
            && c.peer_port == src_port
            && c.peer_ip == src_ip
        {
            conn_idx = Some(i);
            break;
        }
    }

    // Handle pure SYN (new connection or duplicate SYN retransmission).
    if (flags & TCP_FLAG_SYN) != 0 && (flags & TCP_FLAG_ACK) == 0 {
        if let Some(idx) = conn_idx {
            let c = &mut st.conns[idx];
            if c.state == TcpState::SynRcvd {
                // Retransmit SYN|ACK with the same ISS.
                let iss = c.snd_una;
                send_tcp_segment(
                    &c.peer_mac,
                    &c.peer_ip,
                    c.local_port,
                    c.peer_port,
                    iss,
                    c.peer_seq,
                    TCP_FLAG_SYN | TCP_FLAG_ACK,
                    c.rx_window(),
                    &[],
                );
                c.last_tx_ms = now_ms;
                return;
            }
            if c.state == TcpState::TimeWait || (c.app_closed && c.state != TcpState::Established) {
                c.reset();
            } else {
                send_tcp_rst(&src_mac, &src_ip, dst_port, src_port, 0, seq.wrapping_add(1), true);
                return;
            }
        }

        // Find matching listener.
        let mut lidx: Option<usize> = None;
        for i in 0..MAX_LISTENERS {
            if st.listeners[i].used && st.listeners[i].port == dst_port {
                lidx = Some(i);
                break;
            }
        }
        let Some(listener_idx) = lidx else {
            send_tcp_rst(&src_mac, &src_ip, dst_port, src_port, 0, seq.wrapping_add(1), true);
            return;
        };

        // Allocate connection slot (reclaim oldest TimeWait if full).
        let mut free_idx: Option<usize> = None;
        for i in 0..MAX_CONNS {
            if st.conns[i].state == TcpState::Free {
                free_idx = Some(i);
                break;
            }
        }
        if free_idx.is_none() {
            for i in 0..MAX_CONNS {
                if st.conns[i].state == TcpState::TimeWait {
                    free_idx = Some(i);
                    break;
                }
            }
        }
        let Some(idx) = free_idx else {
            st.rx_drops = st.rx_drops.wrapping_add(1);
            send_tcp_rst(&src_mac, &src_ip, dst_port, src_port, 0, seq.wrapping_add(1), true);
            return;
        };

        st.tcp_cnt = st.tcp_cnt.wrapping_add(1);
        st.isn_seq = st.isn_seq.wrapping_add(0x0001_0000) ^ (now_ms << 4) ^ (st.tcp_cnt << 12);
        let iss = st.isn_seq;
        let owner_pid = st.listeners[listener_idx].owner_pid;

        let c = &mut st.conns[idx];
        c.reset();
        c.state = TcpState::SynRcvd;
        c.owner_pid = owner_pid;
        c.listener_idx = listener_idx;
        c.peer_mac = src_mac;
        c.peer_ip = src_ip;
        c.local_port = dst_port;
        c.peer_port = src_port;
        c.snd_una = iss;
        c.snd_nxt = iss.wrapping_add(1);
        c.peer_seq = seq.wrapping_add(1);
        c.last_tx_ms = now_ms;

        send_tcp_segment(
            &c.peer_mac,
            &c.peer_ip,
            c.local_port,
            c.peer_port,
            iss,
            c.peer_seq,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            c.rx_window(),
            &[],
        );
        return;
    }

    let Some(idx) = conn_idx else {
        if (flags & TCP_FLAG_RST) == 0 {
            let rst_seq = if (flags & TCP_FLAG_ACK) != 0 { ack } else { 0 };
            let rst_ack = seq.wrapping_add(payload_len as u32);
            send_tcp_rst(&src_mac, &src_ip, dst_port, src_port, rst_seq, rst_ack, (flags & TCP_FLAG_ACK) == 0);
        }
        return;
    };

    // Handle RST.
    if (flags & TCP_FLAG_RST) != 0 {
        let c = &mut st.conns[idx];
        if !c.accepted || c.app_closed {
            c.reset();
        } else {
            c.rst_rcvd = true;
            c.state = TcpState::CloseWait;
            c.peer_fin = true;
            st.dirty = true;
        }
        return;
    }

    let c = &mut st.conns[idx];

    if c.state == TcpState::SynRcvd {
        if (flags & TCP_FLAG_ACK) != 0 && ack == c.snd_nxt {
            c.snd_una = ack;
            c.state = TcpState::Established;
            c.retries = 0;
            st.dirty = true;
            if payload_len > 0 || (flags & TCP_FLAG_FIN) != 0 {
                process_in_order_rx(idx, seq, flags, payload_off, payload_len);
            }
        }
        return;
    }

    // Advance send window on ACK.
    if (flags & TCP_FLAG_ACK) != 0 {
        let acked = ack.wrapping_sub(c.snd_una) as usize;
        if acked > 0 && acked <= c.tx_sent {
            let new_len = c.tx_len - acked;
            for i in 0..new_len {
                c.tx_buf[i] = c.tx_buf[i + acked];
            }
            c.tx_len = new_len;
            c.tx_sent -= acked;
            c.snd_una = ack;
            c.retries = 0;
            st.dirty = true;
        } else if c.fin_sent && ack == c.send_seq_end() {
            c.tx_len = 0;
            c.tx_sent = 0;
            c.snd_una = ack;
            c.retries = 0;
            if c.state == TcpState::FinWait1 {
                c.state = TcpState::FinWait2;
                c.close_ms = now_ms;
            } else if c.state == TcpState::LastAck {
                c.reset();
                return;
            }
        }
    }

    // Process incoming data / FIN without holding an overlapping `&mut NetState` borrow.
    let cur_state = net_mut().conns[idx].state;
    match cur_state {
        TcpState::Established | TcpState::FinWait1 | TcpState::FinWait2 => {
            if payload_len > 0 || (flags & TCP_FLAG_FIN) != 0 {
                process_in_order_rx(idx, seq, flags, payload_off, payload_len);
            }
        }
        TcpState::CloseWait | TcpState::LastAck | TcpState::TimeWait => {
            if (flags & TCP_FLAG_FIN) != 0 {
                let c = &mut net_mut().conns[idx];
                tcp_send_ack(c);
            }
        }
        TcpState::Free | TcpState::SynRcvd => {}
    }

    // If FinWait1 saw both our FIN acked and peer FIN earlier:
    let c = &mut net_mut().conns[idx];
    if c.state == TcpState::FinWait1 && c.fin_sent && c.snd_una == c.send_seq_end() {
        c.state = TcpState::FinWait2;
        c.close_ms = now_ms;
    }
}

fn process_in_order_rx(idx: usize, seq: u32, flags: u8, payload_off: usize, payload_len: usize) {
    let st = net_mut();
    let c = &mut st.conns[idx];
    let mut need_ack = false;

    if seq == c.peer_seq {
        if payload_len > 0 {
            let avail = TCP_RX_BUF.saturating_sub(c.rx_len);
            let take = payload_len.min(avail);
            if take > 0 {
                rx_copy_to_ram(payload_off, &mut c.rx_buf[c.rx_len..c.rx_len + take]);
                c.rx_len += take;
                c.peer_seq = c.peer_seq.wrapping_add(take as u32);
                st.dirty = true;
            }
            need_ack = true;
        }
        if (flags & TCP_FLAG_FIN) != 0 && payload_len <= TCP_RX_BUF {
            let expected_fin_seq = seq.wrapping_add(payload_len as u32);
            if c.peer_seq == expected_fin_seq {
                c.peer_seq = c.peer_seq.wrapping_add(1);
                c.peer_fin = true;
                need_ack = true;
                st.dirty = true;
                let now_ms = mmio::timer_now_ms() as u32;
                c.state = match c.state {
                    TcpState::Established => TcpState::CloseWait,
                    TcpState::FinWait1 | TcpState::FinWait2 => {
                        c.close_ms = now_ms;
                        TcpState::TimeWait
                    }
                    other => other,
                };
            }
        }
    } else {
        // Out-of-order or overlapping retransmission: send duplicate ACK so peer recovers.
        let diff = c.peer_seq.wrapping_sub(seq) as usize;
        if diff > 0 && diff < payload_len {
            let skip = diff;
            let remain = payload_len - skip;
            let avail = TCP_RX_BUF.saturating_sub(c.rx_len);
            let take = remain.min(avail);
            if take > 0 {
                rx_copy_to_ram(payload_off + skip, &mut c.rx_buf[c.rx_len..c.rx_len + take]);
                c.rx_len += take;
                c.peer_seq = c.peer_seq.wrapping_add(take as u32);
                st.dirty = true;
            }
        }
        need_ack = true;
    }

    if need_ack {
        tcp_send_ack(c);
    }
}

// --- IPv4 & Ethernet Dispatch ---

fn handle_ipv4(frame_len: usize, now_ms: u32) {
    if frame_len < ETH_HDR_LEN + IP_HDR_LEN {
        return;
    }
    let ip_off = ETH_HDR_LEN;
    let ver_ihl = rx_u8(ip_off);
    if (ver_ihl >> 4) != 4 {
        return;
    }
    let ihl = (ver_ihl & 0x0F) as usize;
    if ihl < 5 {
        return;
    }
    let ihl_bytes = ihl << 2;
    let total_len = rx_be16(ip_off + 2) as usize;
    if total_len < ihl_bytes || ETH_HDR_LEN + total_len > frame_len {
        return;
    }
    if (rx_be16(ip_off + 6) & 0x3FFF) != 0 {
        return;
    }
    if rx_be32(ip_off + 16) != GUEST_IP_BE {
        return;
    }
    if csum_fold16(csum_add_mmio_le(
        0,
        mmio::NIC_RX_BUF_BASE + ip_off as u32,
        ihl_bytes,
    )) != 0xFFFF
    {
        net_mut().rx_drops = net_mut().rx_drops.wrapping_add(1);
        return;
    }

    let proto = rx_u8(ip_off + 9);
    let l4_off = ip_off + ihl_bytes;
    let l4_len = total_len - ihl_bytes;
    match proto {
        IP_PROTO_ICMP => handle_icmp(l4_off, l4_len),
        IP_PROTO_UDP => handle_udp(l4_off, l4_len),
        IP_PROTO_TCP => handle_tcp(l4_off, l4_len, now_ms),
        _ => {}
    }
}

fn is_for_us(mac: &[u8; 6]) -> bool {
    let mut bcast = true;
    for i in 0..6 {
        let b = rx_u8(i);
        if b != 0xFF {
            bcast = false;
        }
        if b != mac[i] && !bcast {
            return false;
        }
    }
    if bcast {
        return true;
    }
    for i in 0..6 {
        if rx_u8(i) != mac[i] {
            return false;
        }
    }
    true
}

/// Non-blockingly drain pending NIC frames and drive TCP timers.
/// Returns `true` if any TCP socket event/state changed.
pub fn poll(now_ms: u32) -> bool {
    let st = net_mut();
    st.dirty = false;

    let mut processed = 0usize;
    while processed < MAX_FRAMES_PER_POLL {
        let status = mmio::read_u32(mmio::NIC_STATUS_ADDR);
        st.link_up = (status & mmio::NIC_STATUS_LINK_UP) != 0;
        if (status & mmio::NIC_STATUS_RX_READY) == 0 {
            break;
        }
        let frame_len = mmio::read_u32(mmio::NIC_RX_LEN_ADDR) as usize;
        if frame_len >= ETH_HDR_LEN && frame_len <= ETH_MAX_FRAME {
            st.rx_packets = st.rx_packets.wrapping_add(1);
            st.rx_bytes = st.rx_bytes.wrapping_add(frame_len as u32);
            let my_mac = st.mac;
            if is_for_us(&my_mac) {
                let et = rx_be16(12);
                if et == ETHERTYPE_ARP {
                    handle_arp(frame_len);
                } else if et == ETHERTYPE_IPV4 {
                    handle_ipv4(frame_len, now_ms);
                }
            }
        }
        mmio::write_u32(mmio::NIC_CMD_ADDR, mmio::NIC_CMD_RX_POP);
        processed += 1;
    }

    // Drive TCP retransmissions and close timeouts.
    for i in 0..MAX_CONNS {
        let state = st.conns[i].state;
        match state {
            TcpState::Free => {}
            TcpState::SynRcvd => {
                if now_ms.wrapping_sub(st.conns[i].last_tx_ms) >= TCP_RTX_MS {
                    if st.conns[i].retries >= TCP_MAX_RETRIES {
                        st.conns[i].reset();
                    } else {
                        let c = &mut st.conns[i];
                        c.retries += 1;
                        c.last_tx_ms = now_ms;
                        send_tcp_segment(
                            &c.peer_mac,
                            &c.peer_ip,
                            c.local_port,
                            c.peer_port,
                            c.snd_una,
                            c.peer_seq,
                            TCP_FLAG_SYN | TCP_FLAG_ACK,
                            c.rx_window(),
                            &[],
                        );
                    }
                }
            }
            TcpState::TimeWait => {
                if now_ms.wrapping_sub(st.conns[i].close_ms) >= TCP_TIME_WAIT_MS {
                    st.conns[i].reset();
                }
            }
            TcpState::FinWait1 | TcpState::FinWait2 | TcpState::LastAck => {
                if now_ms.wrapping_sub(st.conns[i].close_ms) >= TCP_CLOSE_TIMEOUT_MS {
                    st.conns[i].reset();
                } else if st.conns[i].tx_sent > 0
                    && now_ms.wrapping_sub(st.conns[i].last_tx_ms) >= TCP_RTX_MS
                {
                    let c = &mut st.conns[i];
                    if c.retries >= TCP_MAX_RETRIES {
                        c.reset();
                    } else {
                        c.retries += 1;
                        c.last_tx_ms = now_ms;
                        let chunk = c.tx_sent.min(TCP_MSS);
                        let mut flags = TCP_FLAG_PSH | TCP_FLAG_ACK;
                        if c.fin_sent && chunk == c.tx_sent {
                            flags |= TCP_FLAG_FIN;
                        }
                        send_tcp_segment(
                            &c.peer_mac,
                            &c.peer_ip,
                            c.local_port,
                            c.peer_port,
                            c.snd_una,
                            c.peer_seq,
                            flags,
                            c.rx_window(),
                            &c.tx_buf[..chunk],
                        );
                    }
                } else if st.conns[i].fin_sent
                    && st.conns[i].tx_sent == 0
                    && now_ms.wrapping_sub(st.conns[i].last_tx_ms) >= TCP_RTX_MS
                {
                    let c = &mut st.conns[i];
                    if c.retries >= TCP_MAX_RETRIES {
                        c.reset();
                    } else {
                        c.retries += 1;
                        c.last_tx_ms = now_ms;
                        send_tcp_segment(
                            &c.peer_mac,
                            &c.peer_ip,
                            c.local_port,
                            c.peer_port,
                            c.snd_una,
                            c.peer_seq,
                            TCP_FLAG_FIN | TCP_FLAG_ACK,
                            c.rx_window(),
                            &[],
                        );
                    }
                }
            }
            TcpState::Established | TcpState::CloseWait => {
                if st.conns[i].tx_sent > 0
                    && now_ms.wrapping_sub(st.conns[i].last_tx_ms) >= TCP_RTX_MS
                {
                    let c = &mut st.conns[i];
                    if c.retries >= TCP_MAX_RETRIES {
                        send_tcp_rst(
                            &c.peer_mac,
                            &c.peer_ip,
                            c.local_port,
                            c.peer_port,
                            c.snd_una,
                            c.peer_seq,
                            true,
                        );
                        if c.app_closed {
                            c.reset();
                        } else {
                            c.rst_rcvd = true;
                            c.peer_fin = true;
                            c.tx_len = 0;
                            c.tx_sent = 0;
                            st.dirty = true;
                        }
                    } else {
                        c.retries += 1;
                        c.last_tx_ms = now_ms;
                        let chunk = c.tx_sent.min(TCP_MSS);
                        send_tcp_segment(
                            &c.peer_mac,
                            &c.peer_ip,
                            c.local_port,
                            c.peer_port,
                            c.snd_una,
                            c.peer_seq,
                            TCP_FLAG_PSH | TCP_FLAG_ACK,
                            c.rx_window(),
                            &c.tx_buf[..chunk],
                        );
                    }
                }
            }
        }
    }

    st.dirty
}

// --- Socket & Raw Frame APIs ---

pub fn raw_rx_frame(buf: &mut [u8]) -> i32 {
    let status = mmio::read_u32(mmio::NIC_STATUS_ADDR);
    if (status & mmio::NIC_STATUS_RX_READY) == 0 {
        return navi_abi::ERR_AGAIN;
    }
    let frame_len = mmio::read_u32(mmio::NIC_RX_LEN_ADDR) as usize;
    if frame_len == 0 || frame_len > ETH_MAX_FRAME {
        mmio::write_u32(mmio::NIC_CMD_ADDR, mmio::NIC_CMD_RX_POP);
        return navi_abi::ERR_AGAIN;
    }
    if frame_len > buf.len() {
        return navi_abi::ERR_INVAL;
    }
    rx_copy_to_ram(0, &mut buf[..frame_len]);
    mmio::write_u32(mmio::NIC_CMD_ADDR, mmio::NIC_CMD_RX_POP);
    let st = net_mut();
    st.rx_packets = st.rx_packets.wrapping_add(1);
    st.rx_bytes = st.rx_bytes.wrapping_add(frame_len as u32);
    frame_len as i32
}

pub fn raw_tx_frame(data: &[u8]) -> i32 {
    if data.is_empty() || data.len() > ETH_MAX_FRAME {
        return navi_abi::ERR_INVAL;
    }
    ram_copy_to_tx(0, data);
    nic_send(data.len());
    data.len() as i32
}

pub fn tcp_listen(owner_pid: u32, port: u16) -> i32 {
    if port == 0 {
        return navi_abi::ERR_INVAL;
    }
    let st = net_mut();
    for l in &st.listeners {
        if l.used && l.port == port {
            return navi_abi::ERR_ADDRINUSE;
        }
    }
    for (i, l) in st.listeners.iter_mut().enumerate() {
        if !l.used {
            l.used = true;
            l.port = port;
            l.owner_pid = owner_pid;
            return LISTENER_HANDLE_BASE + i as i32;
        }
    }
    navi_abi::ERR_NO_SLOTS
}

#[inline(never)]
fn checked_handle_offset(handle: i32, base: i32, count: i32) -> Option<usize> {
    let h = core::hint::black_box(handle);
    if h < base {
        return None;
    }
    let off = core::hint::black_box(h - base);
    if off >= count {
        return None;
    }
    Some(off as usize)
}

#[inline(never)]
fn listener_idx(handle: i32) -> Option<usize> {
    checked_handle_offset(handle, LISTENER_HANDLE_BASE, MAX_LISTENERS as i32)
}

#[inline(never)]
fn conn_idx(handle: i32) -> Option<usize> {
    checked_handle_offset(handle, CONN_HANDLE_BASE, MAX_CONNS as i32)
}

pub fn tcp_accept(owner_pid: u32, handle: i32) -> i32 {
    let Some(lidx) = listener_idx(handle) else {
        return navi_abi::ERR_BADF;
    };
    let st = net_mut();
    if !st.listeners[lidx].used || st.listeners[lidx].owner_pid != owner_pid {
        return navi_abi::ERR_BADF;
    }
    for (i, c) in st.conns.iter_mut().enumerate() {
        if !c.accepted
            && c.listener_idx == lidx
            && matches!(c.state, TcpState::Established | TcpState::CloseWait)
        {
            c.accepted = true;
            c.owner_pid = owner_pid;
            return CONN_HANDLE_BASE + i as i32;
        }
    }
    navi_abi::ERR_AGAIN
}

pub fn tcp_recv(owner_pid: u32, handle: i32, buf: &mut [u8]) -> i32 {
    let Some(cidx) = conn_idx(handle) else {
        return navi_abi::ERR_BADF;
    };
    let st = net_mut();
    let c = &mut st.conns[cidx];
    if c.state == TcpState::Free || !c.accepted || c.owner_pid != owner_pid || c.app_closed {
        return navi_abi::ERR_BADF;
    }
    if c.rx_len > 0 {
        let take = buf.len().min(c.rx_len);
        buf[..take].copy_from_slice(&c.rx_buf[..take]);
        let rem = c.rx_len - take;
        for i in 0..rem {
            c.rx_buf[i] = c.rx_buf[i + take];
        }
        c.rx_len = rem;
        return take as i32;
    }
    if c.rst_rcvd {
        return navi_abi::ERR_CONNRESET;
    }
    if c.peer_fin {
        return 0;
    }
    navi_abi::ERR_AGAIN
}

pub fn tcp_send(owner_pid: u32, handle: i32, data: &[u8]) -> i32 {
    let Some(cidx) = conn_idx(handle) else {
        return navi_abi::ERR_BADF;
    };
    if data.is_empty() {
        return 0;
    }
    let st = net_mut();
    let c = &mut st.conns[cidx];
    if c.state == TcpState::Free || !c.accepted || c.owner_pid != owner_pid || c.app_closed {
        return navi_abi::ERR_BADF;
    }
    if c.rst_rcvd {
        return navi_abi::ERR_CONNRESET;
    }
    if !matches!(c.state, TcpState::Established | TcpState::CloseWait) {
        return navi_abi::ERR_NOTCONN;
    }
    let avail = TCP_TX_BUF.saturating_sub(c.tx_len);
    if avail == 0 {
        return navi_abi::ERR_AGAIN;
    }
    let take = data.len().min(avail);
    c.tx_buf[c.tx_len..c.tx_len + take].copy_from_slice(&data[..take]);
    c.tx_len += take;
    let now_ms = mmio::timer_now_ms() as u32;
    tcp_flush_tx(cidx, now_ms);
    take as i32
}

pub fn tcp_close(owner_pid: u32, handle: i32) -> i32 {
    let now_ms = mmio::timer_now_ms() as u32;
    if let Some(lidx) = listener_idx(handle) {
        let st = net_mut();
        if !st.listeners[lidx].used || st.listeners[lidx].owner_pid != owner_pid {
            return navi_abi::ERR_BADF;
        }
        st.listeners[lidx].used = false;
        st.listeners[lidx].port = 0;
        st.listeners[lidx].owner_pid = 0;
        for c in &mut st.conns {
            if !c.accepted && c.listener_idx == lidx && c.state != TcpState::Free {
                send_tcp_rst(
                    &c.peer_mac,
                    &c.peer_ip,
                    c.local_port,
                    c.peer_port,
                    c.snd_nxt,
                    c.peer_seq,
                    true,
                );
                c.reset();
            }
        }
        return navi_abi::ERR_OK;
    }
    if let Some(cidx) = conn_idx(handle) {
        let st = net_mut();
        let c = &mut st.conns[cidx];
        if c.state == TcpState::Free || !c.accepted || c.owner_pid != owner_pid {
            return navi_abi::ERR_BADF;
        }
        c.app_closed = true;
        if c.rst_rcvd || c.state == TcpState::SynRcvd {
            c.reset();
            return navi_abi::ERR_OK;
        }
        tcp_flush_tx(cidx, now_ms);
        return navi_abi::ERR_OK;
    }
    navi_abi::ERR_BADF
}

/// Automatically reclaim all TCP listeners and active connections owned by `pid`.
/// Connections already gracefully closed by the app (`app_closed == true`) remain in
/// `FinWait`/`LastAck` with `owner_pid = 0` so final response packets finish cleanly.
pub fn tcp_close_by_owner(pid: u32) {
    if pid == 0 {
        return;
    }
    let st = net_mut();
    for lidx in 0..MAX_LISTENERS {
        if st.listeners[lidx].used && st.listeners[lidx].owner_pid == pid {
            st.listeners[lidx].used = false;
            st.listeners[lidx].port = 0;
            st.listeners[lidx].owner_pid = 0;
        }
    }
    for c in &mut st.conns {
        if c.state == TcpState::Free || c.owner_pid != pid {
            continue;
        }
        if c.app_closed
            && matches!(
                c.state,
                TcpState::FinWait1 | TcpState::FinWait2 | TcpState::LastAck | TcpState::TimeWait
            )
        {
            c.owner_pid = 0;
            continue;
        }
        send_tcp_rst(
            &c.peer_mac,
            &c.peer_ip,
            c.local_port,
            c.peer_port,
            c.snd_nxt,
            c.peer_seq,
            true,
        );
        c.reset();
    }
}

/// Return `true` if any TCP listener or connection owned by `pid` has pending events
/// (ready connection to accept, buffered RX bytes, peer EOF, or reset).
pub fn owner_has_pending_event(pid: u32) -> bool {
    let st = net_mut();
    for c in &st.conns {
        if c.state == TcpState::Free || c.owner_pid != pid {
            continue;
        }
        if !c.accepted && matches!(c.state, TcpState::Established | TcpState::CloseWait) {
            return true;
        }
        if c.accepted && !c.app_closed && (c.rx_len > 0 || c.peer_fin || c.rst_rcvd) {
            return true;
        }
    }
    false
}
