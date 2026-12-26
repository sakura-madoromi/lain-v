//! Virtual Ethernet frame NIC (`LainVNetNic`), MMIO register/buffer decoding,
//! RFC 1071 checksum helpers, and zero-dependency host network backends.

use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::soc::SocError;

// =============================================================================
// MMIO Address Map (must match guest firmware net_mmio.h verbatim)
// =============================================================================

pub const NIC_STATUS_ADDR: u32 = 0x1000_0100;
pub const NIC_RX_LEN_ADDR: u32 = 0x1000_0104;
pub const NIC_TX_LEN_ADDR: u32 = 0x1000_0108;
pub const NIC_CMD_ADDR: u32 = 0x1000_010C;
pub const NIC_MAC_LO_ADDR: u32 = 0x1000_0110;
pub const NIC_MAC_HI_ADDR: u32 = 0x1000_0114;
pub const NIC_WAIT_RX_ADDR: u32 = 0x1000_0118;
pub const NIC_RX_PKTS_ADDR: u32 = 0x1000_011C;
pub const NIC_TX_PKTS_ADDR: u32 = 0x1000_0120;

pub const SYS_UPTIME_MS_ADDR: u32 = 0x1000_0200;
pub const SYS_CYCLES_LO_ADDR: u32 = 0x1000_0204;
pub const SYS_WINDOWS_LO_ADDR: u32 = 0x1000_0208;
pub const SYS_MDU_OPS_LO_ADDR: u32 = 0x1000_020C;

pub const NIC_RX_BUF_BASE: u32 = 0x1000_1000;
pub const NIC_RX_BUF_SIZE: usize = 1536;
pub const NIC_TX_BUF_BASE: u32 = 0x1000_2000;
pub const NIC_TX_BUF_SIZE: usize = 1536;
pub const MAX_ETH_FRAME_LEN: usize = 1514;

pub const NIC_STATUS_RX_READY: u32 = 1 << 0;
pub const NIC_STATUS_TX_READY: u32 = 1 << 1;
pub const NIC_STATUS_LINK_UP: u32 = 1 << 2;

pub const NIC_CMD_TX_SEND: u32 = 1;
pub const NIC_CMD_RX_POP: u32 = 2;

pub const DEFAULT_GUEST_MAC: [u8; 6] = [0x02, 0x4C, 0x41, 0x49, 0x4E, 0x01];
pub const DEFAULT_GATEWAY_MAC: [u8; 6] = [0x02, 0x4C, 0x41, 0x49, 0x4E, 0xFE];
pub const DEFAULT_GUEST_IP: [u8; 4] = [10, 0, 2, 15];
pub const DEFAULT_GATEWAY_IP: [u8; 4] = [10, 0, 2, 2];

const ETH_TYPE_IPV4: u16 = 0x0800;
const ETH_TYPE_ARP: u16 = 0x0806;

const IP_PROTO_ICMP: u8 = 1;
const IP_PROTO_TCP: u8 = 6;
const IP_PROTO_UDP: u8 = 17;

const TCP_FLAG_FIN: u8 = 0x01;
const TCP_FLAG_SYN: u8 = 0x02;
const TCP_FLAG_RST: u8 = 0x04;
const TCP_FLAG_PSH: u8 = 0x08;
const TCP_FLAG_ACK: u8 = 0x10;

// =============================================================================
// NetBackend Trait
// =============================================================================

pub trait NetBackend: Send {
    fn name(&self) -> &str;

    fn link_up(&self) -> bool {
        true
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>>;

    fn wait_frame(&mut self, timeout_ms: u32) -> Option<Vec<u8>> {
        if let Some(frame) = self.recv_frame() {
            return Some(frame);
        }
        if timeout_ms > 0 {
            thread::sleep(Duration::from_millis(timeout_ms.min(50) as u64));
            return self.recv_frame();
        }
        None
    }

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()>;

    fn summary(&self) -> Option<String> {
        None
    }

    /// Optional pass/fail result for self-test backends (`None` if not applicable).
    fn passed(&self) -> Option<bool> {
        None
    }

    /// Attach the SoC's unified event notifier so asynchronous backends can wake `EVT_WAIT` immediately.
    fn set_event_notifier(&mut self, _notifier: Option<crate::soc::EventNotifier>) {}

    /// Returns `true` if this backend notifies the attached `EventNotifier` on RX arrival.
    fn notifies_event_hub(&self) -> bool {
        false
    }
}

impl NetBackend for Box<dyn NetBackend> {
    fn name(&self) -> &str {
        (**self).name()
    }

    fn link_up(&self) -> bool {
        (**self).link_up()
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>> {
        (**self).recv_frame()
    }

    fn wait_frame(&mut self, timeout_ms: u32) -> Option<Vec<u8>> {
        (**self).wait_frame(timeout_ms)
    }

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        (**self).send_frame(frame)
    }

    fn summary(&self) -> Option<String> {
        (**self).summary()
    }

    fn passed(&self) -> Option<bool> {
        (**self).passed()
    }

    fn set_event_notifier(&mut self, notifier: Option<crate::soc::EventNotifier>) {
        (**self).set_event_notifier(notifier);
    }

    fn notifies_event_hub(&self) -> bool {
        (**self).notifies_event_hub()
    }
}

// =============================================================================
// NullNetBackend
// =============================================================================

#[derive(Debug, Default)]
pub struct NullNetBackend;

impl NetBackend for NullNetBackend {
    fn name(&self) -> &str {
        "null"
    }

    fn link_up(&self) -> bool {
        false
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>> {
        None
    }

    fn wait_frame(&mut self, _timeout_ms: u32) -> Option<Vec<u8>> {
        None
    }

    fn send_frame(&mut self, _frame: &[u8]) -> io::Result<()> {
        Ok(())
    }
}

// =============================================================================
// LainVNetNic MMIO Device
// =============================================================================

pub struct LainVNetNic {
    mac: [u8; 6],
    rx_buf: [u8; NIC_RX_BUF_SIZE],
    tx_buf: [u8; NIC_TX_BUF_SIZE],
    rx_len: usize,
    rx_ready: bool,
    tx_len: u32,
    pub rx_pkts: u64,
    pub tx_pkts: u64,
    backend: Box<dyn NetBackend>,
    last_tx_error: Option<String>,
}

impl fmt::Debug for LainVNetNic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LainVNetNic")
            .field("mac", &self.mac)
            .field("rx_len", &self.rx_len)
            .field("rx_ready", &self.rx_ready)
            .field("tx_len", &self.tx_len)
            .field("rx_pkts", &self.rx_pkts)
            .field("tx_pkts", &self.tx_pkts)
            .field("backend", &self.backend.name())
            .finish()
    }
}

impl Default for LainVNetNic {
    fn default() -> Self {
        Self::new()
    }
}

impl LainVNetNic {
    pub fn new() -> Self {
        Self {
            mac: DEFAULT_GUEST_MAC,
            rx_buf: [0u8; NIC_RX_BUF_SIZE],
            tx_buf: [0u8; NIC_TX_BUF_SIZE],
            rx_len: 0,
            rx_ready: false,
            tx_len: 0,
            rx_pkts: 0,
            tx_pkts: 0,
            backend: Box::new(NullNetBackend),
            last_tx_error: None,
        }
    }

    pub fn set_mac(&mut self, mac: [u8; 6]) {
        self.mac = mac;
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    pub fn attach_backend(&mut self, backend: Box<dyn NetBackend>) {
        self.backend = backend;
    }

    pub fn backend(&self) -> &dyn NetBackend {
        self.backend.as_ref()
    }

    pub fn backend_mut(&mut self) -> &mut dyn NetBackend {
        self.backend.as_mut()
    }

    pub fn backend_summary(&self) -> Option<String> {
        self.backend.summary()
    }

    pub fn backend_passed(&self) -> Option<bool> {
        self.backend.passed()
    }

    pub fn backend_notifies_event_hub(&self) -> bool {
        self.backend.notifies_event_hub()
    }

    pub fn set_event_notifier(&mut self, notifier: Option<crate::soc::EventNotifier>) {
        self.backend.set_event_notifier(notifier);
    }

    pub fn poll_rx_ready(&mut self) -> bool {
        if !self.rx_ready {
            self.try_latch_rx();
        }
        self.rx_ready
    }

    pub fn is_rx_ready_peek(&self) -> bool {
        self.rx_ready
    }

    pub fn last_tx_error(&self) -> Option<&str> {
        self.last_tx_error.as_deref()
    }

    /// Clear latched buffers and counters while preserving the attached backend.
    pub fn reset_state(&mut self) {
        self.rx_buf.fill(0);
        self.tx_buf.fill(0);
        self.rx_len = 0;
        self.rx_ready = false;
        self.tx_len = 0;
        self.rx_pkts = 0;
        self.tx_pkts = 0;
        self.last_tx_error = None;
    }

    fn latch_frame(&mut self, frame: Vec<u8>) {
        if frame.is_empty() || frame.len() > MAX_ETH_FRAME_LEN {
            return;
        }
        self.rx_buf[..frame.len()].copy_from_slice(&frame);
        self.rx_len = frame.len();
        self.rx_ready = true;
        self.rx_pkts += 1;
    }

    fn try_latch_rx(&mut self) {
        if self.rx_ready {
            return;
        }
        if let Some(frame) = self.backend.recv_frame() {
            self.latch_frame(frame);
        }
    }

    pub fn wait_rx(&mut self, timeout_ms: u32) {
        if self.rx_ready {
            return;
        }
        if let Some(frame) = self.backend.recv_frame() {
            self.latch_frame(frame);
            return;
        }
        if let Some(frame) = self.backend.wait_frame(timeout_ms) {
            self.latch_frame(frame);
        }
    }

    fn status_reg(&mut self) -> u32 {
        if !self.rx_ready {
            self.try_latch_rx();
        }
        let mut status = NIC_STATUS_TX_READY;
        if self.rx_ready {
            status |= NIC_STATUS_RX_READY;
        }
        if self.backend.link_up() {
            status |= NIC_STATUS_LINK_UP;
        }
        status
    }

    pub fn is_rx_buf_addr(addr: u32) -> bool {
        let base = NIC_RX_BUF_BASE;
        addr >= base && addr < base + NIC_RX_BUF_SIZE as u32
    }

    pub fn is_tx_buf_addr(addr: u32) -> bool {
        let base = NIC_TX_BUF_BASE;
        addr >= base && addr < base + NIC_TX_BUF_SIZE as u32
    }

    pub fn read_reg_u32(&mut self, addr: u32) -> Option<Result<u32, SocError>> {
        match addr {
            NIC_STATUS_ADDR => Some(Ok(self.status_reg())),
            NIC_RX_LEN_ADDR => Some(Ok(if self.rx_ready { self.rx_len as u32 } else { 0 })),
            NIC_TX_LEN_ADDR => Some(Ok(self.tx_len)),
            NIC_CMD_ADDR => Some(Ok(0)),
            NIC_MAC_LO_ADDR => Some(Ok(u32::from_le_bytes([
                self.mac[0],
                self.mac[1],
                self.mac[2],
                self.mac[3],
            ]))),
            NIC_MAC_HI_ADDR => Some(Ok(u16::from_le_bytes([self.mac[4], self.mac[5]]) as u32)),
            NIC_WAIT_RX_ADDR => Some(Ok(0)),
            NIC_RX_PKTS_ADDR => Some(Ok(self.rx_pkts as u32)),
            NIC_TX_PKTS_ADDR => Some(Ok(self.tx_pkts as u32)),
            _ => None,
        }
    }

    /// Pure side-effect-free peek of NIC registers (never pulls frames from the backend).
    pub fn read_reg_u32_peek(&self, addr: u32) -> Option<Result<u32, SocError>> {
        match addr {
            NIC_STATUS_ADDR => {
                let mut status = NIC_STATUS_TX_READY;
                if self.rx_ready {
                    status |= NIC_STATUS_RX_READY;
                }
                if self.backend.link_up() {
                    status |= NIC_STATUS_LINK_UP;
                }
                Some(Ok(status))
            }
            NIC_RX_LEN_ADDR => Some(Ok(if self.rx_ready { self.rx_len as u32 } else { 0 })),
            NIC_TX_LEN_ADDR => Some(Ok(self.tx_len)),
            NIC_CMD_ADDR => Some(Ok(0)),
            NIC_MAC_LO_ADDR => Some(Ok(u32::from_le_bytes([
                self.mac[0],
                self.mac[1],
                self.mac[2],
                self.mac[3],
            ]))),
            NIC_MAC_HI_ADDR => Some(Ok(u16::from_le_bytes([self.mac[4], self.mac[5]]) as u32)),
            NIC_WAIT_RX_ADDR => Some(Ok(0)),
            NIC_RX_PKTS_ADDR => Some(Ok(self.rx_pkts as u32)),
            NIC_TX_PKTS_ADDR => Some(Ok(self.tx_pkts as u32)),
            _ => None,
        }
    }

    pub fn write_reg_u32(&mut self, addr: u32, val: u32) -> Option<Result<(), SocError>> {
        match addr {
            NIC_TX_LEN_ADDR => {
                self.tx_len = val;
                Some(Ok(()))
            }
            NIC_CMD_ADDR => {
                match val {
                    NIC_CMD_TX_SEND => {
                        let len = self.tx_len as usize;
                        if len > 0 && len <= MAX_ETH_FRAME_LEN {
                            self.tx_pkts += 1;
                            if let Err(e) = self.backend.send_frame(&self.tx_buf[..len]) {
                                self.last_tx_error = Some(e.to_string());
                            }
                        }
                    }
                    NIC_CMD_RX_POP => {
                        self.rx_ready = false;
                        self.rx_len = 0;
                        self.try_latch_rx();
                    }
                    _ => {}
                }
                Some(Ok(()))
            }
            NIC_WAIT_RX_ADDR => {
                self.wait_rx(val);
                Some(Ok(()))
            }
            NIC_STATUS_ADDR | NIC_RX_LEN_ADDR | NIC_MAC_LO_ADDR | NIC_MAC_HI_ADDR
            | NIC_RX_PKTS_ADDR | NIC_TX_PKTS_ADDR => Some(Ok(())),
            _ => None,
        }
    }

    pub fn read_buf_u8(&self, addr: u32) -> Result<u8, SocError> {
        if let Some(off) = buf_offset(addr, NIC_RX_BUF_BASE, NIC_RX_BUF_SIZE, 1) {
            return Ok(self.rx_buf[off]);
        }
        if let Some(off) = buf_offset(addr, NIC_TX_BUF_BASE, NIC_TX_BUF_SIZE, 1) {
            return Ok(self.tx_buf[off]);
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 1 })
    }

    pub fn read_buf_u16(&self, addr: u32) -> Result<u16, SocError> {
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        if let Some(off) = buf_offset(addr, NIC_RX_BUF_BASE, NIC_RX_BUF_SIZE, 2) {
            return Ok(u16::from_le_bytes([self.rx_buf[off], self.rx_buf[off + 1]]));
        }
        if let Some(off) = buf_offset(addr, NIC_TX_BUF_BASE, NIC_TX_BUF_SIZE, 2) {
            return Ok(u16::from_le_bytes([self.tx_buf[off], self.tx_buf[off + 1]]));
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 2 })
    }

    pub fn read_buf_u32(&self, addr: u32) -> Result<u32, SocError> {
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        if let Some(off) = buf_offset(addr, NIC_RX_BUF_BASE, NIC_RX_BUF_SIZE, 4) {
            return Ok(u32::from_le_bytes([
                self.rx_buf[off],
                self.rx_buf[off + 1],
                self.rx_buf[off + 2],
                self.rx_buf[off + 3],
            ]));
        }
        if let Some(off) = buf_offset(addr, NIC_TX_BUF_BASE, NIC_TX_BUF_SIZE, 4) {
            return Ok(u32::from_le_bytes([
                self.tx_buf[off],
                self.tx_buf[off + 1],
                self.tx_buf[off + 2],
                self.tx_buf[off + 3],
            ]));
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 4 })
    }

    pub fn write_buf_u8(&mut self, addr: u32, val: u8) -> Result<(), SocError> {
        if let Some(off) = buf_offset(addr, NIC_TX_BUF_BASE, NIC_TX_BUF_SIZE, 1) {
            self.tx_buf[off] = val;
            return Ok(());
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 1 })
    }

    pub fn write_buf_u16(&mut self, addr: u32, val: u16) -> Result<(), SocError> {
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        if let Some(off) = buf_offset(addr, NIC_TX_BUF_BASE, NIC_TX_BUF_SIZE, 2) {
            let b = val.to_le_bytes();
            self.tx_buf[off..off + 2].copy_from_slice(&b);
            return Ok(());
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 2 })
    }

    pub fn write_buf_u32(&mut self, addr: u32, val: u32) -> Result<(), SocError> {
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        if let Some(off) = buf_offset(addr, NIC_TX_BUF_BASE, NIC_TX_BUF_SIZE, 4) {
            let b = val.to_le_bytes();
            self.tx_buf[off..off + 4].copy_from_slice(&b);
            return Ok(());
        }
        Err(SocError::MemoryOutOfBounds { addr, size: 4 })
    }
}

#[inline]
fn buf_offset(addr: u32, base: u32, size: usize, width: usize) -> Option<usize> {
    let rel = addr.checked_sub(base)? as usize;
    if rel.checked_add(width)? <= size {
        Some(rel)
    } else {
        None
    }
}

// =============================================================================
// RFC 1071 Checksum & L2/L3/L4 Frame Builders
// =============================================================================

#[inline]
fn sum_bytes_be16(mut sum: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(2);
    for c in &mut chunks {
        sum += u16::from_be_bytes([c[0], c[1]]) as u32;
    }
    if let Some(&last) = chunks.remainder().first() {
        sum += (last as u32) << 8;
    }
    sum
}

#[inline]
fn fold_checksum(mut sum: u32) -> u16 {
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    (!sum) as u16
}

/// Standard RFC 1071 ones'-complement internet checksum.
pub fn internet_checksum(data: &[u8]) -> u16 {
    fold_checksum(sum_bytes_be16(0, data))
}

pub fn ipv4_header_checksum(hdr: &[u8]) -> u16 {
    internet_checksum(hdr)
}

pub fn verify_ipv4_checksum(hdr: &[u8]) -> bool {
    if hdr.len() < 20 {
        return false;
    }
    let ihl = ((hdr[0] & 0x0F) as usize) * 4;
    if ihl < 20 || hdr.len() < ihl {
        return false;
    }
    internet_checksum(&hdr[..ihl]) == 0
}

/// RFC 768 / RFC 793 pseudo-header checksum over IPv4 src, dst, proto, and segment bytes.
pub fn transport_pseudo_checksum(
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    proto: u8,
    segment: &[u8],
) -> u16 {
    let mut sum = 0u32;
    sum = sum_bytes_be16(sum, &src_ip);
    sum = sum_bytes_be16(sum, &dst_ip);
    sum += proto as u32;
    sum += segment.len() as u32;
    sum = sum_bytes_be16(sum, segment);
    fold_checksum(sum)
}

pub fn build_eth_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    ethertype: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut frame = Vec::with_capacity(14 + payload.len());
    frame.extend_from_slice(&dst_mac);
    frame.extend_from_slice(&src_mac);
    frame.extend_from_slice(&ethertype.to_be_bytes());
    frame.extend_from_slice(payload);
    frame
}

pub fn build_arp_request(src_mac: [u8; 6], src_ip: [u8; 4], target_ip: [u8; 4]) -> Vec<u8> {
    let mut arp = [0u8; 28];
    arp[0..2].copy_from_slice(&1u16.to_be_bytes()); // HTYPE = Ethernet
    arp[2..4].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes()); // PTYPE = IPv4
    arp[4] = 6; // HLEN
    arp[5] = 4; // PLEN
    arp[6..8].copy_from_slice(&1u16.to_be_bytes()); // OPER = Request
    arp[8..14].copy_from_slice(&src_mac);
    arp[14..18].copy_from_slice(&src_ip);
    arp[18..24].copy_from_slice(&[0u8; 6]);
    arp[24..28].copy_from_slice(&target_ip);
    build_eth_frame([0xFF; 6], src_mac, ETH_TYPE_ARP, &arp)
}

pub fn build_arp_reply(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
) -> Vec<u8> {
    let mut arp = [0u8; 28];
    arp[0..2].copy_from_slice(&1u16.to_be_bytes());
    arp[2..4].copy_from_slice(&ETH_TYPE_IPV4.to_be_bytes());
    arp[4] = 6;
    arp[5] = 4;
    arp[6..8].copy_from_slice(&2u16.to_be_bytes()); // OPER = Reply
    arp[8..14].copy_from_slice(&src_mac);
    arp[14..18].copy_from_slice(&src_ip);
    arp[18..24].copy_from_slice(&dst_mac);
    arp[24..28].copy_from_slice(&dst_ip);
    build_eth_frame(dst_mac, src_mac, ETH_TYPE_ARP, &arp)
}

pub fn build_ipv4_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    proto: u8,
    ip_id: u16,
    payload: &[u8],
) -> Vec<u8> {
    let total_len = (20 + payload.len()) as u16;
    let mut ip = Vec::with_capacity(total_len as usize);
    let mut hdr = [0u8; 20];
    hdr[0] = 0x45; // v4, IHL=5
    hdr[1] = 0; // DSCP/ECN
    hdr[2..4].copy_from_slice(&total_len.to_be_bytes());
    hdr[4..6].copy_from_slice(&ip_id.to_be_bytes());
    hdr[6..8].copy_from_slice(&0u16.to_be_bytes()); // flags/frag
    hdr[8] = 64; // TTL
    hdr[9] = proto;
    hdr[12..16].copy_from_slice(&src_ip);
    hdr[16..20].copy_from_slice(&dst_ip);
    let csum = ipv4_header_checksum(&hdr);
    hdr[10..12].copy_from_slice(&csum.to_be_bytes());
    ip.extend_from_slice(&hdr);
    ip.extend_from_slice(payload);
    build_eth_frame(dst_mac, src_mac, ETH_TYPE_IPV4, &ip)
}

#[allow(clippy::too_many_arguments)]
pub fn build_icmp_echo_request(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    ip_id: u16,
    id: u16,
    seq: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut icmp = Vec::with_capacity(8 + payload.len());
    icmp.push(8); // Echo Request
    icmp.push(0); // Code
    icmp.extend_from_slice(&[0, 0]); // Checksum placeholder
    icmp.extend_from_slice(&id.to_be_bytes());
    icmp.extend_from_slice(&seq.to_be_bytes());
    icmp.extend_from_slice(payload);
    let csum = internet_checksum(&icmp);
    icmp[2..4].copy_from_slice(&csum.to_be_bytes());
    build_ipv4_frame(dst_mac, src_mac, src_ip, dst_ip, IP_PROTO_ICMP, ip_id, &icmp)
}

#[allow(clippy::too_many_arguments)]
pub fn build_udp_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    src_port: u16,
    dst_port: u16,
    ip_id: u16,
    payload: &[u8],
) -> Vec<u8> {
    let udp_len = (8 + payload.len()) as u16;
    let mut udp = Vec::with_capacity(udp_len as usize);
    udp.extend_from_slice(&src_port.to_be_bytes());
    udp.extend_from_slice(&dst_port.to_be_bytes());
    udp.extend_from_slice(&udp_len.to_be_bytes());
    udp.extend_from_slice(&[0, 0]); // Checksum placeholder
    udp.extend_from_slice(payload);
    let mut csum = transport_pseudo_checksum(src_ip, dst_ip, IP_PROTO_UDP, &udp);
    if csum == 0 {
        csum = 0xFFFF;
    }
    udp[6..8].copy_from_slice(&csum.to_be_bytes());
    build_ipv4_frame(dst_mac, src_mac, src_ip, dst_ip, IP_PROTO_UDP, ip_id, &udp)
}

#[allow(clippy::too_many_arguments)]
pub fn build_tcp_frame(
    dst_mac: [u8; 6],
    src_mac: [u8; 6],
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    window: u16,
    ip_id: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut tcp = Vec::with_capacity(20 + payload.len());
    tcp.extend_from_slice(&src_port.to_be_bytes());
    tcp.extend_from_slice(&dst_port.to_be_bytes());
    tcp.extend_from_slice(&seq.to_be_bytes());
    tcp.extend_from_slice(&ack.to_be_bytes());
    tcp.push(5 << 4); // data offset = 20 bytes
    tcp.push(flags);
    tcp.extend_from_slice(&window.to_be_bytes());
    tcp.extend_from_slice(&[0, 0]); // checksum placeholder
    tcp.extend_from_slice(&[0, 0]); // urgent pointer
    tcp.extend_from_slice(payload);
    let csum = transport_pseudo_checksum(src_ip, dst_ip, IP_PROTO_TCP, &tcp);
    tcp[16..18].copy_from_slice(&csum.to_be_bytes());
    build_ipv4_frame(dst_mac, src_mac, src_ip, dst_ip, IP_PROTO_TCP, ip_id, &tcp)
}

// =============================================================================
// Internal Frame Parser Helpers
// =============================================================================

struct ParsedIpv4<'a> {
    src_ip: [u8; 4],
    dst_ip: [u8; 4],
    proto: u8,
    payload: &'a [u8],
    header_ok: bool,
}

fn parse_eth(frame: &[u8]) -> Option<([u8; 6], [u8; 6], u16, &[u8])> {
    if frame.len() < 14 {
        return None;
    }
    let mut dst = [0u8; 6];
    let mut src = [0u8; 6];
    dst.copy_from_slice(&frame[0..6]);
    src.copy_from_slice(&frame[6..12]);
    let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
    Some((dst, src, ethertype, &frame[14..]))
}

fn parse_ipv4(pkt: &[u8]) -> Option<ParsedIpv4<'_>> {
    if pkt.len() < 20 {
        return None;
    }
    let ver = pkt[0] >> 4;
    let ihl = ((pkt[0] & 0x0F) as usize) * 4;
    if ver != 4 || ihl < 20 || pkt.len() < ihl {
        return None;
    }
    let total_len = u16::from_be_bytes([pkt[2], pkt[3]]) as usize;
    if total_len < ihl || pkt.len() < total_len {
        return None;
    }
    let mut src_ip = [0u8; 4];
    let mut dst_ip = [0u8; 4];
    src_ip.copy_from_slice(&pkt[12..16]);
    dst_ip.copy_from_slice(&pkt[16..20]);
    Some(ParsedIpv4 {
        src_ip,
        dst_ip,
        proto: pkt[9],
        payload: &pkt[ihl..total_len],
        header_ok: internet_checksum(&pkt[..ihl]) == 0,
    })
}

struct ParsedTcp<'a> {
    src_port: u16,
    dst_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    payload: &'a [u8],
}

fn parse_tcp(seg: &[u8]) -> Option<ParsedTcp<'_>> {
    if seg.len() < 20 {
        return None;
    }
    let data_off = ((seg[12] >> 4) as usize) * 4;
    if data_off < 20 || seg.len() < data_off {
        return None;
    }
    Some(ParsedTcp {
        src_port: u16::from_be_bytes([seg[0], seg[1]]),
        dst_port: u16::from_be_bytes([seg[2], seg[3]]),
        seq: u32::from_be_bytes([seg[4], seg[5], seg[6], seg[7]]),
        ack: u32::from_be_bytes([seg[8], seg[9], seg[10], seg[11]]),
        flags: seg[13],
        payload: &seg[data_off..],
    })
}

// =============================================================================
// PcapTapWrapper (libpcap LINKTYPE_ETHERNET = 1)
// =============================================================================

pub struct PcapTapWrapper<B: NetBackend> {
    inner: B,
    writer: BufWriter<File>,
    path: PathBuf,
    packets: u64,
}

impl<B: NetBackend> PcapTapWrapper<B> {
    pub fn new(inner: B, path: impl AsRef<Path>) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::create(&path_buf)?;
        let mut writer = BufWriter::new(file);
        // Standard libpcap global header (little-endian, microsecond precision, Ethernet)
        writer.write_all(&0xA1B2_C3D4u32.to_le_bytes())?;
        writer.write_all(&2u16.to_le_bytes())?; // version_major
        writer.write_all(&4u16.to_le_bytes())?; // version_minor
        writer.write_all(&0i32.to_le_bytes())?; // thiszone
        writer.write_all(&0u32.to_le_bytes())?; // sigfigs
        writer.write_all(&65535u32.to_le_bytes())?; // snaplen
        writer.write_all(&1u32.to_le_bytes())?; // LINKTYPE_ETHERNET
        writer.flush()?;
        Ok(Self {
            inner,
            writer,
            path: path_buf,
            packets: 0,
        })
    }

    pub fn packet_count(&self) -> u64 {
        self.packets
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn inner(&self) -> &B {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut B {
        &mut self.inner
    }

    fn record_frame(&mut self, frame: &[u8]) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let ts_sec = now.as_secs() as u32;
        let ts_usec = now.subsec_micros();
        let len = frame.len() as u32;
        let _ = self.writer.write_all(&ts_sec.to_le_bytes());
        let _ = self.writer.write_all(&ts_usec.to_le_bytes());
        let _ = self.writer.write_all(&len.to_le_bytes());
        let _ = self.writer.write_all(&len.to_le_bytes());
        let _ = self.writer.write_all(frame);
        let _ = self.writer.flush();
        self.packets += 1;
    }
}

impl<B: NetBackend> NetBackend for PcapTapWrapper<B> {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn link_up(&self) -> bool {
        self.inner.link_up()
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>> {
        let frame = self.inner.recv_frame()?;
        self.record_frame(&frame);
        Some(frame)
    }

    fn wait_frame(&mut self, timeout_ms: u32) -> Option<Vec<u8>> {
        let frame = self.inner.wait_frame(timeout_ms)?;
        self.record_frame(&frame);
        Some(frame)
    }

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        self.record_frame(frame);
        self.inner.send_frame(frame)
    }

    fn summary(&self) -> Option<String> {
        let base = self.inner.summary();
        let pcap_line = format!(
            "PCAP capture: {} ({} frames written)",
            self.path.display(),
            self.packets
        );
        match base {
            Some(s) => Some(format!("{s}\n{pcap_line}")),
            None => Some(pcap_line),
        }
    }

    fn passed(&self) -> Option<bool> {
        self.inner.passed()
    }

    fn set_event_notifier(&mut self, notifier: Option<crate::soc::EventNotifier>) {
        self.inner.set_event_notifier(notifier);
    }

    fn notifies_event_hub(&self) -> bool {
        self.inner.notifies_event_hub()
    }
}

// =============================================================================
// ScriptedNetBackend (Deterministic ARP -> ICMP -> UDP -> TCP/HTTP -> /quit)
// =============================================================================

#[derive(Debug, Clone)]
pub struct ScriptedStepResult {
    pub name: String,
    pub passed: bool,
    pub rtt_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct ScriptedNetReport {
    pub steps: Vec<ScriptedStepResult>,
    pub errors: Vec<String>,
    pub done: bool,
}

impl ScriptedNetReport {
    pub fn all_passed(&self) -> bool {
        self.done && self.errors.is_empty() && !self.steps.is_empty() && self.steps.iter().all(|s| s.passed)
    }

    pub fn format_summary(&self) -> String {
        let mut out = String::from("=== Scripted Network Self-Test Report ===\n");
        for step in &self.steps {
            let status = if step.passed { "PASS" } else { "FAIL" };
            out.push_str(&format!(
                "  [{status}] {:<20} {:>8.2} ms  {}\n",
                step.name, step.rtt_ms, step.detail
            ));
        }
        if !self.errors.is_empty() {
            out.push_str("Errors:\n");
            for err in &self.errors {
                out.push_str(&format!("  - {err}\n"));
            }
        }
        out.push_str(&format!(
            "Overall: {} (completed={})",
            if self.all_passed() { "PASS" } else { "FAIL" },
            self.done
        ));
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptPhase {
    ArpRequest,
    IcmpEcho,
    UdpEcho,
    TcpRootSynAck,
    TcpRootResponse,
    TcpQuitSynAck,
    TcpQuitResponse,
    Done,
}

pub struct ScriptedNetBackend {
    guest_mac: [u8; 6],
    host_mac: [u8; 6],
    guest_ip: [u8; 4],
    host_ip: [u8; 4],
    phase: ScriptPhase,
    rx_queue: VecDeque<Vec<u8>>,
    next_ip_id: u16,
    phase_start: Instant,
    icmp_id: u16,
    icmp_seq: u16,
    icmp_payload: Vec<u8>,
    udp_host_port: u16,
    udp_guest_port: u16,
    udp_payload: Vec<u8>,
    tcp_guest_port: u16,
    tcp_host_port: u16,
    tcp_host_seq: u32,
    tcp_guest_seq: u32,
    tcp_body: Vec<u8>,
    steps: Vec<ScriptedStepResult>,
    errors: Vec<String>,
}

impl Default for ScriptedNetBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptedNetBackend {
    pub fn new() -> Self {
        Self::with_addrs(
            DEFAULT_GUEST_MAC,
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
        )
    }

    pub fn with_addrs(
        guest_mac: [u8; 6],
        host_mac: [u8; 6],
        guest_ip: [u8; 4],
        host_ip: [u8; 4],
    ) -> Self {
        let mut backend = Self {
            guest_mac,
            host_mac,
            guest_ip,
            host_ip,
            phase: ScriptPhase::ArpRequest,
            rx_queue: VecDeque::new(),
            next_ip_id: 1,
            phase_start: Instant::now(),
            icmp_id: 0x4C56,
            icmp_seq: 1,
            icmp_payload: b"Lain-V neural ICMP ping payload 0123456789".to_vec(),
            udp_host_port: 40000,
            udp_guest_port: 9000,
            udp_payload: b"Hello from Lain-V host UDP!".to_vec(),
            tcp_guest_port: 80,
            tcp_host_port: 50001,
            tcp_host_seq: 0x2000_0001,
            tcp_guest_seq: 0,
            tcp_body: Vec::new(),
            steps: Vec::new(),
            errors: Vec::new(),
        };
        backend.enqueue_arp_request();
        backend
    }

    pub fn is_done(&self) -> bool {
        self.phase == ScriptPhase::Done
    }

    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    pub fn report(&self) -> ScriptedNetReport {
        ScriptedNetReport {
            steps: self.steps.clone(),
            errors: self.errors.clone(),
            done: self.phase == ScriptPhase::Done,
        }
    }

    pub fn all_passed(&self) -> bool {
        self.report().all_passed()
    }

    fn alloc_ip_id(&mut self) -> u16 {
        let id = self.next_ip_id;
        self.next_ip_id = self.next_ip_id.wrapping_add(1);
        id
    }

    fn record_pass(&mut self, name: &str, detail: String) {
        let rtt_ms = self.phase_start.elapsed().as_secs_f64() * 1e3;
        self.steps.push(ScriptedStepResult {
            name: name.to_string(),
            passed: true,
            rtt_ms,
            detail,
        });
    }

    fn record_fail(&mut self, name: &str, err: String) {
        let rtt_ms = self.phase_start.elapsed().as_secs_f64() * 1e3;
        self.steps.push(ScriptedStepResult {
            name: name.to_string(),
            passed: false,
            rtt_ms,
            detail: err.clone(),
        });
        self.errors.push(format!("{name}: {err}"));
    }

    fn enqueue_arp_request(&mut self) {
        self.phase_start = Instant::now();
        self.rx_queue
            .push_back(build_arp_request(self.host_mac, self.host_ip, self.guest_ip));
    }

    fn enqueue_icmp_ping(&mut self) {
        self.phase = ScriptPhase::IcmpEcho;
        self.phase_start = Instant::now();
        let ip_id = self.alloc_ip_id();
        self.rx_queue.push_back(build_icmp_echo_request(
            self.guest_mac,
            self.host_mac,
            self.host_ip,
            self.guest_ip,
            ip_id,
            self.icmp_id,
            self.icmp_seq,
            &self.icmp_payload,
        ));
    }

    fn enqueue_udp_echo(&mut self) {
        self.phase = ScriptPhase::UdpEcho;
        self.phase_start = Instant::now();
        let ip_id = self.alloc_ip_id();
        self.rx_queue.push_back(build_udp_frame(
            self.guest_mac,
            self.host_mac,
            self.host_ip,
            self.guest_ip,
            self.udp_host_port,
            self.udp_guest_port,
            ip_id,
            &self.udp_payload,
        ));
    }

    fn enqueue_tcp_syn(&mut self, host_port: u16, iss: u32, next_phase: ScriptPhase) {
        self.phase = next_phase;
        self.phase_start = Instant::now();
        self.tcp_host_port = host_port;
        self.tcp_host_seq = iss;
        self.tcp_guest_seq = 0;
        self.tcp_body.clear();
        let ip_id = self.alloc_ip_id();
        self.rx_queue.push_back(build_tcp_frame(
            self.guest_mac,
            self.host_mac,
            self.host_ip,
            self.guest_ip,
            host_port,
            self.tcp_guest_port,
            iss,
            0,
            TCP_FLAG_SYN,
            4096,
            ip_id,
            &[],
        ));
    }

    fn enqueue_tcp_http_request(&mut self, path: &str) {
        let req = format!(
            "GET {path} HTTP/1.0\r\nHost: {}.{}.{}.{}\r\nConnection: close\r\n\r\n",
            self.guest_ip[0], self.guest_ip[1], self.guest_ip[2], self.guest_ip[3]
        );
        let ack_id = self.alloc_ip_id();
        self.rx_queue.push_back(build_tcp_frame(
            self.guest_mac,
            self.host_mac,
            self.host_ip,
            self.guest_ip,
            self.tcp_host_port,
            self.tcp_guest_port,
            self.tcp_host_seq,
            self.tcp_guest_seq,
            TCP_FLAG_ACK,
            4096,
            ack_id,
            &[],
        ));
        let data_id = self.alloc_ip_id();
        self.rx_queue.push_back(build_tcp_frame(
            self.guest_mac,
            self.host_mac,
            self.host_ip,
            self.guest_ip,
            self.tcp_host_port,
            self.tcp_guest_port,
            self.tcp_host_seq,
            self.tcp_guest_seq,
            TCP_FLAG_PSH | TCP_FLAG_ACK,
            4096,
            data_id,
            req.as_bytes(),
        ));
        self.tcp_host_seq = self.tcp_host_seq.wrapping_add(req.len() as u32);
    }

    fn enqueue_tcp_final_ack(&mut self) {
        let ip_id = self.alloc_ip_id();
        self.rx_queue.push_back(build_tcp_frame(
            self.guest_mac,
            self.host_mac,
            self.host_ip,
            self.guest_ip,
            self.tcp_host_port,
            self.tcp_guest_port,
            self.tcp_host_seq,
            self.tcp_guest_seq,
            TCP_FLAG_ACK,
            4096,
            ip_id,
            &[],
        ));
    }

    fn handle_arp_phase(&mut self, frame: &[u8]) {
        let Some((_dst, src_mac, ethertype, payload)) = parse_eth(frame) else {
            self.record_fail("ARP", "frame shorter than Ethernet header".into());
            self.enqueue_icmp_ping();
            return;
        };
        if ethertype != ETH_TYPE_ARP || payload.len() < 28 {
            self.record_fail(
                "ARP",
                format!("expected ARP frame, got ethertype=0x{ethertype:04x} len={}", payload.len()),
            );
            self.enqueue_icmp_ping();
            return;
        }
        let op = u16::from_be_bytes([payload[6], payload[7]]);
        let sha = &payload[8..14];
        let spa = &payload[14..18];
        let tha = &payload[18..24];
        let tpa = &payload[24..28];
        if op == 2
            && src_mac == self.guest_mac
            && sha == self.guest_mac
            && spa == self.guest_ip
            && tha == self.host_mac
            && tpa == self.host_ip
        {
            self.record_pass(
                "ARP",
                format!(
                    "10.0.2.15 is at {:02X}:{:02X}:{:02X}:{:02X}:{:02X}:{:02X}",
                    sha[0], sha[1], sha[2], sha[3], sha[4], sha[5]
                ),
            );
        } else {
            self.record_fail(
                "ARP",
                format!("unexpected ARP reply fields: op={op} sha={sha:02x?} spa={spa:?} tha={tha:02x?} tpa={tpa:?}"),
            );
        }
        self.enqueue_icmp_ping();
    }

    fn handle_icmp_phase(&mut self, frame: &[u8]) {
        let Some((_dst, _src, ethertype, payload)) = parse_eth(frame) else {
            self.record_fail("ICMP Echo", "truncated Ethernet frame".into());
            self.enqueue_udp_echo();
            return;
        };
        if ethertype != ETH_TYPE_IPV4 {
            self.record_fail("ICMP Echo", format!("expected IPv4, got 0x{ethertype:04x}"));
            self.enqueue_udp_echo();
            return;
        }
        let Some(ip) = parse_ipv4(payload) else {
            self.record_fail("ICMP Echo", "invalid IPv4 packet".into());
            self.enqueue_udp_echo();
            return;
        };
        if !ip.header_ok {
            self.record_fail("ICMP Echo", "invalid IPv4 header checksum".into());
            self.enqueue_udp_echo();
            return;
        }
        if ip.proto != IP_PROTO_ICMP || ip.src_ip != self.guest_ip || ip.dst_ip != self.host_ip {
            self.record_fail(
                "ICMP Echo",
                format!("unexpected IPv4 header proto={} src={:?} dst={:?}", ip.proto, ip.src_ip, ip.dst_ip),
            );
            self.enqueue_udp_echo();
            return;
        }
        if ip.payload.len() < 8 {
            self.record_fail("ICMP Echo", "truncated ICMP packet".into());
            self.enqueue_udp_echo();
            return;
        }
        if internet_checksum(ip.payload) != 0 {
            self.record_fail("ICMP Echo", "invalid ICMP checksum".into());
            self.enqueue_udp_echo();
            return;
        }
        let icmp_type = ip.payload[0];
        let icmp_code = ip.payload[1];
        let id = u16::from_be_bytes([ip.payload[4], ip.payload[5]]);
        let seq = u16::from_be_bytes([ip.payload[6], ip.payload[7]]);
        let body = &ip.payload[8..];
        if icmp_type == 0
            && icmp_code == 0
            && id == self.icmp_id
            && seq == self.icmp_seq
            && body == self.icmp_payload.as_slice()
        {
            self.record_pass(
                "ICMP Echo",
                format!("seq={seq} bytes={} checksum=OK", body.len()),
            );
        } else {
            self.record_fail(
                "ICMP Echo",
                format!("mismatch type={icmp_type} code={icmp_code} id=0x{id:04x} seq={seq} len={}", body.len()),
            );
        }
        self.enqueue_udp_echo();
    }

    fn handle_udp_phase(&mut self, frame: &[u8]) {
        let Some((_dst, _src, ethertype, payload)) = parse_eth(frame) else {
            self.record_fail("UDP Echo", "truncated Ethernet frame".into());
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        };
        if ethertype != ETH_TYPE_IPV4 {
            self.record_fail("UDP Echo", format!("expected IPv4, got 0x{ethertype:04x}"));
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        }
        let Some(ip) = parse_ipv4(payload) else {
            self.record_fail("UDP Echo", "invalid IPv4 packet".into());
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        };
        if !ip.header_ok {
            self.record_fail("UDP Echo", "invalid IPv4 header checksum".into());
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        }
        if ip.proto != IP_PROTO_UDP || ip.payload.len() < 8 {
            self.record_fail("UDP Echo", "expected UDP segment".into());
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        }
        let src_port = u16::from_be_bytes([ip.payload[0], ip.payload[1]]);
        let dst_port = u16::from_be_bytes([ip.payload[2], ip.payload[3]]);
        let udp_len = u16::from_be_bytes([ip.payload[4], ip.payload[5]]) as usize;
        let wire_csum = u16::from_be_bytes([ip.payload[6], ip.payload[7]]);
        if udp_len < 8 || ip.payload.len() < udp_len {
            self.record_fail("UDP Echo", format!("invalid UDP length {udp_len}"));
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        }
        let udp_seg = &ip.payload[..udp_len];
        if wire_csum != 0 && transport_pseudo_checksum(ip.src_ip, ip.dst_ip, IP_PROTO_UDP, udp_seg) != 0 {
            self.record_fail("UDP Echo", "invalid UDP pseudo-header checksum".into());
            self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
            return;
        }
        let body = &udp_seg[8..];
        if src_port == self.udp_guest_port
            && dst_port == self.udp_host_port
            && body == self.udp_payload.as_slice()
        {
            self.record_pass(
                "UDP Echo",
                format!(
                    ":{src_port}->{dst_port} {} bytes checksum={}",
                    body.len(),
                    if wire_csum == 0 { "NONE" } else { "OK" }
                ),
            );
        } else {
            self.record_fail(
                "UDP Echo",
                format!("mismatch src_port={src_port} dst_port={dst_port} body={:?}", String::from_utf8_lossy(body)),
            );
        }
        self.enqueue_tcp_syn(50001, 0x2000_0001, ScriptPhase::TcpRootSynAck);
    }

    fn parse_checked_tcp<'a>(&mut self, step_name: &str, frame: &'a [u8]) -> Option<ParsedTcp<'a>> {
        let (_dst, _src, ethertype, payload) = parse_eth(frame)?;
        if ethertype != ETH_TYPE_IPV4 {
            self.record_fail(step_name, format!("expected IPv4, got 0x{ethertype:04x}"));
            return None;
        }
        let ip = parse_ipv4(payload)?;
        if !ip.header_ok {
            self.record_fail(step_name, "invalid IPv4 header checksum".into());
            return None;
        }
        if ip.proto != IP_PROTO_TCP {
            self.record_fail(step_name, format!("expected TCP proto=6, got {}", ip.proto));
            return None;
        }
        if transport_pseudo_checksum(ip.src_ip, ip.dst_ip, IP_PROTO_TCP, ip.payload) != 0 {
            self.record_fail(step_name, "invalid TCP pseudo-header checksum".into());
            return None;
        }
        let tcp = parse_tcp(ip.payload)?;
        if tcp.src_port != self.tcp_guest_port || tcp.dst_port != self.tcp_host_port {
            self.record_fail(
                step_name,
                format!(
                    "port mismatch src={} dst={} (expected {}->{})",
                    tcp.src_port, tcp.dst_port, self.tcp_guest_port, self.tcp_host_port
                ),
            );
            return None;
        }
        Some(tcp)
    }

    fn handle_tcp_syn_ack(&mut self, step_name: &str, path: &str, next_phase: ScriptPhase, frame: &[u8]) {
        let Some(tcp) = self.parse_checked_tcp(step_name, frame) else {
            self.phase = ScriptPhase::Done;
            return;
        };
        if (tcp.flags & (TCP_FLAG_SYN | TCP_FLAG_ACK)) != (TCP_FLAG_SYN | TCP_FLAG_ACK) {
            self.record_fail(step_name, format!("expected SYN|ACK, got flags=0x{:02x}", tcp.flags));
            self.phase = ScriptPhase::Done;
            return;
        }
        let expected_ack = self.tcp_host_seq.wrapping_add(1);
        if tcp.ack != expected_ack {
            self.record_fail(
                step_name,
                format!("SYN-ACK ack mismatch: got 0x{:08x}, expected 0x{:08x}", tcp.ack, expected_ack),
            );
            self.phase = ScriptPhase::Done;
            return;
        }
        self.tcp_host_seq = expected_ack;
        self.tcp_guest_seq = tcp.seq.wrapping_add(1);
        self.phase = next_phase;
        self.enqueue_tcp_http_request(path);
    }

    fn handle_tcp_response(
        &mut self,
        step_name: &str,
        required_substrings: &[&str],
        is_quit: bool,
        frame: &[u8],
    ) {
        let Some(tcp) = self.parse_checked_tcp(step_name, frame) else {
            self.phase = ScriptPhase::Done;
            return;
        };
        if (tcp.flags & TCP_FLAG_RST) != 0 {
            self.record_fail(step_name, "guest sent unexpected RST".into());
            self.phase = ScriptPhase::Done;
            return;
        }
        if !tcp.payload.is_empty() && tcp.seq == self.tcp_guest_seq {
            self.tcp_body.extend_from_slice(tcp.payload);
            self.tcp_guest_seq = self.tcp_guest_seq.wrapping_add(tcp.payload.len() as u32);
        }
        if (tcp.flags & TCP_FLAG_FIN) != 0 {
            let fin_seq = tcp.seq.wrapping_add(tcp.payload.len() as u32);
            if fin_seq == self.tcp_guest_seq {
                self.tcp_guest_seq = self.tcp_guest_seq.wrapping_add(1);
            }
            let text = String::from_utf8_lossy(&self.tcp_body).into_owned();
            let missing: Vec<&&str> = required_substrings
                .iter()
                .filter(|s| !text.contains(**s))
                .collect();
            if missing.is_empty() {
                let first_line = text.lines().next().unwrap_or("").trim();
                self.record_pass(
                    step_name,
                    format!("{} ({} bytes, checksum=OK)", first_line, self.tcp_body.len()),
                );
            } else {
                self.record_fail(
                    step_name,
                    format!("HTTP response missing {missing:?}: {text:?}"),
                );
            }
            self.enqueue_tcp_final_ack();
            if is_quit {
                self.phase = ScriptPhase::Done;
            } else {
                self.enqueue_tcp_syn(50002, 0x3000_0001, ScriptPhase::TcpQuitSynAck);
            }
        } else if !tcp.payload.is_empty() {
            self.enqueue_tcp_final_ack();
        }
    }
}

impl NetBackend for ScriptedNetBackend {
    fn name(&self) -> &str {
        "scripted"
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>> {
        self.rx_queue.pop_front()
    }

    fn wait_frame(&mut self, timeout_ms: u32) -> Option<Vec<u8>> {
        if let Some(frame) = self.rx_queue.pop_front() {
            return Some(frame);
        }
        if self.phase == ScriptPhase::Done && timeout_ms > 0 {
            thread::sleep(Duration::from_millis(timeout_ms.min(20) as u64));
        }
        None
    }

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        match self.phase {
            ScriptPhase::ArpRequest => self.handle_arp_phase(frame),
            ScriptPhase::IcmpEcho => self.handle_icmp_phase(frame),
            ScriptPhase::UdpEcho => self.handle_udp_phase(frame),
            ScriptPhase::TcpRootSynAck => {
                self.handle_tcp_syn_ack("TCP HTTP GET /", "/", ScriptPhase::TcpRootResponse, frame);
            }
            ScriptPhase::TcpRootResponse => {
                self.handle_tcp_response(
                    "TCP HTTP GET /",
                    &["200 OK", "Lain-V"],
                    false,
                    frame,
                );
            }
            ScriptPhase::TcpQuitSynAck => {
                self.handle_tcp_syn_ack(
                    "TCP HTTP GET /quit",
                    "/quit",
                    ScriptPhase::TcpQuitResponse,
                    frame,
                );
            }
            ScriptPhase::TcpQuitResponse => {
                self.handle_tcp_response("TCP HTTP GET /quit", &["200 OK"], true, frame);
            }
            ScriptPhase::Done => {}
        }
        Ok(())
    }

    fn summary(&self) -> Option<String> {
        Some(self.report().format_summary())
    }

    fn passed(&self) -> Option<bool> {
        Some(self.all_passed())
    }
}

// =============================================================================
// UserNetBridge (Unprivileged Host TCP/UDP Forwarder + ARP/ICMP Probe)
// =============================================================================

#[derive(Debug, Clone)]
pub struct UserNetConfig {
    pub guest_mac: [u8; 6],
    pub gateway_mac: [u8; 6],
    pub guest_ip: [u8; 4],
    pub gateway_ip: [u8; 4],
    pub http_bind: Option<String>,
    pub http_guest_port: u16,
    pub udp_bind: Option<String>,
    pub udp_guest_port: u16,
    pub initial_pings: usize,
    pub tcp_timeout: Duration,
}

impl Default for UserNetConfig {
    fn default() -> Self {
        Self {
            guest_mac: DEFAULT_GUEST_MAC,
            gateway_mac: DEFAULT_GATEWAY_MAC,
            guest_ip: DEFAULT_GUEST_IP,
            gateway_ip: DEFAULT_GATEWAY_IP,
            http_bind: None,
            http_guest_port: 80,
            udp_bind: None,
            udp_guest_port: 9000,
            initial_pings: 0,
            tcp_timeout: Duration::from_secs(30),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TcpBridgePhase {
    WaitSynAck,
    WaitResponse,
}

struct ActiveTcp {
    host_port: u16,
    guest_port: u16,
    host_seq: u32,
    guest_seq: u32,
    request: Vec<u8>,
    response: Vec<u8>,
    phase: TcpBridgePhase,
    started: Instant,
    deadline: Instant,
    reply_tx: mpsc::Sender<io::Result<Vec<u8>>>,
}

struct PendingTcp {
    request: Vec<u8>,
    deadline: Instant,
    reply_tx: mpsc::Sender<io::Result<Vec<u8>>>,
}

struct BridgeState {
    config: UserNetConfig,
    to_guest: VecDeque<Vec<u8>>,
    next_ip_id: u16,
    next_tcp_port: u16,
    next_tcp_iss: u32,
    next_udp_port: u16,
    shutdown: bool,
    // Probes
    pending_pings: usize,
    next_ping_seq: u16,
    in_flight_ping: Option<(u16, u16, Instant)>,
    ping_rtts_ms: Vec<f64>,
    // TCP bridge
    active_tcp: Option<ActiveTcp>,
    tcp_queue: VecDeque<PendingTcp>,
    // UDP bridge
    udp_peers: HashMap<u16, SocketAddr>,
    udp_socket: Option<UdpSocket>,
    // Event hub wakeup hook
    event_notifier: Option<crate::soc::EventNotifier>,
    // Telemetry
    rx_frames: u64,
    tx_frames: u64,
    checksum_errors: u64,
    arp_replies: u64,
    icmp_replies: u64,
    udp_replies: u64,
    tcp_completed: u64,
}

impl BridgeState {
    fn notify_waiters(&self, cvar: &Condvar) {
        cvar.notify_all();
        if let Some(ref notifier) = self.event_notifier {
            notifier.notify();
        }
    }

    fn alloc_ip_id(&mut self) -> u16 {
        let id = self.next_ip_id;
        self.next_ip_id = self.next_ip_id.wrapping_add(1);
        id
    }

    fn alloc_tcp_port(&mut self) -> u16 {
        let p = self.next_tcp_port;
        self.next_tcp_port = if self.next_tcp_port >= 59999 {
            50000
        } else {
            self.next_tcp_port + 1
        };
        p
    }

    fn alloc_tcp_iss(&mut self) -> u32 {
        let iss = self.next_tcp_iss;
        self.next_tcp_iss = self.next_tcp_iss.wrapping_add(0x0010_0000);
        iss
    }

    fn alloc_udp_port(&mut self) -> u16 {
        let p = self.next_udp_port;
        self.next_udp_port = if self.next_udp_port >= 49999 {
            41000
        } else {
            self.next_udp_port + 1
        };
        p
    }

    fn enqueue_next_ping(&mut self) {
        if self.pending_pings == 0 || self.in_flight_ping.is_some() {
            return;
        }
        let id = 0x4C56;
        let seq = self.next_ping_seq;
        self.next_ping_seq = self.next_ping_seq.wrapping_add(1);
        self.pending_pings -= 1;
        let payload = format!("lain-v ping seq={seq}");
        let ip_id = self.alloc_ip_id();
        let frame = build_icmp_echo_request(
            self.config.guest_mac,
            self.config.gateway_mac,
            self.config.gateway_ip,
            self.config.guest_ip,
            ip_id,
            id,
            seq,
            payload.as_bytes(),
        );
        self.in_flight_ping = Some((id, seq, Instant::now()));
        self.to_guest.push_back(frame);
    }

    fn pump_tcp_queue(&mut self) {
        // Expire stale active connection if host timed out
        if let Some(ref active) = self.active_tcp {
            if Instant::now() > active.deadline {
                if let Some(old) = self.active_tcp.take() {
                    let _ = old.reply_tx.send(Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "guest TCP response timed out",
                    )));
                }
            }
        }
        if self.active_tcp.is_some() {
            return;
        }
        while let Some(pending) = self.tcp_queue.pop_front() {
            if Instant::now() > pending.deadline {
                let _ = pending.reply_tx.send(Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "queued TCP request timed out",
                )));
                continue;
            }
            let host_port = self.alloc_tcp_port();
            let iss = self.alloc_tcp_iss();
            let ip_id = self.alloc_ip_id();
            let syn = build_tcp_frame(
                self.config.guest_mac,
                self.config.gateway_mac,
                self.config.gateway_ip,
                self.config.guest_ip,
                host_port,
                self.config.http_guest_port,
                iss,
                0,
                TCP_FLAG_SYN,
                4096,
                ip_id,
                &[],
            );
            self.active_tcp = Some(ActiveTcp {
                host_port,
                guest_port: self.config.http_guest_port,
                host_seq: iss,
                guest_seq: 0,
                request: pending.request,
                response: Vec::new(),
                phase: TcpBridgePhase::WaitSynAck,
                started: Instant::now(),
                deadline: pending.deadline,
                reply_tx: pending.reply_tx,
            });
            self.to_guest.push_back(syn);
            break;
        }
    }
}

pub struct UserNetBridge {
    shared: Arc<(Mutex<BridgeState>, Condvar)>,
    http_local_addr: Option<SocketAddr>,
    udp_local_addr: Option<SocketAddr>,
    threads: Vec<JoinHandle<()>>,
}

impl UserNetBridge {
    pub fn new(config: UserNetConfig) -> io::Result<Self> {
        let mut state = BridgeState {
            config: config.clone(),
            to_guest: VecDeque::new(),
            next_ip_id: 1,
            next_tcp_port: 50000,
            next_tcp_iss: 0x2000_0001,
            next_udp_port: 41000,
            shutdown: false,
            pending_pings: config.initial_pings,
            next_ping_seq: 1,
            in_flight_ping: None,
            ping_rtts_ms: Vec::new(),
            active_tcp: None,
            tcp_queue: VecDeque::new(),
            udp_peers: HashMap::new(),
            udp_socket: None,
            event_notifier: None,
            rx_frames: 0,
            tx_frames: 0,
            checksum_errors: 0,
            arp_replies: 0,
            icmp_replies: 0,
            udp_replies: 0,
            tcp_completed: 0,
        };

        if config.initial_pings > 0 {
            state.to_guest.push_back(build_arp_request(
                config.gateway_mac,
                config.gateway_ip,
                config.guest_ip,
            ));
        }

        let mut http_local_addr = None;
        let http_listener = if let Some(ref bind) = config.http_bind {
            let listener = TcpListener::bind(bind)?;
            listener.set_nonblocking(true)?;
            http_local_addr = Some(listener.local_addr()?);
            Some(listener)
        } else {
            None
        };

        let mut udp_local_addr = None;
        let udp_listener = if let Some(ref bind) = config.udp_bind {
            let sock = UdpSocket::bind(bind)?;
            sock.set_read_timeout(Some(Duration::from_millis(200)))?;
            udp_local_addr = Some(sock.local_addr()?);
            state.udp_socket = Some(sock.try_clone()?);
            Some(sock)
        } else {
            None
        };

        let shared = Arc::new((Mutex::new(state), Condvar::new()));
        let mut threads = Vec::new();

        if let Some(listener) = http_listener {
            let shared_http = Arc::clone(&shared);
            let tcp_timeout = config.tcp_timeout;
            threads.push(thread::spawn(move || {
                http_accept_loop(listener, shared_http, tcp_timeout);
            }));
        }

        if let Some(sock) = udp_listener {
            let shared_udp = Arc::clone(&shared);
            threads.push(thread::spawn(move || {
                udp_recv_loop(sock, shared_udp);
            }));
        }

        Ok(Self {
            shared,
            http_local_addr,
            udp_local_addr,
            threads,
        })
    }

    pub fn http_local_addr(&self) -> Option<SocketAddr> {
        self.http_local_addr
    }

    pub fn udp_local_addr(&self) -> Option<SocketAddr> {
        self.udp_local_addr
    }
}

impl Drop for UserNetBridge {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.shared;
            if let Ok(mut state) = lock.lock() {
                state.shutdown = true;
                if let Some(active) = state.active_tcp.take() {
                    let _ = active.reply_tx.send(Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "bridge shutting down",
                    )));
                }
                while let Some(pending) = state.tcp_queue.pop_front() {
                    let _ = pending.reply_tx.send(Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "bridge shutting down",
                    )));
                }
                state.notify_waiters(cvar);
            } else {
                cvar.notify_all();
            }
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn http_accept_loop(
    listener: TcpListener,
    shared: Arc<(Mutex<BridgeState>, Condvar)>,
    tcp_timeout: Duration,
) {
    loop {
        let shutdown = {
            let (lock, _) = &*shared;
            lock.lock().map(|s| s.shutdown).unwrap_or(true)
        };
        if shutdown {
            break;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                let shared_conn = Arc::clone(&shared);
                thread::spawn(move || {
                    handle_host_http_conn(stream, shared_conn, tcp_timeout);
                });
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<Vec<u8>> {
    stream.set_read_timeout(Some(Duration::from_millis(200)))?;
    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 1024];
    let started = Instant::now();
    loop {
        if buf.len() >= 1400 {
            break;
        }
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                if !buf.is_empty() || started.elapsed() > Duration::from_secs(5) {
                    break;
                }
            }
            Err(e) => return Err(e),
        }
    }
    if buf.is_empty() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty HTTP request"));
    }
    // Truncate to a single MSS-friendly segment so the single-segment guest stack handles it cleanly.
    buf.truncate(1400);
    Ok(buf)
}

fn handle_host_http_conn(
    mut stream: TcpStream,
    shared: Arc<(Mutex<BridgeState>, Condvar)>,
    tcp_timeout: Duration,
) {
    let Ok(request) = read_http_request(&mut stream) else {
        return;
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    {
        let (lock, cvar) = &*shared;
        let Ok(mut state) = lock.lock() else {
            return;
        };
        if state.shutdown {
            return;
        }
        state.tcp_queue.push_back(PendingTcp {
            request,
            deadline: Instant::now() + tcp_timeout,
            reply_tx,
        });
        state.pump_tcp_queue();
        state.notify_waiters(cvar);
    }

    match reply_rx.recv_timeout(tcp_timeout + Duration::from_secs(1)) {
        Ok(Ok(resp)) => {
            let _ = stream.write_all(&resp);
            let _ = stream.flush();
        }
        Ok(Err(e)) => {
            let body = format!("HTTP/1.0 504 Gateway Timeout\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n{e}\n");
            let _ = stream.write_all(body.as_bytes());
            let _ = stream.flush();
        }
        Err(_) => {
            let body = b"HTTP/1.0 504 Gateway Timeout\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nguest timeout\n";
            let _ = stream.write_all(body);
            let _ = stream.flush();
        }
    }
}

fn udp_recv_loop(sock: UdpSocket, shared: Arc<(Mutex<BridgeState>, Condvar)>) {
    let mut buf = [0u8; 1500];
    loop {
        {
            let (lock, _) = &*shared;
            if lock.lock().map(|s| s.shutdown).unwrap_or(true) {
                break;
            }
        }
        match sock.recv_from(&mut buf) {
            Ok((n, peer)) => {
                let payload = &buf[..n.min(1400)];
                let (lock, cvar) = &*shared;
                if let Ok(mut state) = lock.lock() {
                    if state.shutdown {
                        break;
                    }
                    let src_port = state.alloc_udp_port();
                    state.udp_peers.insert(src_port, peer);
                    let ip_id = state.alloc_ip_id();
                    let frame = build_udp_frame(
                        state.config.guest_mac,
                        state.config.gateway_mac,
                        state.config.gateway_ip,
                        state.config.guest_ip,
                        src_port,
                        state.config.udp_guest_port,
                        ip_id,
                        payload,
                    );
                    state.to_guest.push_back(frame);
                    state.notify_waiters(cvar);
                }
            }
            Err(ref e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => {
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

impl NetBackend for UserNetBridge {
    fn name(&self) -> &str {
        "user-bridge"
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>> {
        let (lock, _) = &*self.shared;
        let mut state = lock.lock().ok()?;
        state.pump_tcp_queue();
        let frame = state.to_guest.pop_front()?;
        state.rx_frames += 1;
        Some(frame)
    }

    fn wait_frame(&mut self, timeout_ms: u32) -> Option<Vec<u8>> {
        let (lock, cvar) = &*self.shared;
        let mut state = lock.lock().ok()?;
        state.pump_tcp_queue();
        if let Some(frame) = state.to_guest.pop_front() {
            state.rx_frames += 1;
            return Some(frame);
        }
        if timeout_ms == 0 || state.shutdown {
            return None;
        }
        let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
        while state.to_guest.is_empty() && !state.shutdown {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let wait = deadline - now;
            let (guard, timed_out) = cvar.wait_timeout(state, wait).ok()?;
            state = guard;
            state.pump_tcp_queue();
            if timed_out.timed_out() {
                break;
            }
        }
        let frame = state.to_guest.pop_front()?;
        state.rx_frames += 1;
        Some(frame)
    }

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        let (_dst_mac, src_mac, ethertype, eth_payload) = match parse_eth(frame) {
            Some(p) => p,
            None => return Ok(()),
        };
        let (lock, cvar) = &*self.shared;
        let mut state = lock
            .lock()
            .map_err(|_| io::Error::other("bridge mutex poisoned"))?;
        state.tx_frames += 1;

        match ethertype {
            ETH_TYPE_ARP if eth_payload.len() >= 28 => {
                let op = u16::from_be_bytes([eth_payload[6], eth_payload[7]]);
                let mut spa = [0u8; 4];
                let mut tpa = [0u8; 4];
                spa.copy_from_slice(&eth_payload[14..18]);
                tpa.copy_from_slice(&eth_payload[24..28]);
                if op == 1 && tpa == state.config.gateway_ip {
                    let reply = build_arp_reply(
                        src_mac,
                        state.config.gateway_mac,
                        state.config.gateway_ip,
                        spa,
                    );
                    state.to_guest.push_back(reply);
                    state.notify_waiters(cvar);
                } else if op == 2 && spa == state.config.guest_ip {
                    state.arp_replies += 1;
                    if state.pending_pings > 0 && state.in_flight_ping.is_none() {
                        state.enqueue_next_ping();
                        state.notify_waiters(cvar);
                    }
                }
            }
            ETH_TYPE_IPV4 => {
                let Some(ip) = parse_ipv4(eth_payload) else {
                    return Ok(());
                };
                if !ip.header_ok {
                    state.checksum_errors += 1;
                    eprintln!("[net-bridge] invalid IPv4 header checksum from guest");
                    return Ok(());
                }
                match ip.proto {
                    IP_PROTO_ICMP if ip.payload.len() >= 8 => {
                        if internet_checksum(ip.payload) != 0 {
                            state.checksum_errors += 1;
                            eprintln!("[net-bridge] invalid ICMP checksum from guest");
                            return Ok(());
                        }
                        if ip.payload[0] == 0 {
                            let id = u16::from_be_bytes([ip.payload[4], ip.payload[5]]);
                            let seq = u16::from_be_bytes([ip.payload[6], ip.payload[7]]);
                            state.icmp_replies += 1;
                            if let Some((exp_id, exp_seq, sent_at)) = state.in_flight_ping {
                                if id == exp_id && seq == exp_seq {
                                    let rtt_ms = sent_at.elapsed().as_secs_f64() * 1e3;
                                    state.in_flight_ping = None;
                                    state.ping_rtts_ms.push(rtt_ms);
                                    eprintln!(
                                        "[net-ping] reply from {}.{}.{}.{} icmp_seq={} bytes={} time={:.2} ms",
                                        ip.src_ip[0],
                                        ip.src_ip[1],
                                        ip.src_ip[2],
                                        ip.src_ip[3],
                                        seq,
                                        ip.payload.len() - 8,
                                        rtt_ms
                                    );
                                    state.enqueue_next_ping();
                                    state.notify_waiters(cvar);
                                }
                            }
                        }
                    }
                    IP_PROTO_UDP if ip.payload.len() >= 8 => {
                        let udp_len = u16::from_be_bytes([ip.payload[4], ip.payload[5]]) as usize;
                        if udp_len < 8 || ip.payload.len() < udp_len {
                            return Ok(());
                        }
                        let seg = &ip.payload[..udp_len];
                        let wire_csum = u16::from_be_bytes([seg[6], seg[7]]);
                        if wire_csum != 0
                            && transport_pseudo_checksum(ip.src_ip, ip.dst_ip, IP_PROTO_UDP, seg)
                                != 0
                        {
                            state.checksum_errors += 1;
                            eprintln!("[net-bridge] invalid UDP checksum from guest");
                            return Ok(());
                        }
                        let dst_port = u16::from_be_bytes([seg[2], seg[3]]);
                        if let Some(peer) = state.udp_peers.remove(&dst_port) {
                            if let Some(ref sock) = state.udp_socket {
                                let _ = sock.send_to(&seg[8..], peer);
                                state.udp_replies += 1;
                            }
                        }
                    }
                    IP_PROTO_TCP if ip.payload.len() >= 20 => {
                        if transport_pseudo_checksum(ip.src_ip, ip.dst_ip, IP_PROTO_TCP, ip.payload)
                            != 0
                        {
                            state.checksum_errors += 1;
                            eprintln!("[net-bridge] invalid TCP checksum from guest");
                            return Ok(());
                        }
                        let Some(tcp) = parse_tcp(ip.payload) else {
                            return Ok(());
                        };
                        let mut finished: Option<(ActiveTcp, io::Result<Vec<u8>>)> = None;
                        let mut outgoing: Vec<Vec<u8>> = Vec::new();
                        let cfg = state.config.clone();
                        let mut next_ip_id = state.next_ip_id;

                        if let Some(ref mut active) = state.active_tcp {
                            if tcp.src_port != active.guest_port
                                || tcp.dst_port != active.host_port
                            {
                                return Ok(());
                            }
                            if (tcp.flags & TCP_FLAG_RST) != 0 {
                                let done = state.active_tcp.take().unwrap();
                                let _ = done.reply_tx.send(Err(io::Error::new(
                                    io::ErrorKind::ConnectionReset,
                                    "guest sent TCP RST",
                                )));
                                state.pump_tcp_queue();
                                state.notify_waiters(cvar);
                                return Ok(());
                            }
                            match active.phase {
                                TcpBridgePhase::WaitSynAck => {
                                    if (tcp.flags & (TCP_FLAG_SYN | TCP_FLAG_ACK))
                                        == (TCP_FLAG_SYN | TCP_FLAG_ACK)
                                        && tcp.ack == active.host_seq.wrapping_add(1)
                                    {
                                        active.host_seq = tcp.ack;
                                        active.guest_seq = tcp.seq.wrapping_add(1);
                                        active.phase = TcpBridgePhase::WaitResponse;
                                        let ack_id = next_ip_id;
                                        next_ip_id = next_ip_id.wrapping_add(1);
                                        outgoing.push(build_tcp_frame(
                                            cfg.guest_mac,
                                            cfg.gateway_mac,
                                            cfg.gateway_ip,
                                            cfg.guest_ip,
                                            active.host_port,
                                            active.guest_port,
                                            active.host_seq,
                                            active.guest_seq,
                                            TCP_FLAG_ACK,
                                            4096,
                                            ack_id,
                                            &[],
                                        ));
                                        let data_id = next_ip_id;
                                        next_ip_id = next_ip_id.wrapping_add(1);
                                        outgoing.push(build_tcp_frame(
                                            cfg.guest_mac,
                                            cfg.gateway_mac,
                                            cfg.gateway_ip,
                                            cfg.guest_ip,
                                            active.host_port,
                                            active.guest_port,
                                            active.host_seq,
                                            active.guest_seq,
                                            TCP_FLAG_PSH | TCP_FLAG_ACK,
                                            4096,
                                            data_id,
                                            &active.request,
                                        ));
                                        active.host_seq =
                                            active.host_seq.wrapping_add(active.request.len() as u32);
                                    }
                                }
                                TcpBridgePhase::WaitResponse => {
                                    if !tcp.payload.is_empty() && tcp.seq == active.guest_seq {
                                        active.response.extend_from_slice(tcp.payload);
                                        active.guest_seq =
                                            active.guest_seq.wrapping_add(tcp.payload.len() as u32);
                                    }
                                    if (tcp.flags & TCP_FLAG_FIN) != 0 {
                                        let fin_seq =
                                            tcp.seq.wrapping_add(tcp.payload.len() as u32);
                                        if fin_seq == active.guest_seq {
                                            active.guest_seq = active.guest_seq.wrapping_add(1);
                                        }
                                        let ack_id = next_ip_id;
                                        next_ip_id = next_ip_id.wrapping_add(1);
                                        outgoing.push(build_tcp_frame(
                                            cfg.guest_mac,
                                            cfg.gateway_mac,
                                            cfg.gateway_ip,
                                            cfg.guest_ip,
                                            active.host_port,
                                            active.guest_port,
                                            active.host_seq,
                                            active.guest_seq,
                                            TCP_FLAG_ACK,
                                            4096,
                                            ack_id,
                                            &[],
                                        ));
                                        let done = state.active_tcp.take().unwrap();
                                        let resp = done.response.clone();
                                        let elapsed_ms = done.started.elapsed().as_secs_f64() * 1e3;
                                        eprintln!(
                                            "[net-http] completed {} bytes in {:.2} ms",
                                            resp.len(),
                                            elapsed_ms
                                        );
                                        finished = Some((done, Ok(resp)));
                                    } else if !tcp.payload.is_empty() {
                                        let ack_id = next_ip_id;
                                        next_ip_id = next_ip_id.wrapping_add(1);
                                        outgoing.push(build_tcp_frame(
                                            cfg.guest_mac,
                                            cfg.gateway_mac,
                                            cfg.gateway_ip,
                                            cfg.guest_ip,
                                            active.host_port,
                                            active.guest_port,
                                            active.host_seq,
                                            active.guest_seq,
                                            TCP_FLAG_ACK,
                                            4096,
                                            ack_id,
                                            &[],
                                        ));
                                    }
                                }
                            }
                        }

                        state.next_ip_id = next_ip_id;
                        for f in outgoing {
                            state.to_guest.push_back(f);
                        }
                        if let Some((done, res)) = finished {
                            state.tcp_completed += 1;
                            let _ = done.reply_tx.send(res);
                            state.pump_tcp_queue();
                        }
                        state.notify_waiters(cvar);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn summary(&self) -> Option<String> {
        let (lock, _) = &*self.shared;
        let state = lock.lock().ok()?;
        let mut s = format!(
            "UserNetBridge stats: rx_frames={} tx_frames={} arp={} icmp={} udp={} tcp={} checksum_errors={}",
            state.rx_frames,
            state.tx_frames,
            state.arp_replies,
            state.icmp_replies,
            state.udp_replies,
            state.tcp_completed,
            state.checksum_errors
        );
        if !state.ping_rtts_ms.is_empty() {
            let avg = state.ping_rtts_ms.iter().sum::<f64>() / state.ping_rtts_ms.len() as f64;
            s.push_str(&format!(
                " avg_ping_rtt={avg:.2}ms ({} samples)",
                state.ping_rtts_ms.len()
            ));
        }
        Some(s)
    }

    fn passed(&self) -> Option<bool> {
        let (lock, _) = &*self.shared;
        let state = lock.lock().ok()?;
        Some(state.checksum_errors == 0)
    }

    fn set_event_notifier(&mut self, notifier: Option<crate::soc::EventNotifier>) {
        let (lock, _) = &*self.shared;
        if let Ok(mut state) = lock.lock() {
            state.event_notifier = notifier;
            if !state.to_guest.is_empty() {
                if let Some(ref n) = state.event_notifier {
                    n.notify();
                }
            }
        }
    }

    fn notifies_event_hub(&self) -> bool {
        true
    }
}

// =============================================================================
// LinuxTapBackend (optional real /dev/net/tun TAP interface)
// =============================================================================

#[cfg(target_os = "linux")]
pub struct LinuxTapBackend {
    fd: i32,
    ifname: String,
    rx_frames: u64,
    tx_frames: u64,
}

#[cfg(target_os = "linux")]
impl LinuxTapBackend {
    pub fn open(ifname: &str) -> io::Result<Self> {
        const O_RDWR: i32 = 2;
        const IFF_TAP: i16 = 0x0002;
        const IFF_NO_PI: i16 = 0x1000;
        const TUNSETIFF: std::ffi::c_ulong = 0x4004_54ca;

        #[repr(C)]
        struct IfReq {
            ifr_name: [u8; 16],
            ifr_flags: i16,
            _pad: [u8; 22],
        }

        if ifname.len() >= 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "TAP interface name must be < 16 bytes",
            ));
        }

        let dev = CString::new("/dev/net/tun")
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let fd = unsafe { linux_sys::open(dev.as_ptr(), O_RDWR) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }

        let mut req = IfReq {
            ifr_name: [0u8; 16],
            ifr_flags: IFF_TAP | IFF_NO_PI,
            _pad: [0u8; 22],
        };
        req.ifr_name[..ifname.len()].copy_from_slice(ifname.as_bytes());

        let rc = unsafe { linux_sys::ioctl(fd, TUNSETIFF, &mut req as *mut IfReq as *mut _) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            unsafe {
                linux_sys::close(fd);
            }
            return Err(err);
        }

        let actual_len = req
            .ifr_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(req.ifr_name.len());
        let actual_name = String::from_utf8_lossy(&req.ifr_name[..actual_len]).into_owned();

        Ok(Self {
            fd,
            ifname: actual_name,
            rx_frames: 0,
            tx_frames: 0,
        })
    }

    pub fn ifname(&self) -> &str {
        &self.ifname
    }

    fn poll_and_read(&mut self, timeout_ms: i32) -> Option<Vec<u8>> {
        const POLLIN: i16 = 0x0001;
        let mut pfd = linux_sys::PollFd {
            fd: self.fd,
            events: POLLIN,
            revents: 0,
        };
        let ready = unsafe { linux_sys::poll(&mut pfd, 1, timeout_ms) };
        if ready <= 0 || (pfd.revents & POLLIN) == 0 {
            return None;
        }
        let mut buf = [0u8; MAX_ETH_FRAME_LEN];
        let n = unsafe { linux_sys::read(self.fd, buf.as_mut_ptr() as *mut _, buf.len()) };
        if n <= 0 {
            return None;
        }
        self.rx_frames += 1;
        Some(buf[..(n as usize)].to_vec())
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxTapBackend {
    fn drop(&mut self) {
        unsafe {
            linux_sys::close(self.fd);
        }
    }
}

#[cfg(target_os = "linux")]
impl NetBackend for LinuxTapBackend {
    fn name(&self) -> &str {
        &self.ifname
    }

    fn recv_frame(&mut self) -> Option<Vec<u8>> {
        self.poll_and_read(0)
    }

    fn wait_frame(&mut self, timeout_ms: u32) -> Option<Vec<u8>> {
        self.poll_and_read(timeout_ms.min(i32::MAX as u32) as i32)
    }

    fn send_frame(&mut self, frame: &[u8]) -> io::Result<()> {
        let written = unsafe {
            linux_sys::write(self.fd, frame.as_ptr() as *const _, frame.len())
        };
        if written < 0 {
            return Err(io::Error::last_os_error());
        }
        self.tx_frames += 1;
        Ok(())
    }

    fn summary(&self) -> Option<String> {
        Some(format!(
            "LinuxTapBackend ({}): rx_frames={} tx_frames={}",
            self.ifname, self.rx_frames, self.tx_frames
        ))
    }
}

#[cfg(target_os = "linux")]
mod linux_sys {
    use std::ffi::{c_char, c_int, c_ulong, c_void};

    #[repr(C)]
    pub struct PollFd {
        pub fd: c_int,
        pub events: i16,
        pub revents: i16,
    }

    extern "C" {
        pub fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
        pub fn close(fd: c_int) -> c_int;
        pub fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        pub fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        pub fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        pub fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_rfc1071_checksums_and_odd_length() {
        // Classic RFC 1071 IPv4 header vector
        let hdr: [u8; 20] = [
            0x45, 0x00, 0x00, 0x73, 0x00, 0x00, 0x40, 0x00, 0x40, 0x11, 0xb8, 0x61, 0xc0, 0xa8,
            0x00, 0x01, 0xc0, 0xa8, 0x00, 0xc7,
        ];
        assert!(verify_ipv4_checksum(&hdr));

        // Odd-length ICMP payload round-trip
        let frame = build_icmp_echo_request(
            DEFAULT_GUEST_MAC,
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GATEWAY_IP,
            DEFAULT_GUEST_IP,
            7,
            0x1234,
            5,
            b"odd",
        );
        let (_, _, ethertype, ip_bytes) = parse_eth(&frame).unwrap();
        assert_eq!(ethertype, ETH_TYPE_IPV4);
        let ip = parse_ipv4(ip_bytes).unwrap();
        assert!(ip.header_ok);
        assert_eq!(ip.proto, IP_PROTO_ICMP);
        assert_eq!(internet_checksum(ip.payload), 0);

        // Odd-length UDP payload round-trip
        let udp_frame = build_udp_frame(
            DEFAULT_GUEST_MAC,
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GATEWAY_IP,
            DEFAULT_GUEST_IP,
            40000,
            9000,
            8,
            b"abc",
        );
        let (_, _, _, udp_ip_bytes) = parse_eth(&udp_frame).unwrap();
        let udp_ip = parse_ipv4(udp_ip_bytes).unwrap();
        assert!(udp_ip.header_ok);
        assert_eq!(
            transport_pseudo_checksum(udp_ip.src_ip, udp_ip.dst_ip, IP_PROTO_UDP, udp_ip.payload),
            0
        );

        // TCP segment round-trip
        let tcp_frame = build_tcp_frame(
            DEFAULT_GUEST_MAC,
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GATEWAY_IP,
            DEFAULT_GUEST_IP,
            50001,
            80,
            0x1122_3344,
            0x5566_7788,
            TCP_FLAG_PSH | TCP_FLAG_ACK,
            4096,
            9,
            b"GET / HTTP/1.0\r\n\r\n",
        );
        let (_, _, _, tcp_ip_bytes) = parse_eth(&tcp_frame).unwrap();
        let tcp_ip = parse_ipv4(tcp_ip_bytes).unwrap();
        assert!(tcp_ip.header_ok);
        assert_eq!(
            transport_pseudo_checksum(tcp_ip.src_ip, tcp_ip.dst_ip, IP_PROTO_TCP, tcp_ip.payload),
            0
        );
    }

    #[test]
    fn test_nic_mmio_registers_and_buffers() {
        let mut nic = LainVNetNic::new();
        assert_eq!(
            nic.read_reg_u32(NIC_STATUS_ADDR).unwrap().unwrap(),
            NIC_STATUS_TX_READY
        );
        let mac_lo = nic.read_reg_u32(NIC_MAC_LO_ADDR).unwrap().unwrap();
        let mac_hi = nic.read_reg_u32(NIC_MAC_HI_ADDR).unwrap().unwrap();
        assert_eq!(mac_lo.to_le_bytes(), [0x02, 0x4C, 0x41, 0x49]);
        assert_eq!(mac_hi.to_le_bytes(), [0x4E, 0x01, 0x00, 0x00]);

        // Alignment and read-only checks on RX_BUF / TX_BUF
        assert!(matches!(
            nic.read_buf_u16(NIC_RX_BUF_BASE + 1),
            Err(SocError::MisalignedAccess { align: 2, .. })
        ));
        assert!(matches!(
            nic.read_buf_u32(NIC_TX_BUF_BASE + 2),
            Err(SocError::MisalignedAccess { align: 4, .. })
        ));
        assert!(matches!(
            nic.write_buf_u8(NIC_RX_BUF_BASE, 0xAA),
            Err(SocError::MemoryOutOfBounds { .. })
        ));
        assert!(matches!(
            nic.write_buf_u32(NIC_TX_BUF_BASE + NIC_TX_BUF_SIZE as u32, 0),
            Err(SocError::MemoryOutOfBounds { .. })
        ));

        // TX_BUF read/write 8/16/32 little-endian
        nic.write_buf_u32(NIC_TX_BUF_BASE, 0xDEAD_BEEF).unwrap();
        assert_eq!(nic.read_buf_u8(NIC_TX_BUF_BASE).unwrap(), 0xEF);
        assert_eq!(nic.read_buf_u16(NIC_TX_BUF_BASE + 2).unwrap(), 0xDEAD);
        assert_eq!(nic.read_buf_u32(NIC_TX_BUF_BASE).unwrap(), 0xDEAD_BEEF);

        // Attach loopback backend via ScriptedNetBackend
        nic.attach_backend(Box::new(ScriptedNetBackend::new()));
        let status = nic.read_reg_u32(NIC_STATUS_ADDR).unwrap().unwrap();
        assert_eq!(
            status,
            NIC_STATUS_RX_READY | NIC_STATUS_TX_READY | NIC_STATUS_LINK_UP
        );
        let rx_len = nic.read_reg_u32(NIC_RX_LEN_ADDR).unwrap().unwrap();
        assert_eq!(rx_len, 42); // ARP request frame size
        assert_eq!(nic.read_reg_u32(NIC_RX_PKTS_ADDR).unwrap().unwrap(), 1);

        // Check reset_state preserves backend link_up
        nic.reset_state();
        assert_eq!(nic.rx_pkts, 0);
        assert_eq!(nic.tx_pkts, 0);
        assert!(nic.backend().link_up());
    }

    #[test]
    fn test_pcap_tap_wrapper_format() {
        let tmp = std::env::temp_dir().join(format!(
            "lainv_pcap_test_{}_{}.pcap",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut pcap = PcapTapWrapper::new(ScriptedNetBackend::new(), &tmp).unwrap();
            let frame = pcap.recv_frame().unwrap();
            assert_eq!(frame.len(), 42);
            let reply = build_arp_reply(
                DEFAULT_GATEWAY_MAC,
                DEFAULT_GUEST_MAC,
                DEFAULT_GUEST_IP,
                DEFAULT_GATEWAY_IP,
            );
            pcap.send_frame(&reply).unwrap();
            assert_eq!(pcap.packet_count(), 2);
        }
        let data = fs::read(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        // 24B global header + 2 * (16B pkt header + 42B frame) = 140B
        assert_eq!(data.len(), 24 + 2 * (16 + 42));
        assert_eq!(u32::from_le_bytes(data[0..4].try_into().unwrap()), 0xA1B2_C3D4);
        assert_eq!(u16::from_le_bytes(data[4..6].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(data[6..8].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(data[20..24].try_into().unwrap()), 1); // Ethernet
        assert_eq!(u32::from_le_bytes(data[32..36].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(data[36..40].try_into().unwrap()), 42);
    }

    #[test]
    fn test_scripted_backend_full_protocol_flow() {
        let mut backend = ScriptedNetBackend::new();
        let mut ip_id = 100u16;
        let mut next_id = || {
            let v = ip_id;
            ip_id += 1;
            v
        };

        // 1. ARP Request -> Reply
        let arp_req = backend.recv_frame().unwrap();
        assert_eq!(arp_req.len(), 42);
        let arp_rep = build_arp_reply(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
        );
        backend.send_frame(&arp_rep).unwrap();

        // 2. ICMP Echo Request -> Reply
        let icmp_req = backend.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&icmp_req).unwrap();
        let ip = parse_ipv4(ip_b).unwrap();
        let mut icmp_rep = ip.payload.to_vec();
        icmp_rep[0] = 0; // Echo Reply
        icmp_rep[2..4].copy_from_slice(&[0, 0]);
        let c = internet_checksum(&icmp_rep);
        icmp_rep[2..4].copy_from_slice(&c.to_be_bytes());
        let icmp_frame = build_ipv4_frame(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
            IP_PROTO_ICMP,
            next_id(),
            &icmp_rep,
        );
        backend.send_frame(&icmp_frame).unwrap();

        // 3. UDP Echo
        let udp_req = backend.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&udp_req).unwrap();
        let ip = parse_ipv4(ip_b).unwrap();
        let sport = u16::from_be_bytes([ip.payload[0], ip.payload[1]]);
        let dport = u16::from_be_bytes([ip.payload[2], ip.payload[3]]);
        let udp_frame = build_udp_frame(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
            dport,
            sport,
            next_id(),
            &ip.payload[8..],
        );
        backend.send_frame(&udp_frame).unwrap();

        // 4. TCP GET /
        let syn1 = backend.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&syn1).unwrap();
        let tcp1 = parse_tcp(parse_ipv4(ip_b).unwrap().payload).unwrap();
        let synack1 = build_tcp_frame(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
            tcp1.dst_port,
            tcp1.src_port,
            0x9000_0001,
            tcp1.seq + 1,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            1460,
            next_id(),
            &[],
        );
        backend.send_frame(&synack1).unwrap();
        let _ack1 = backend.recv_frame().unwrap();
        let req1 = backend.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&req1).unwrap();
        let t_req1 = parse_tcp(parse_ipv4(ip_b).unwrap().payload).unwrap();
        let resp1 = b"HTTP/1.0 200 OK\r\n\r\nLain-V OK\n";
        let resp1_frame = build_tcp_frame(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
            t_req1.dst_port,
            t_req1.src_port,
            0x9000_0002,
            t_req1.seq + t_req1.payload.len() as u32,
            TCP_FLAG_PSH | TCP_FLAG_ACK | TCP_FLAG_FIN,
            1460,
            next_id(),
            resp1,
        );
        backend.send_frame(&resp1_frame).unwrap();
        let _fin_ack1 = backend.recv_frame().unwrap();

        // 5. TCP GET /quit
        let syn2 = backend.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&syn2).unwrap();
        let tcp2 = parse_tcp(parse_ipv4(ip_b).unwrap().payload).unwrap();
        let synack2 = build_tcp_frame(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
            tcp2.dst_port,
            tcp2.src_port,
            0xA000_0001,
            tcp2.seq + 1,
            TCP_FLAG_SYN | TCP_FLAG_ACK,
            1460,
            next_id(),
            &[],
        );
        backend.send_frame(&synack2).unwrap();
        let _ack2 = backend.recv_frame().unwrap();
        let req2 = backend.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&req2).unwrap();
        let t_req2 = parse_tcp(parse_ipv4(ip_b).unwrap().payload).unwrap();
        let resp2 = b"HTTP/1.0 200 OK\r\n\r\nBYE\n";
        let resp2_frame = build_tcp_frame(
            DEFAULT_GATEWAY_MAC,
            DEFAULT_GUEST_MAC,
            DEFAULT_GUEST_IP,
            DEFAULT_GATEWAY_IP,
            t_req2.dst_port,
            t_req2.src_port,
            0xA000_0002,
            t_req2.seq + t_req2.payload.len() as u32,
            TCP_FLAG_PSH | TCP_FLAG_ACK | TCP_FLAG_FIN,
            1460,
            next_id(),
            resp2,
        );
        backend.send_frame(&resp2_frame).unwrap();
        let _fin_ack2 = backend.recv_frame().unwrap();

        assert!(backend.is_done());
        assert!(
            backend.all_passed(),
            "{}",
            backend.report().format_summary()
        );
    }

    #[test]
    fn test_user_net_bridge_http_and_udp_roundtrip() {
        let cfg = UserNetConfig {
            http_bind: Some("127.0.0.1:0".into()),
            udp_bind: Some("127.0.0.1:0".into()),
            initial_pings: 1,
            ..Default::default()
        };
        let mut bridge = UserNetBridge::new(cfg).unwrap();
        let http_addr = bridge.http_local_addr().unwrap();
        let udp_addr = bridge.udp_local_addr().unwrap();

        // Respond to initial ARP + ICMP ping
        let arp_req = bridge.recv_frame().unwrap();
        assert_eq!(arp_req.len(), 42);
        bridge
            .send_frame(&build_arp_reply(
                DEFAULT_GATEWAY_MAC,
                DEFAULT_GUEST_MAC,
                DEFAULT_GUEST_IP,
                DEFAULT_GATEWAY_IP,
            ))
            .unwrap();
        let ping_req = bridge.recv_frame().unwrap();
        let (_, _, _, ip_b) = parse_eth(&ping_req).unwrap();
        let mut icmp_rep = parse_ipv4(ip_b).unwrap().payload.to_vec();
        icmp_rep[0] = 0;
        icmp_rep[2..4].copy_from_slice(&[0, 0]);
        let c = internet_checksum(&icmp_rep);
        icmp_rep[2..4].copy_from_slice(&c.to_be_bytes());
        bridge
            .send_frame(&build_ipv4_frame(
                DEFAULT_GATEWAY_MAC,
                DEFAULT_GUEST_MAC,
                DEFAULT_GUEST_IP,
                DEFAULT_GATEWAY_IP,
                IP_PROTO_ICMP,
                1,
                &icmp_rep,
            ))
            .unwrap();

        // Real host TCP HTTP client
        let http_client = thread::spawn(move || {
            let mut s = TcpStream::connect(http_addr).unwrap();
            s.write_all(b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        });

        let syn = bridge.wait_frame(2000).unwrap();
        let (_, _, _, ip_b) = parse_eth(&syn).unwrap();
        let tcp = parse_tcp(parse_ipv4(ip_b).unwrap().payload).unwrap();
        bridge
            .send_frame(&build_tcp_frame(
                DEFAULT_GATEWAY_MAC,
                DEFAULT_GUEST_MAC,
                DEFAULT_GUEST_IP,
                DEFAULT_GATEWAY_IP,
                tcp.dst_port,
                tcp.src_port,
                0x7000_0001,
                tcp.seq + 1,
                TCP_FLAG_SYN | TCP_FLAG_ACK,
                1460,
                2,
                &[],
            ))
            .unwrap();
        let _ack = bridge.wait_frame(1000).unwrap();
        let req = bridge.wait_frame(1000).unwrap();
        let (_, _, _, ip_b) = parse_eth(&req).unwrap();
        let t_req = parse_tcp(parse_ipv4(ip_b).unwrap().payload).unwrap();
        let body = b"HTTP/1.0 200 OK\r\nContent-Type: text/plain\r\n\r\nLain-V Bridge OK\n";
        bridge
            .send_frame(&build_tcp_frame(
                DEFAULT_GATEWAY_MAC,
                DEFAULT_GUEST_MAC,
                DEFAULT_GUEST_IP,
                DEFAULT_GATEWAY_IP,
                t_req.dst_port,
                t_req.src_port,
                0x7000_0002,
                t_req.seq + t_req.payload.len() as u32,
                TCP_FLAG_PSH | TCP_FLAG_ACK | TCP_FLAG_FIN,
                1460,
                3,
                body,
            ))
            .unwrap();
        let _final_ack = bridge.wait_frame(1000).unwrap();
        let http_resp = http_client.join().unwrap();
        assert!(http_resp.contains("Lain-V Bridge OK"), "got {http_resp:?}");

        // Real host UDP client
        let udp_client = UdpSocket::bind("127.0.0.1:0").unwrap();
        udp_client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        udp_client.send_to(b"ping-udp", udp_addr).unwrap();
        let ureq = bridge.wait_frame(2000).unwrap();
        let (_, _, _, ip_b) = parse_eth(&ureq).unwrap();
        let uip = parse_ipv4(ip_b).unwrap();
        let sport = u16::from_be_bytes([uip.payload[0], uip.payload[1]]);
        let dport = u16::from_be_bytes([uip.payload[2], uip.payload[3]]);
        bridge
            .send_frame(&build_udp_frame(
                DEFAULT_GATEWAY_MAC,
                DEFAULT_GUEST_MAC,
                DEFAULT_GUEST_IP,
                DEFAULT_GATEWAY_IP,
                dport,
                sport,
                4,
                &uip.payload[8..],
            ))
            .unwrap();
        let mut rbuf = [0u8; 64];
        let (rn, _) = udp_client.recv_from(&mut rbuf).unwrap();
        assert_eq!(&rbuf[..rn], b"ping-udp");
    }

    #[test]
    fn test_e2e_guest_firmware_rv32im_and_rv32i() {
        use crate::soc::Soc;

        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        for elf_rel in [
            "../../examples/net/build/lain_netd.elf",
            "../../examples/net/build/lain_netd_rv32i.elf",
        ] {
            let elf_path = manifest_dir.join(elf_rel);
            if !elf_path.exists() {
                continue;
            }
            let bytes = fs::read(&elf_path).unwrap();
            let mut soc = Soc::new();
            soc.attach_net_backend(Box::new(ScriptedNetBackend::new()));
            soc.load_elf(&bytes).unwrap();
            let (outcome, _) = soc.run_reference_window(200_000, false);
            let summary = soc.nic.backend_summary().unwrap_or_default();
            assert!(
                outcome.runtime_error.is_none(),
                "{elf_rel} runtime error: {:?}\nUART:\n{}\n{summary}",
                outcome.runtime_error,
                outcome.uart_output
            );
            assert!(
                outcome.halted,
                "{elf_rel} did not halt cleanly (windows={}, cycles={})\nUART:\n{}\n{summary}",
                outcome.windows,
                outcome.retired_insts,
                outcome.uart_output
            );
            assert_eq!(
                soc.nic.backend_passed(),
                Some(true),
                "{elf_rel} self-test failed:\n{summary}\nUART:\n{}",
                outcome.uart_output
            );
        }
    }
}
