#ifndef LAINV_NET_MMIO_H
#define LAINV_NET_MMIO_H

#include <stdint.h>

/* Virtual Frame NIC MMIO registers (0x1000_0100..0x1000_0120) */
#define NIC_STATUS_ADDR     0x10000100u
#define NIC_RX_LEN_ADDR     0x10000104u
#define NIC_TX_LEN_ADDR     0x10000108u
#define NIC_CMD_ADDR        0x1000010Cu
#define NIC_MAC_LO_ADDR     0x10000110u
#define NIC_MAC_HI_ADDR     0x10000114u
#define NIC_WAIT_RX_ADDR    0x10000118u
#define NIC_RX_PKTS_ADDR    0x1000011Cu
#define NIC_TX_PKTS_ADDR    0x10000120u

/* System clock & neural telemetry MMIO registers (0x1000_0200..0x1000_020C) */
#define SYS_UPTIME_MS_ADDR  0x10000200u
#define SYS_CYCLES_LO_ADDR  0x10000204u
#define SYS_WINDOWS_LO_ADDR 0x10000208u
#define SYS_MDU_OPS_LO_ADDR 0x1000020Cu

/* Direct-mapped Ethernet frame windows (1536 bytes each) */
#define NIC_RX_BUF          ((const volatile uint8_t *)0x10001000u)
#define NIC_TX_BUF          ((volatile uint8_t *)0x10002000u)
#define NIC_BUF_SIZE        1536u

/* Register bitmasks and commands */
#define NIC_STATUS_RX_READY (1u << 0)
#define NIC_STATUS_TX_READY (1u << 1)
#define NIC_STATUS_LINK_UP  (1u << 2)

#define NIC_CMD_TX_SEND     1u
#define NIC_CMD_RX_POP      2u

/* Network configuration (matches crates/lainv-soc/src/net.rs) */
#define GUEST_IP_B0         10u
#define GUEST_IP_B1         0u
#define GUEST_IP_B2         2u
#define GUEST_IP_B3         15u
#define GUEST_IP_U32        0x0A00020Fu
#define GATEWAY_IP_U32      0x0A000202u

#define UDP_ECHO_PORT       9000u
#define HTTP_TCP_PORT       80u

/* Protocol constants */
#define ETH_HDR_LEN         14u
#define ETH_MAX_FRAME       1514u
#define ETHERTYPE_IPV4      0x0800u
#define ETHERTYPE_ARP       0x0806u

#define ARP_PKT_LEN         28u
#define ARP_FRAME_LEN       (ETH_HDR_LEN + ARP_PKT_LEN) /* 42 bytes */

#define IP_HDR_LEN          20u
#define IP_PROTO_ICMP       1u
#define IP_PROTO_TCP        6u
#define IP_PROTO_UDP        17u

#define ICMP_HDR_LEN        8u
#define UDP_HDR_LEN         8u
#define TCP_HDR_LEN         20u

#define TCP_FLAG_FIN        0x01u
#define TCP_FLAG_SYN        0x02u
#define TCP_FLAG_RST        0x04u
#define TCP_FLAG_PSH        0x08u
#define TCP_FLAG_ACK        0x10u

/* MMIO inline helpers */
static inline uint32_t mmio_r32(uint32_t addr) {
    return *(const volatile uint32_t *)(uintptr_t)addr;
}

static inline void mmio_w32(uint32_t addr, uint32_t val) {
    *(volatile uint32_t *)(uintptr_t)addr = val;
}

static inline uint32_t nic_status(void) {
    return mmio_r32(NIC_STATUS_ADDR);
}

static inline uint32_t nic_rx_len(void) {
    return mmio_r32(NIC_RX_LEN_ADDR);
}

static inline void nic_tx_send(uint32_t len) {
    mmio_w32(NIC_TX_LEN_ADDR, len);
    mmio_w32(NIC_CMD_ADDR, NIC_CMD_TX_SEND);
}

static inline void nic_rx_pop(void) {
    mmio_w32(NIC_CMD_ADDR, NIC_CMD_RX_POP);
}

static inline void nic_wait_rx(uint32_t timeout_ms) {
    mmio_w32(NIC_WAIT_RX_ADDR, timeout_ms);
}

static inline uint32_t nic_rx_pkts(void) {
    return mmio_r32(NIC_RX_PKTS_ADDR);
}

static inline uint32_t nic_tx_pkts(void) {
    return mmio_r32(NIC_TX_PKTS_ADDR);
}

static inline void nic_read_mac(uint8_t mac[6]) {
    uint32_t lo = mmio_r32(NIC_MAC_LO_ADDR);
    uint32_t hi = mmio_r32(NIC_MAC_HI_ADDR);
    mac[0] = (uint8_t)(lo & 0xFFu);
    mac[1] = (uint8_t)((lo >> 8) & 0xFFu);
    mac[2] = (uint8_t)((lo >> 16) & 0xFFu);
    mac[3] = (uint8_t)((lo >> 24) & 0xFFu);
    mac[4] = (uint8_t)(hi & 0xFFu);
    mac[5] = (uint8_t)((hi >> 8) & 0xFFu);
}

static inline uint32_t sys_uptime_ms(void) {
    return mmio_r32(SYS_UPTIME_MS_ADDR);
}

static inline uint32_t sys_cycles_lo(void) {
    return mmio_r32(SYS_CYCLES_LO_ADDR);
}

static inline uint32_t sys_windows_lo(void) {
    return mmio_r32(SYS_WINDOWS_LO_ADDR);
}

static inline uint32_t sys_mdu_ops_lo(void) {
    return mmio_r32(SYS_MDU_OPS_LO_ADDR);
}

/* Alignment-safe big-endian load/store helpers (strict RV32 alignment) */
static inline uint16_t bswap16(uint16_t v) {
    uint32_t u = (uint32_t)v;
    return (uint16_t)(((u >> 8) & 0xFFu) | ((u & 0xFFu) << 8));
}

static inline uint16_t be16_get(const volatile uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static inline void be16_put(volatile uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFFu);
}

static inline uint32_t be32_get(const volatile uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |
           (uint32_t)p[3];
}

static inline void be32_put(volatile uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

/* Halfword little-endian store for even-aligned checksum fields */
static inline void u16_le_put_even(volatile uint8_t *p, uint16_t v) {
    *(volatile uint16_t *)p = v;
}

#endif /* LAINV_NET_MMIO_H */
