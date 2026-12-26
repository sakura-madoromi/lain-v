/*
 * Bare-metal RV32IM / RV32I network protocol stack for Lain-V.
 *
 * Implements directly on the neural CPU (zero host parsing):
 *   - L2 Ethernet II (14B header, unicast/broadcast filtering)
 *   - ARP (RFC 826) request/reply for 10.0.2.15
 *   - IPv4 (RFC 791) with RFC 1071 header checksum verification/generation
 *   - ICMP (RFC 792) Echo Request -> Echo Reply
 *   - UDP (RFC 768) Echo server on port 9000 with pseudo-header checksum
 *   - Single-connection minimal TCP (RFC 793) on port 80
 *   - HTTP/1.0 server: GET /, GET /status, GET /health, GET /quit
 *
 * Strictly freestanding (-fno-builtin, no libc, no unaligned word accesses).
 */

#include <stdint.h>
#include "../uart.h"
#include "net_mmio.h"

static uint8_t  g_mac[6];
static uint16_t g_ip_id;

static __attribute__((unused)) uint32_t g_arp_cnt;
static __attribute__((unused)) uint32_t g_icmp_cnt;
static __attribute__((unused)) uint32_t g_udp_cnt;
static uint32_t g_tcp_cnt;

static uint8_t  g_quit_now;

enum {
    TCP_LISTEN      = 0,
    TCP_SYN_RCVD    = 1,
    TCP_ESTABLISHED = 2,
    TCP_FIN_WAIT    = 3
};

typedef struct {
    uint8_t  state;
    uint8_t  quit_after_close;
    uint8_t  peer_mac[6];
    uint8_t  peer_ip[4];
    uint16_t peer_port;
    uint32_t our_seq;
    uint32_t peer_seq;
    uint32_t fin_wait_polls;
} tcp_conn_t;

static tcp_conn_t g_tcp;
static char g_http_buf[1024];

/* ---- Freestanding memory helpers (strictly alignment-safe) ---- */

static __attribute__((noinline)) void my_memcpy_mmio(volatile uint8_t *dst, const volatile uint8_t *src, uint32_t n) {
    uint32_t d_mis = (uint32_t)(uintptr_t)dst & 3u;
    uint32_t s_mis = (uint32_t)(uintptr_t)src & 3u;

    if (d_mis == s_mis && (d_mis == 0u || d_mis == 2u)) {
        if (d_mis == 2u && n >= 2u) {
            *(volatile uint16_t *)dst = *(const volatile uint16_t *)src;
            dst += 2u;
            src += 2u;
            n -= 2u;
        }
        volatile uint32_t *d32 = (volatile uint32_t *)dst;
        const volatile uint32_t *s32 = (const volatile uint32_t *)src;
#pragma clang loop unroll(disable)
        while (n >= 4u) {
            *d32++ = *s32++;
            n -= 4u;
        }
        dst = (volatile uint8_t *)d32;
        src = (const volatile uint8_t *)s32;
    } else if ((d_mis & 1u) == 0u && (s_mis & 1u) == 0u) {
        volatile uint16_t *d16 = (volatile uint16_t *)dst;
        const volatile uint16_t *s16 = (const volatile uint16_t *)src;
#pragma clang loop unroll(disable)
        while (n >= 2u) {
            *d16++ = *s16++;
            n -= 2u;
        }
        dst = (volatile uint8_t *)d16;
        src = (const volatile uint8_t *)s16;
    }

#pragma clang loop unroll(disable)
    while (n > 0u) {
        *dst++ = *src++;
        n -= 1u;
    }
}

static int my_memeq_mmio(const volatile uint8_t *a, const uint8_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

static int my_memeq_ram(const uint8_t *a, const volatile uint8_t *b, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        if (a[i] != b[i]) {
            return 0;
        }
    }
    return 1;
}

static int is_broadcast_mac(const volatile uint8_t *m) {
    return (m[0] & m[1] & m[2] & m[3] & m[4] & m[5]) == 0xFFu;
}

static void fmt_append_str(char **p, const char *end, const char *s) {
    char *cur = *p;
    while (*s && cur < end) {
        *cur++ = *s++;
    }
    *p = cur;
}

#ifndef LAIN_PRESENT_HTML
static __attribute__((noinline)) void fmt_append_u32(char **p, const char *end, uint32_t u) {
    char *cur = *p;
#if defined(__riscv_muldiv)
    char tmp[10];
    uint32_t len = 0;
#pragma clang loop unroll(disable)
    do {
        uint32_t q = u / 10u;
        uint32_t r = u - q * 10u;
        tmp[len++] = (char)('0' + r);
        u = q;
    } while (u != 0u);
#pragma clang loop unroll(disable)
    while (len > 0u) {
        len--;
        if (cur < end) {
            *cur++ = tmp[len];
        }
    }
#else
    static const uint32_t powers[10] = {
        1000000000u, 100000000u, 10000000u, 1000000u, 100000u,
        10000u, 1000u, 100u, 10u, 1u
    };
    int started = 0;
    for (int i = 0; i < 10 && cur < end; i++) {
        uint32_t pw = powers[i];
        int digit = 0;
        while (u >= pw) {
            u -= pw;
            digit++;
        }
        if (digit != 0 || started || i == 9) {
            *cur++ = (char)('0' + digit);
            started = 1;
        }
    }
#endif
    *p = cur;
}
#endif

static __attribute__((noinline)) int is_route_delim(uint8_t ch) {
    static const uint8_t delims[4] = { ' ', '?', '\r', '\n' };
#pragma clang loop unroll(disable)
    for (uint32_t i = 0; i < 4u; i++) {
        if (ch == delims[i]) {
            return 1;
        }
    }
    return 0;
}

/* Match exact HTTP request path prefix followed by space, '?', '\r', or '\n'. */
static __attribute__((noinline)) int http_match_route(const volatile uint8_t *req, uint32_t req_len, const char *route) {
    static const char prefix[] = "GET ";
    uint32_t pos = 0;
    while (prefix[pos] != '\0') {
        if (pos >= req_len || req[pos] != (uint8_t)prefix[pos]) {
            return 0;
        }
        pos++;
    }
    uint32_t rpos = 0;
    while (route[rpos] != '\0') {
        if (pos >= req_len || req[pos] != (uint8_t)route[rpos]) {
            return 0;
        }
        pos++;
        rpos++;
    }
    if (pos >= req_len) {
        return 1;
    }
    return is_route_delim(req[pos]);
}

/* ---- RFC 1071 Internet Checksum (little-endian 16-bit lane sum) ---- */

static __attribute__((noinline)) uint32_t csum_fold16(uint32_t sum) {
    /* Emit the proven slli/srli/add sequence (no lui 0x10; addi -1; and)
     * to avoid the dual-RAW 'and' hazard in the frozen W=4 neural core. */
#if defined(__riscv)
    uint32_t lo, hi;
    __asm__ volatile(
        "slli %1, %0, 16\n\t"
        "srli %1, %1, 16\n\t"
        "srli %2, %0, 16\n\t"
        "add  %0, %1, %2\n\t"
        "slli %1, %0, 16\n\t"
        "srli %1, %1, 16\n\t"
        "srli %2, %0, 16\n\t"
        "add  %0, %1, %2\n\t"
        "slli %0, %0, 16\n\t"
        "srli %0, %0, 16"
        : "+r"(sum), "=&r"(lo), "=&r"(hi)
    );
    return sum;
#else
    sum = (sum & 0xFFFFu) + (sum >> 16);
    sum = (sum & 0xFFFFu) + (sum >> 16);
    return sum & 0xFFFFu;
#endif
}

static __attribute__((noinline)) uint32_t csum_add_le(uint32_t sum, const volatile uint8_t *p, uint32_t len) {
    if (((uintptr_t)p & 1u) == 0u) {
        uint32_t pairs = len >> 1;
        const volatile uint16_t *p16 = (const volatile uint16_t *)p;
#pragma clang loop unroll(disable)
        for (uint32_t i = 0; i < pairs; i++) {
            sum += (uint32_t)p16[i];
        }
        if (len & 1u) {
            sum += (uint32_t)p[len - 1u];
        }
    } else {
        uint32_t i = 0;
#pragma clang loop unroll(disable)
        while (i + 1u < len) {
            sum += (uint32_t)p[i] | ((uint32_t)p[i + 1u] << 8);
            i += 2u;
        }
        if (i < len) {
            sum += (uint32_t)p[i];
        }
    }
    return sum;
}

static __attribute__((noinline)) uint32_t csum_pseudo_le(const volatile uint8_t *src_ip,
                                                       const volatile uint8_t *dst_ip,
                                                       uint8_t proto,
                                                       uint16_t l4_len) {
    uint32_t sum = 0;
    sum = csum_add_le(sum, src_ip, 4u);
    sum = csum_add_le(sum, dst_ip, 4u);
#if defined(__riscv)
    /* Keep each add strictly single-RAW (avoid or; add; add 3-hop chain
     * in the frozen W=4 neural core). */
    uint32_t t;
    __asm__ volatile(
        "slli %1, %2, 8\n\t"
        "add  %0, %0, %1\n\t"
        "slli %1, %3, 24\n\t"
        "srli %1, %1, 16\n\t"
        "add  %0, %0, %1\n\t"
        "srli %1, %3, 8\n\t"
        "addi x0, x0, 0\n\t"
        "addi x0, x0, 0\n\t"
        "add  %0, %0, %1"
        : "+r"(sum), "=&r"(t)
        : "r"((uint32_t)proto), "r"((uint32_t)l4_len)
    );
#else
    sum += ((uint32_t)proto << 8);
    sum += (((uint32_t)l4_len & 0xFFu) << 8);
    sum += ((uint32_t)l4_len >> 8);
#endif
    return sum;
}

/* ---- TX Header Builders ---- */

static void eth_write_hdr(const volatile uint8_t *dst_mac, uint16_t ethertype) {
    volatile uint8_t *tx = NIC_TX_BUF;
    for (uint32_t i = 0; i < 6u; i++) {
        tx[i] = dst_mac[i];
        tx[6u + i] = g_mac[i];
    }
    be16_put(tx + 12u, ethertype);
}

static void ip_write_hdr(uint16_t total_len, uint8_t proto, const volatile uint8_t *dst_ip) {
    volatile uint8_t *ip = NIC_TX_BUF + ETH_HDR_LEN;
    ip[0] = 0x45u; /* IPv4, IHL = 5 (20 bytes) */
    ip[1] = 0u;    /* DSCP/ECN */
    be16_put(ip + 2u, total_len);
    be16_put(ip + 4u, ++g_ip_id);
    be16_put(ip + 6u, 0u); /* Flags/Frag offset */
    ip[8] = 64u;   /* TTL */
    ip[9] = proto;
    u16_le_put_even(ip + 10u, 0u); /* Clear checksum before calculation */
    ip[12] = GUEST_IP_B0;
    ip[13] = GUEST_IP_B1;
    ip[14] = GUEST_IP_B2;
    ip[15] = GUEST_IP_B3;
    ip[16] = dst_ip[0];
    ip[17] = dst_ip[1];
    ip[18] = dst_ip[2];
    ip[19] = dst_ip[3];
    uint16_t csum = (uint16_t)(~csum_fold16(csum_add_le(0u, ip, IP_HDR_LEN)));
    u16_le_put_even(ip + 10u, csum);
}

/* ---- ARP (RFC 826) ---- */

static void handle_arp(uint32_t frame_len) {
    if (frame_len < ARP_FRAME_LEN) {
        return;
    }
    const volatile uint8_t *req = NIC_RX_BUF + ETH_HDR_LEN;
    if (be16_get(req + 0u) != 1u ||       /* HTYPE = Ethernet */
        be16_get(req + 2u) != 0x0800u ||  /* PTYPE = IPv4 */
        req[4] != 6u || req[5] != 4u ||   /* HLEN=6, PLEN=4 */
        be16_get(req + 6u) != 1u) {       /* OPER = Request */
        return;
    }
    if (be32_get(req + 24u) != GUEST_IP_U32) {
        return;
    }

    eth_write_hdr(req + 8u, ETHERTYPE_ARP);
    volatile uint8_t *rep = NIC_TX_BUF + ETH_HDR_LEN;
    be16_put(rep + 0u, 1u);
    be16_put(rep + 2u, 0x0800u);
    rep[4] = 6u;
    rep[5] = 4u;
    be16_put(rep + 6u, 2u); /* OPER = Reply */
    for (uint32_t i = 0; i < 6u; i++) {
        rep[8u + i] = g_mac[i];        /* SHA = my_mac */
        rep[18u + i] = req[8u + i];    /* THA = req.sha */
    }
    rep[14] = GUEST_IP_B0;
    rep[15] = GUEST_IP_B1;
    rep[16] = GUEST_IP_B2;
    rep[17] = GUEST_IP_B3;
    for (uint32_t i = 0; i < 4u; i++) {
        rep[24u + i] = req[14u + i];   /* TPA = req.spa */
    }

    g_arp_cnt++;
    nic_tx_send(ARP_FRAME_LEN);
}

/* ---- ICMP (RFC 792) ---- */

static void handle_icmp(const volatile uint8_t *l4, uint32_t l4_len) {
    if (l4_len < ICMP_HDR_LEN) {
        return;
    }
    if (l4[0] != 8u || l4[1] != 0u) { /* Echo Request only */
        return;
    }
    if (csum_fold16(csum_add_le(0u, l4, l4_len)) != 0xFFFFu) {
        return;
    }
    uint32_t tx_len = ETH_HDR_LEN + IP_HDR_LEN + l4_len;
    if (tx_len > ETH_MAX_FRAME) {
        return;
    }

    const volatile uint8_t *rx = NIC_RX_BUF;
    eth_write_hdr(rx + 6u, ETHERTYPE_IPV4);
    ip_write_hdr((uint16_t)(IP_HDR_LEN + l4_len), IP_PROTO_ICMP, rx + 26u);

    volatile uint8_t *rep = NIC_TX_BUF + ETH_HDR_LEN + IP_HDR_LEN;
    my_memcpy_mmio(rep, l4, l4_len);
    rep[0] = 0u; /* Echo Reply */
    rep[1] = 0u;
    u16_le_put_even(rep + 2u, 0u);
    uint16_t csum = (uint16_t)(~csum_fold16(csum_add_le(0u, rep, l4_len)));
    u16_le_put_even(rep + 2u, csum);

    g_icmp_cnt++;
    nic_tx_send(tx_len);
}

/* ---- UDP (RFC 768) ---- */

static void handle_udp(const volatile uint8_t *l4, uint32_t l4_len) {
    if (l4_len < UDP_HDR_LEN) {
        return;
    }
    uint16_t src_port = be16_get(l4 + 0u);
    uint16_t dst_port = be16_get(l4 + 2u);
    uint16_t udp_len  = be16_get(l4 + 4u);
    uint16_t udp_csum = be16_get(l4 + 6u);

    if (dst_port != UDP_ECHO_PORT) {
        return;
    }
    if (udp_len < UDP_HDR_LEN || udp_len > l4_len) {
        return;
    }

    const volatile uint8_t *rx = NIC_RX_BUF;
    if (udp_csum != 0u) {
        uint32_t psum = csum_pseudo_le(rx + 26u, rx + 30u, IP_PROTO_UDP, udp_len);
        if (csum_fold16(csum_add_le(psum, l4, udp_len)) != 0xFFFFu) {
            return;
        }
    }

    uint32_t tx_len = ETH_HDR_LEN + IP_HDR_LEN + udp_len;
    if (tx_len > ETH_MAX_FRAME) {
        return;
    }

    eth_write_hdr(rx + 6u, ETHERTYPE_IPV4);
    ip_write_hdr((uint16_t)(IP_HDR_LEN + udp_len), IP_PROTO_UDP, rx + 26u);

    volatile uint8_t *rep = NIC_TX_BUF + ETH_HDR_LEN + IP_HDR_LEN;
    be16_put(rep + 0u, UDP_ECHO_PORT);
    be16_put(rep + 2u, src_port);
    be16_put(rep + 4u, udp_len);
    u16_le_put_even(rep + 6u, 0u);

    uint32_t payload_len = udp_len - UDP_HDR_LEN;
    if (payload_len > 0u) {
        my_memcpy_mmio(rep + UDP_HDR_LEN, l4 + UDP_HDR_LEN, payload_len);
    }

    uint32_t psum = csum_pseudo_le(NIC_TX_BUF + 26u, NIC_TX_BUF + 30u, IP_PROTO_UDP, udp_len);
    uint16_t csum = (uint16_t)(~csum_fold16(csum_add_le(psum, rep, udp_len)));
    if (csum == 0u) {
        csum = 0xFFFFu; /* RFC 768 */
    }
    u16_le_put_even(rep + 6u, csum);

    g_udp_cnt++;
    nic_tx_send(tx_len);
}

/* ---- Minimal Single-Connection TCP (RFC 793) + HTTP/1.0 ---- */

static void tcp_send(uint8_t flags, const char *payload, uint32_t payload_len) {
    uint32_t tcp_len = TCP_HDR_LEN + payload_len;
    uint32_t ip_len  = IP_HDR_LEN + tcp_len;
    uint32_t tx_len  = ETH_HDR_LEN + ip_len;

    eth_write_hdr(g_tcp.peer_mac, ETHERTYPE_IPV4);
    ip_write_hdr((uint16_t)ip_len, IP_PROTO_TCP, g_tcp.peer_ip);

    volatile uint8_t *seg = NIC_TX_BUF + ETH_HDR_LEN + IP_HDR_LEN;
    be16_put(seg + 0u, HTTP_TCP_PORT);
    be16_put(seg + 2u, g_tcp.peer_port);
    be32_put(seg + 4u, g_tcp.our_seq);
    be32_put(seg + 8u, g_tcp.peer_seq);
    seg[12] = 0x50u; /* Data offset = 5 (20 bytes) */
    seg[13] = flags;
    be16_put(seg + 14u, 1460u); /* Window size */
    u16_le_put_even(seg + 16u, 0u); /* Checksum placeholder */
    be16_put(seg + 18u, 0u); /* Urgent pointer */

    if (payload_len > 0u) {
        my_memcpy_mmio(seg + TCP_HDR_LEN, (const volatile uint8_t *)payload, payload_len);
    }

    uint32_t psum = csum_pseudo_le(NIC_TX_BUF + 26u, NIC_TX_BUF + 30u, IP_PROTO_TCP, (uint16_t)tcp_len);
    uint16_t csum = (uint16_t)(~csum_fold16(csum_add_le(psum, seg, tcp_len)));
    u16_le_put_even(seg + 16u, csum);

    nic_tx_send(tx_len);

    g_tcp.our_seq += payload_len;
    if (flags & TCP_FLAG_SYN) {
        g_tcp.our_seq += 1u;
    }
    if (flags & TCP_FLAG_FIN) {
        g_tcp.our_seq += 1u;
    }
}

static uint32_t http_build_response(const volatile uint8_t *req, uint32_t req_len, uint8_t *is_quit) {
    char *p = g_http_buf;
    char *end = g_http_buf + sizeof(g_http_buf);
    *is_quit = 0u;

#ifdef LAIN_PRESENT_HTML
    if (http_match_route(req, req_len, "/favicon.ico")) {
        fmt_append_str(&p, end,
            "HTTP/1.0 404 Not Found\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n");
    } else {
        fmt_append_str(&p, end,
            "HTTP/1.0 200 OK\r\n"
            "Content-Type: text/html; charset=utf-8\r\n"
            "Content-Length: 94\r\n"
            "Connection: close\r\n\r\n"
            "<h2>Present day. Present times</h2>\n"
            "<p>\xe6\xac\xa2\xe8\xbf\x8e\xe8\xae\xbf\xe9\x97\xae Lain-V \xe5\xbe\xae\xe5\x9e\x8b HTTP \xe6\x9c\x8d\xe5\x8a\xa1\xe5\x99\xa8\xe6\xb5\x8b\xe8\xaf\x95\xe9\xa1\xb5</p>\n");
    }
    return (uint32_t)(p - g_http_buf);
#else
    if (http_match_route(req, req_len, "/quit")) {
        *is_quit = 1u;
        fmt_append_str(&p, end,
            "HTTP/1.0 200 OK\r\n"
            "Content-Type: text/plain\r\n"
            "Connection: close\r\n\r\n"
            "BYE\n");
    } else if (http_match_route(req, req_len, "/health")) {
        fmt_append_str(&p, end,
            "HTTP/1.0 200 OK\r\n"
            "Content-Type: text/plain\r\n"
            "Connection: close\r\n\r\n"
            "OK\n");
    } else if (http_match_route(req, req_len, "/") || http_match_route(req, req_len, "/status")) {
        uint32_t uptime  = sys_uptime_ms();
        uint32_t cycles  = sys_cycles_lo();
        uint32_t windows = sys_windows_lo();
        uint32_t mdu_ops = sys_mdu_ops_lo();
        uint32_t rx_pkts = nic_rx_pkts();
        uint32_t tx_pkts = nic_tx_pkts();

        fmt_append_str(&p, end,
            "HTTP/1.0 200 OK\r\n"
            "Content-Type: text/plain\r\n"
            "Connection: close\r\n\r\n"
            "Lain-V Neural RV32IM HTTP/1.0\n"
            "uptime_ms=");
        fmt_append_u32(&p, end, uptime);
        fmt_append_str(&p, end, "\ncycles=");
        fmt_append_u32(&p, end, cycles);
        fmt_append_str(&p, end, "\nwindows=");
        fmt_append_u32(&p, end, windows);
        fmt_append_str(&p, end, "\nmdu_ops=");
        fmt_append_u32(&p, end, mdu_ops);
        fmt_append_str(&p, end, "\nrx_pkts=");
        fmt_append_u32(&p, end, rx_pkts);
        fmt_append_str(&p, end, "\ntx_pkts=");
        fmt_append_u32(&p, end, tx_pkts);
        fmt_append_str(&p, end, "\narp=");
        fmt_append_u32(&p, end, g_arp_cnt);
        fmt_append_str(&p, end, "\nicmp=");
        fmt_append_u32(&p, end, g_icmp_cnt);
        fmt_append_str(&p, end, "\nudp=");
        fmt_append_u32(&p, end, g_udp_cnt);
        fmt_append_str(&p, end, "\ntcp=");
        fmt_append_u32(&p, end, g_tcp_cnt);
        fmt_append_str(&p, end, "\n");
    } else {
        fmt_append_str(&p, end,
            "HTTP/1.0 404 Not Found\r\n"
            "Content-Type: text/plain\r\n"
            "Connection: close\r\n\r\n"
            "Not Found\n");
    }

    return (uint32_t)(p - g_http_buf);
#endif
}

static __attribute__((noinline)) void tcp_advance_peer_seq(uint32_t seq, uint32_t payload_len, uint8_t flags) {
    uint32_t next_seq = seq + payload_len;
    if (flags & TCP_FLAG_FIN) {
        next_seq += 1u;
    }
    g_tcp.peer_seq = next_seq;
}

static void tcp_serve_http(const volatile uint8_t *req, uint32_t req_len) {
    uint8_t is_quit = 0u;
    uint32_t resp_len = http_build_response(req, req_len, &is_quit);
    g_tcp.quit_after_close = is_quit;
    tcp_send((uint8_t)(TCP_FLAG_PSH | TCP_FLAG_ACK | TCP_FLAG_FIN), g_http_buf, resp_len);
    g_tcp.state = TCP_FIN_WAIT;
    g_tcp.fin_wait_polls = 0u;
}

static void handle_tcp(const volatile uint8_t *l4, uint32_t l4_len) {
    if (l4_len < TCP_HDR_LEN) {
        return;
    }
    uint16_t src_port = be16_get(l4 + 0u);
    uint16_t dst_port = be16_get(l4 + 2u);
    uint32_t seq      = be32_get(l4 + 4u);
    uint32_t ack      = be32_get(l4 + 8u);
    uint32_t doff     = (uint32_t)(l4[12] >> 4) << 2;
    uint8_t  flags    = l4[13];

    if (dst_port != HTTP_TCP_PORT) {
        return;
    }
    if (doff < TCP_HDR_LEN || doff > l4_len) {
        return;
    }

    const volatile uint8_t *rx = NIC_RX_BUF;
    uint32_t psum = csum_pseudo_le(rx + 26u, rx + 30u, IP_PROTO_TCP, (uint16_t)l4_len);
    if (csum_fold16(csum_add_le(psum, l4, l4_len)) != 0xFFFFu) {
        return;
    }

    const volatile uint8_t *payload = l4 + doff;
    uint32_t payload_len = l4_len - doff;

    int same_peer = (src_port == g_tcp.peer_port) && my_memeq_ram(g_tcp.peer_ip, rx + 26u, 4u);

    if (flags & TCP_FLAG_RST) {
        if (g_tcp.state != TCP_LISTEN && same_peer) {
            if (g_tcp.quit_after_close) {
                g_quit_now = 1u;
            }
            g_tcp.state = TCP_LISTEN;
            g_tcp.quit_after_close = 0u;
        }
        return;
    }

    if ((flags & TCP_FLAG_SYN) && !(flags & TCP_FLAG_ACK)) {
        if (g_tcp.state == TCP_LISTEN ||
            (g_tcp.state == TCP_FIN_WAIT && !g_tcp.quit_after_close && !same_peer)) {
            for (uint32_t i = 0; i < 6u; i++) {
                g_tcp.peer_mac[i] = rx[6u + i];
            }
            for (uint32_t i = 0; i < 4u; i++) {
                g_tcp.peer_ip[i] = rx[26u + i];
            }
            g_tcp.peer_port = src_port;
            g_tcp.peer_seq = seq + 1u;
            g_tcp_cnt++;
            g_tcp.our_seq = 0x10000000u ^ sys_uptime_ms() ^ (g_tcp_cnt << 12);
            g_tcp.quit_after_close = 0u;
            g_tcp.fin_wait_polls = 0u;
            tcp_send((uint8_t)(TCP_FLAG_SYN | TCP_FLAG_ACK), 0, 0u);
            g_tcp.state = TCP_SYN_RCVD;
        } else if (g_tcp.state == TCP_SYN_RCVD && same_peer) {
            /* Duplicate SYN retransmission: replay SYN|ACK with same ISS */
            g_tcp.our_seq -= 1u;
            tcp_send((uint8_t)(TCP_FLAG_SYN | TCP_FLAG_ACK), 0, 0u);
        }
        return;
    }

    if (g_tcp.state == TCP_LISTEN || !same_peer) {
        return;
    }

    if (g_tcp.state == TCP_SYN_RCVD) {
        if ((flags & TCP_FLAG_ACK) && ack == g_tcp.our_seq) {
            if (payload_len == 0u) {
                g_tcp.state = TCP_ESTABLISHED;
                if (flags & TCP_FLAG_FIN) {
                    g_tcp.peer_seq = seq + 1u;
                    tcp_send(TCP_FLAG_ACK, 0, 0u);
                    g_tcp.state = TCP_LISTEN;
                }
            } else {
                tcp_advance_peer_seq(seq, payload_len, flags);
                tcp_serve_http(payload, payload_len);
            }
        }
        return;
    }

    if (g_tcp.state == TCP_ESTABLISHED) {
        if (payload_len > 0u) {
            if (seq == g_tcp.peer_seq) {
                tcp_advance_peer_seq(seq, payload_len, flags);
                tcp_serve_http(payload, payload_len);
            }
        } else if (flags & TCP_FLAG_FIN) {
            g_tcp.peer_seq = seq + 1u;
            tcp_send((uint8_t)(TCP_FLAG_FIN | TCP_FLAG_ACK), 0, 0u);
            g_tcp.state = TCP_FIN_WAIT;
            g_tcp.fin_wait_polls = 0u;
        }
        return;
    }

    if (g_tcp.state == TCP_FIN_WAIT) {
        if (flags & TCP_FLAG_FIN) {
            g_tcp.peer_seq = seq + payload_len + 1u;
            tcp_send(TCP_FLAG_ACK, 0, 0u);
            g_tcp.state = TCP_LISTEN;
            if (g_tcp.quit_after_close) {
                g_quit_now = 1u;
            }
        } else if ((flags & TCP_FLAG_ACK) && ack == g_tcp.our_seq) {
            g_tcp.state = TCP_LISTEN;
            if (g_tcp.quit_after_close) {
                g_quit_now = 1u;
            }
        }
    }
}

/* ---- IPv4 (RFC 791) ---- */

static void handle_ipv4(uint32_t frame_len) {
    if (frame_len < ETH_HDR_LEN + IP_HDR_LEN) {
        return;
    }
    const volatile uint8_t *ip = NIC_RX_BUF + ETH_HDR_LEN;
    uint8_t ver_ihl = ip[0];
    if ((ver_ihl >> 4) != 4u) {
        return;
    }
    uint32_t ihl = (uint32_t)(ver_ihl & 0x0Fu);
    if (ihl < 5u) {
        return;
    }
    uint32_t ihl_bytes = ihl << 2;
    uint32_t total_len = (uint32_t)be16_get(ip + 2u);
    if (total_len < ihl_bytes || ETH_HDR_LEN + total_len > frame_len) {
        return;
    }
    /* Ignore fragmented IPv4 packets (MF bit or non-zero fragment offset) */
    if ((be16_get(ip + 6u) & 0x3FFFu) != 0u) {
        return;
    }
    if (be32_get(ip + 16u) != GUEST_IP_U32) {
        return;
    }
    if (csum_fold16(csum_add_le(0u, ip, ihl_bytes)) != 0xFFFFu) {
        return;
    }

    uint8_t proto = ip[9];
    const volatile uint8_t *l4 = ip + ihl_bytes;
    uint32_t l4_len = total_len - ihl_bytes;

    if (proto == IP_PROTO_ICMP) {
        handle_icmp(l4, l4_len);
    } else if (proto == IP_PROTO_UDP) {
        handle_udp(l4, l4_len);
    } else if (proto == IP_PROTO_TCP) {
        handle_tcp(l4, l4_len);
    }
}

/* ---- L2 Ethernet Dispatch ---- */

static void handle_eth_frame(uint32_t frame_len) {
    const volatile uint8_t *eth = NIC_RX_BUF;
    if (!my_memeq_mmio(eth, g_mac, 6u) && !is_broadcast_mac(eth)) {
        return;
    }
    uint16_t ethertype = be16_get(eth + 12u);
    if (ethertype == ETHERTYPE_ARP) {
        handle_arp(frame_len);
    } else if (ethertype == ETHERTYPE_IPV4) {
        handle_ipv4(frame_len);
    }
}

int main(void) {
    nic_read_mac(g_mac);
    g_ip_id = 1u;
    g_arp_cnt = 0u;
    g_icmp_cnt = 0u;
    g_udp_cnt = 0u;
    g_tcp_cnt = 0u;
    g_quit_now = 0u;
    g_tcp.state = TCP_LISTEN;
    g_tcp.quit_after_close = 0u;
    g_tcp.fin_wait_polls = 0u;

    if ((nic_status() & NIC_STATUS_LINK_UP) == 0u) {
        uart_puts("lain_netd: link down, exit\n");
        return 0;
    }

    uart_puts("lain_netd: up 10.0.2.15\n");

    while (!g_quit_now) {
        if ((nic_status() & NIC_STATUS_RX_READY) == 0u) {
            nic_wait_rx(200u);
            if ((nic_status() & NIC_STATUS_RX_READY) == 0u) {
                if (g_tcp.state == TCP_FIN_WAIT) {
                    g_tcp.fin_wait_polls++;
                    if (g_tcp.quit_after_close && g_tcp.fin_wait_polls >= 2u) {
                        break;
                    }
                    if (!g_tcp.quit_after_close && g_tcp.fin_wait_polls >= 5u) {
                        g_tcp.state = TCP_LISTEN;
                        g_tcp.fin_wait_polls = 0u;
                    }
                }
                continue;
            }
        }

        uint32_t frame_len = nic_rx_len();
        if (frame_len >= ETH_HDR_LEN && frame_len <= ETH_MAX_FRAME) {
            handle_eth_frame(frame_len);
        }
        nic_rx_pop();
    }

    uart_puts("lain_netd: bye\n");
    return 0;
}
