//! Cooperative event-driven executor uniting UART Shell, app tasks, and TCP/IP polling.

use crate::block;
use crate::mmio;
use crate::net;
use crate::proc;
use crate::shell;

/// Run the kernel event loop forever (exits via `SYS_SHUTDOWN_ADDR`).
pub fn run_forever() -> ! {
    let mut eof_drain_deadline: Option<u64> = None;

    loop {
        let now_ms = mmio::timer_now_ms();
        let mut hw = mmio::evt_pending();

        // Acknowledge edge-latched hardware events; UART/NET are level-checked below.
        let ack_bits = hw & (mmio::EVT_HW_TIMER | mmio::EVT_HW_WAKE | mmio::EVT_HW_DISK);
        if ack_bits != 0 {
            mmio::evt_ack(ack_bits);
        }

        // Non-blocking Ethernet / ARP / IPv4 / ICMP / UDP / TCP poll.
        if net::poll(now_ms as u32) {
            hw |= mmio::EVT_HW_NET_RX;
        }

        // Level-check UART RX readiness / EOF.
        let uart_ready = mmio::uart_rx_ready();
        let uart_eof = mmio::uart_rx_eof();
        if uart_ready || (uart_eof && proc::fg_pid() != 0) {
            hw |= mmio::EVT_HW_UART_RX;
        }

        // Drive shell input & reaping.
        shell::poll_input(hw);

        // Drive all ready / woken user applications cooperatively.
        let app_ready = proc::poll_all(hw, now_ms);

        // Reap any app that finished during this tick and re-emit prompt immediately.
        shell::post_poll();

        // Explicit `shutdown [code]` command exits immediately after flushing FS.
        if let Some(code) = shell::take_shutdown_code() {
            // Best-effort single poll so any pending TCP FIN frames leave TX queue.
            let _ = net::poll(mmio::timer_now_ms() as u32);
            block::flush();
            mmio::sys_shutdown(code);
        }

        // Graceful shutdown on scripted UART EOF once foreground + background apps finish.
        if shell::is_eof_idle() {
            if net::has_active_sockets() {
                let dl = *eof_drain_deadline.get_or_insert(mmio::u64_sat_add(now_ms, 100));
                if !mmio::u64_lt(now_ms, dl) {
                    block::flush();
                    mmio::sys_shutdown(0);
                }
            } else {
                block::flush();
                mmio::sys_shutdown(0);
            }
        } else {
            eof_drain_deadline = None;
        }

        // Avoid idle sleep if any task is immediately runnable or has buffered socket events.
        if app_ready || proc::any_ready() || proc::any_net_pending() {
            continue;
        }
        if proc::fg_pid() == 0 && !shell::stdin_eof() && mmio::uart_rx_ready() {
            continue;
        }

        // Compute combined hardware wait mask & earliest timer deadline across all tasks.
        let (mut wait_mask, mut earliest) = proc::wait_requirements();
        if proc::fg_pid() == 0 && !shell::stdin_eof() {
            wait_mask |= mmio::EVT_HW_UART_RX;
        }
        if net::link_up() {
            wait_mask |= mmio::EVT_HW_NET_RX;
        }
        wait_mask |= mmio::EVT_HW_WAKE;

        if let Some(dl) = eof_drain_deadline {
            earliest = Some(match earliest {
                Some(prev) => mmio::u64_min(prev, dl),
                None => dl,
            });
        }

        let timeout_ms = if let Some(dl) = earliest {
            let now2 = mmio::timer_now_ms();
            if !mmio::u64_lt(now2, dl) {
                continue;
            }
            mmio::timer_arm(dl);
            wait_mask |= mmio::EVT_HW_TIMER;
            (dl - now2).min(5000) as u32
        } else {
            mmio::timer_disarm();
            0
        };

        // Pause host neural inference until any masked event or timer wakes us.
        let _ = mmio::evt_wait(wait_mask, timeout_ms);
    }
}
