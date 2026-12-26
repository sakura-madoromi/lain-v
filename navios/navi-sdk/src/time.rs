//! Monotonic time and timer-based cooperative sleep/event waiting.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

use navi_abi::EVT_TIMER;

use crate::runtime;

/// Current monotonic system uptime in milliseconds.
#[inline]
pub fn now_ms() -> u64 {
    (runtime::api().now_ms)()
}

/// Future returned by [`sleep_ms`].
pub struct SleepFuture {
    deadline_ms: u64,
}

impl Future for SleepFuture {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let now = now_ms();
        if now >= self.deadline_ms {
            return Poll::Ready(());
        }
        let rem = self.deadline_ms - now;
        let timeout = if rem > u32::MAX as u64 {
            u32::MAX
        } else {
            rem as u32
        };
        runtime::request_wait(EVT_TIMER, timeout);
        Poll::Pending
    }
}

/// Cooperatively sleep for at least `ms` milliseconds using `PollStatus::Wait` + `EVT_TIMER`.
#[inline]
pub fn sleep_ms(ms: u64) -> SleepFuture {
    SleepFuture {
        deadline_ms: now_ms().saturating_add(ms),
    }
}

/// Future returned by [`wait_events`].
pub struct WaitEventsFuture {
    event_mask: u32,
    timeout_ms: u32,
    parked: bool,
}

impl Future for WaitEventsFuture {
    type Output = u32;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.parked {
            Poll::Ready(runtime::fired_events())
        } else {
            self.parked = true;
            runtime::request_wait(self.event_mask, self.timeout_ms);
            Poll::Pending
        }
    }
}

/// Suspend once waiting for any bit in `event_mask` or `timeout_ms` ms (`0` = no timeout).
///
/// Resolves to the `fired_events` bitmask reported on the waking `APP_CMD_POLL`.
#[inline]
pub fn wait_events(event_mask: u32, timeout_ms: u32) -> WaitEventsFuture {
    WaitEventsFuture {
        event_mask,
        timeout_ms,
        parked: false,
    }
}
