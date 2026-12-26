//! Non-blocking and cooperative async console stdin helpers.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

use navi_abi::EVT_UART_RX;

use crate::runtime;

/// Non-blocking read from stdin into `buf`.
///
/// Returns:
/// - `Ok(n)` with `n > 0` if bytes were read.
/// - `Ok(0)` if the stdin FIFO is currently empty.
/// - `Err(code)` on EOF (`ERR_EOF`) or error.
#[inline]
pub fn try_read(buf: &mut [u8]) -> Result<usize, i32> {
    if buf.is_empty() {
        return Ok(0);
    }
    let api = runtime::api();
    let rc = (api.read_stdin)(buf.as_mut_ptr(), buf.len());
    if rc < 0 {
        Err(rc)
    } else {
        Ok(rc as usize)
    }
}

/// Future returned by [`read_byte`].
pub struct ReadByteFuture;

impl Future for ReadByteFuture {
    type Output = Result<u8, i32>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut b = [0u8; 1];
        match try_read(&mut b) {
            Ok(0) => {
                runtime::request_wait(EVT_UART_RX, 0);
                Poll::Pending
            }
            Ok(_) => Poll::Ready(Ok(b[0])),
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Asynchronously read a single byte from stdin, suspending on `EVT_UART_RX` when empty.
#[inline]
pub fn read_byte() -> ReadByteFuture {
    ReadByteFuture
}

/// Future returned by [`read`].
pub struct ReadStdinFuture<'a> {
    buf: &'a mut [u8],
}

impl Future for ReadStdinFuture<'_> {
    type Output = Result<usize, i32>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.buf.is_empty() {
            return Poll::Ready(Ok(0));
        }
        match try_read(self.buf) {
            Ok(0) => {
                runtime::request_wait(EVT_UART_RX, 0);
                Poll::Pending
            }
            Ok(n) => Poll::Ready(Ok(n)),
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Asynchronously read at least one byte from stdin into `buf`.
#[inline]
pub fn read(buf: &mut [u8]) -> ReadStdinFuture<'_> {
    ReadStdinFuture { buf }
}

/// Asynchronously read a line up to `\n` (stripped, along with optional trailing `\r`) into `buf`.
///
/// Returns the number of bytes written to `buf`. On EOF after reading partial bytes, returns
/// `Ok(len)`; on immediate EOF with zero bytes read, returns `Err(ERR_EOF)`.
pub async fn read_line(buf: &mut [u8]) -> Result<usize, i32> {
    let mut len = 0usize;
    while len < buf.len() {
        match read_byte().await {
            Ok(b'\n') => break,
            Ok(b'\r') => continue,
            Ok(b) => {
                buf[len] = b;
                len += 1;
            }
            Err(e) => {
                if len > 0 {
                    return Ok(len);
                }
                return Err(e);
            }
        }
    }
    Ok(len)
}
