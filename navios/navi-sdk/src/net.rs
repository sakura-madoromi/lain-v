//! Cooperative async TCP sockets and raw Ethernet frame networking.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

use navi_abi::{AbiNetStats, ERR_AGAIN, EVT_NET_RX, EVT_TIMER};

use crate::{runtime, time};

/// Non-blocking / async TCP server listener owned by the kernel TCP/IP stack.
pub struct TcpListener {
    handle: i32,
}

impl TcpListener {
    /// Listen for incoming TCP connections on `port`.
    #[inline]
    pub fn bind(port: u16) -> Result<Self, i32> {
        let api = runtime::api();
        let rc = (api.net_tcp_listen)(port);
        if rc < 0 {
            Err(rc)
        } else {
            Ok(Self { handle: rc })
        }
    }

    #[inline]
    pub fn raw_handle(&self) -> i32 {
        self.handle
    }

    /// Non-blocking accept. Returns `Ok(None)` if no connection is pending (`ERR_AGAIN`).
    #[inline]
    pub fn try_accept(&self) -> Result<Option<TcpStream>, i32> {
        let api = runtime::api();
        let rc = (api.net_tcp_accept)(self.handle);
        if rc == ERR_AGAIN {
            Ok(None)
        } else if rc < 0 {
            Err(rc)
        } else {
            Ok(Some(TcpStream { handle: rc }))
        }
    }

    /// Asynchronously accept an incoming TCP connection, suspending on `EVT_NET_RX`.
    #[inline]
    pub fn accept(&self) -> AcceptFuture<'_> {
        AcceptFuture { listener: self }
    }

    /// Asynchronously accept an incoming connection with a relative timeout in milliseconds.
    ///
    /// Returns `Ok(None)` if `timeout_ms` elapses before a connection arrives.
    #[inline]
    pub fn accept_timeout(&self, timeout_ms: u32) -> AcceptTimeoutFuture<'_> {
        AcceptTimeoutFuture {
            listener: self,
            deadline_ms: time::now_ms().saturating_add(timeout_ms as u64),
        }
    }

    /// Explicitly close the listener and return any kernel error.
    #[inline]
    pub fn close(mut self) -> Result<(), i32> {
        let h = self.handle;
        self.handle = -1;
        if h < 0 {
            return Ok(());
        }
        let rc = (runtime::api().net_tcp_close)(h);
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }
}

impl Drop for TcpListener {
    fn drop(&mut self) {
        if self.handle >= 0 {
            if let Some(api) = runtime::try_api() {
                let _ = (api.net_tcp_close)(self.handle);
            }
            self.handle = -1;
        }
    }
}

/// Future returned by [`TcpListener::accept`].
pub struct AcceptFuture<'a> {
    listener: &'a TcpListener,
}

impl Future for AcceptFuture<'_> {
    type Output = Result<TcpStream, i32>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.listener.try_accept() {
            Ok(Some(stream)) => Poll::Ready(Ok(stream)),
            Ok(None) => {
                runtime::request_wait(EVT_NET_RX, 0);
                Poll::Pending
            }
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Future returned by [`TcpListener::accept_timeout`].
pub struct AcceptTimeoutFuture<'a> {
    listener: &'a TcpListener,
    deadline_ms: u64,
}

impl Future for AcceptTimeoutFuture<'_> {
    type Output = Result<Option<TcpStream>, i32>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.listener.try_accept() {
            Ok(Some(stream)) => return Poll::Ready(Ok(Some(stream))),
            Err(e) => return Poll::Ready(Err(e)),
            Ok(None) => {}
        }
        let now = time::now_ms();
        if now >= self.deadline_ms {
            return Poll::Ready(Ok(None));
        }
        let rem = (self.deadline_ms - now).min(u32::MAX as u64) as u32;
        runtime::request_wait(EVT_NET_RX | EVT_TIMER, rem);
        Poll::Pending
    }
}

/// Connected non-blocking / async TCP stream owned by the kernel TCP/IP stack.
pub struct TcpStream {
    handle: i32,
}

impl TcpStream {
    #[inline]
    pub const fn from_raw_handle(handle: i32) -> Self {
        Self { handle }
    }

    #[inline]
    pub fn raw_handle(&self) -> i32 {
        self.handle
    }

    /// Non-blocking TCP read.
    ///
    /// Returns:
    /// - `Ok(Some(n))` with `n > 0` for received payload bytes.
    /// - `Ok(Some(0))` when the remote peer closed the connection (EOF).
    /// - `Ok(None)` when no data is available yet (`ERR_AGAIN`).
    /// - `Err(errno)` on error.
    #[inline]
    pub fn try_read(&self, buf: &mut [u8]) -> Result<Option<usize>, i32> {
        if buf.is_empty() {
            return Ok(Some(0));
        }
        let api = runtime::api();
        let rc = (api.net_tcp_recv)(self.handle, buf.as_mut_ptr(), buf.len());
        if rc == ERR_AGAIN {
            Ok(None)
        } else if rc < 0 {
            Err(rc)
        } else {
            Ok(Some(rc as usize))
        }
    }

    /// Asynchronously read bytes into `buf`, suspending on `EVT_NET_RX` on `ERR_AGAIN`.
    /// Returns `Ok(0)` on peer EOF.
    #[inline]
    pub fn read<'a>(&'a self, buf: &'a mut [u8]) -> TcpReadFuture<'a> {
        TcpReadFuture { stream: self, buf }
    }

    /// Asynchronously read bytes with a relative timeout in milliseconds.
    /// Returns `Ok(None)` on timeout, `Ok(Some(0))` on peer EOF.
    #[inline]
    pub fn read_timeout<'a>(&'a self, buf: &'a mut [u8], timeout_ms: u32) -> TcpReadTimeoutFuture<'a> {
        TcpReadTimeoutFuture {
            stream: self,
            buf,
            deadline_ms: time::now_ms().saturating_add(timeout_ms as u64),
        }
    }

    /// Non-blocking TCP write. Returns `Ok(None)` on `ERR_AGAIN`.
    #[inline]
    pub fn try_write(&self, data: &[u8]) -> Result<Option<usize>, i32> {
        if data.is_empty() {
            return Ok(Some(0));
        }
        let api = runtime::api();
        let rc = (api.net_tcp_send)(self.handle, data.as_ptr(), data.len());
        if rc == ERR_AGAIN {
            Ok(None)
        } else if rc < 0 {
            Err(rc)
        } else {
            Ok(Some(rc as usize))
        }
    }

    /// Asynchronously write at least one chunk of `data`.
    #[inline]
    pub fn write<'a>(&'a self, data: &'a [u8]) -> TcpWriteFuture<'a> {
        TcpWriteFuture { stream: self, data }
    }

    /// Asynchronously write all bytes of `data`, suspending on `EVT_NET_RX` if TX window is full.
    #[inline]
    pub fn write_all<'a>(&'a self, data: &'a [u8]) -> TcpWriteAllFuture<'a> {
        TcpWriteAllFuture {
            stream: self,
            data,
            offset: 0,
        }
    }

    /// Explicitly close this TCP connection.
    #[inline]
    pub fn close(mut self) -> Result<(), i32> {
        let h = self.handle;
        self.handle = -1;
        if h < 0 {
            return Ok(());
        }
        let rc = (runtime::api().net_tcp_close)(h);
        if rc < 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }
}

impl Drop for TcpStream {
    fn drop(&mut self) {
        if self.handle >= 0 {
            if let Some(api) = runtime::try_api() {
                let _ = (api.net_tcp_close)(self.handle);
            }
            self.handle = -1;
        }
    }
}

/// Future returned by [`TcpStream::read`].
pub struct TcpReadFuture<'a> {
    stream: &'a TcpStream,
    buf: &'a mut [u8],
}

impl Future for TcpReadFuture<'_> {
    type Output = Result<usize, i32>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let stream = self.stream;
        match stream.try_read(self.buf) {
            Ok(Some(n)) => Poll::Ready(Ok(n)),
            Ok(None) => {
                runtime::request_wait(EVT_NET_RX, 0);
                Poll::Pending
            }
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Future returned by [`TcpStream::read_timeout`].
pub struct TcpReadTimeoutFuture<'a> {
    stream: &'a TcpStream,
    buf: &'a mut [u8],
    deadline_ms: u64,
}

impl Future for TcpReadTimeoutFuture<'_> {
    type Output = Result<Option<usize>, i32>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        let stream = self.stream;
        match stream.try_read(self.buf) {
            Ok(Some(n)) => return Poll::Ready(Ok(Some(n))),
            Err(e) => return Poll::Ready(Err(e)),
            Ok(None) => {}
        }
        let now = time::now_ms();
        if now >= self.deadline_ms {
            return Poll::Ready(Ok(None));
        }
        let rem = (self.deadline_ms - now).min(u32::MAX as u64) as u32;
        runtime::request_wait(EVT_NET_RX | EVT_TIMER, rem);
        Poll::Pending
    }
}

/// Future returned by [`TcpStream::write`].
pub struct TcpWriteFuture<'a> {
    stream: &'a TcpStream,
    data: &'a [u8],
}

impl Future for TcpWriteFuture<'_> {
    type Output = Result<usize, i32>;

    fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.stream.try_write(self.data) {
            Ok(Some(n)) => Poll::Ready(Ok(n)),
            Ok(None) => {
                runtime::request_wait(EVT_NET_RX, 0);
                Poll::Pending
            }
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Future returned by [`TcpStream::write_all`].
pub struct TcpWriteAllFuture<'a> {
    stream: &'a TcpStream,
    data: &'a [u8],
    offset: usize,
}

impl Future for TcpWriteAllFuture<'_> {
    type Output = Result<(), i32>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        while self.offset < self.data.len() {
            match self.stream.try_write(&self.data[self.offset..]) {
                Ok(Some(0)) => {
                    runtime::request_yield();
                    return Poll::Pending;
                }
                Ok(Some(n)) => {
                    self.offset += n;
                }
                Ok(None) => {
                    runtime::request_wait(EVT_NET_RX, 0);
                    return Poll::Pending;
                }
                Err(e) => return Poll::Ready(Err(e)),
            }
        }
        Poll::Ready(Ok(()))
    }
}

/// Non-blocking receive of one raw Ethernet frame.
/// Returns `Ok(None)` if no frame is currently queued.
#[inline]
pub fn recv_raw(buf: &mut [u8]) -> Result<Option<usize>, i32> {
    let api = runtime::api();
    let rc = (api.net_rx_frame)(buf.as_mut_ptr(), buf.len());
    if rc == 0 || rc == ERR_AGAIN {
        Ok(None)
    } else if rc < 0 {
        Err(rc)
    } else {
        Ok(Some(rc as usize))
    }
}

/// Future returned by [`recv_raw_async`].
pub struct RawRecvFuture<'a> {
    buf: &'a mut [u8],
}

impl Future for RawRecvFuture<'_> {
    type Output = Result<usize, i32>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        match recv_raw(self.buf) {
            Ok(Some(n)) => Poll::Ready(Ok(n)),
            Ok(None) => {
                runtime::request_wait(EVT_NET_RX, 0);
                Poll::Pending
            }
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

/// Asynchronously receive one raw Ethernet frame, suspending on `EVT_NET_RX`.
#[inline]
pub fn recv_raw_async(buf: &mut [u8]) -> RawRecvFuture<'_> {
    RawRecvFuture { buf }
}

/// Transmit one raw Ethernet frame.
#[inline]
pub fn send_raw(frame: &[u8]) -> Result<usize, i32> {
    let api = runtime::api();
    let rc = (api.net_tx_frame)(frame.as_ptr(), frame.len());
    if rc < 0 {
        Err(rc)
    } else {
        Ok(rc as usize)
    }
}

/// Query kernel network stack & virtual NIC statistics.
#[inline]
pub fn stats() -> Result<AbiNetStats, i32> {
    let api = runtime::api();
    let mut out = AbiNetStats::default();
    let rc = (api.net_stats)(&mut out);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(out)
    }
}
