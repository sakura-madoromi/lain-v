//! Zero-heap stack-buffered console stdout output.

use core::fmt::{self, Write};

use crate::runtime;

const STACK_BUF_LEN: usize = 256;

/// Write raw bytes directly to kernel stdout.
#[inline]
pub fn write_bytes(data: &[u8]) -> i32 {
    if data.is_empty() {
        return 0;
    }
    let Some(api) = runtime::try_api() else {
        return navi_abi::ERR_INVAL;
    };
    (api.write_stdout)(data.as_ptr(), data.len())
}

/// Write a UTF-8 string directly to kernel stdout.
#[inline]
pub fn write_str(s: &str) -> i32 {
    write_bytes(s.as_bytes())
}

/// Stack-buffered `core::fmt::Write` adapter that batches bytes before calling `write_stdout`.
pub struct StackConsoleWriter {
    buf: [u8; STACK_BUF_LEN],
    len: usize,
}

impl StackConsoleWriter {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; STACK_BUF_LEN],
            len: 0,
        }
    }

    #[inline]
    pub fn flush(&mut self) {
        if self.len > 0 {
            let _ = write_bytes(&self.buf[..self.len]);
            self.len = 0;
        }
    }
}

impl Default for StackConsoleWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl Write for StackConsoleWriter {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let mut bytes = s.as_bytes();
        while !bytes.is_empty() {
            let space = STACK_BUF_LEN - self.len;
            if space == 0 {
                self.flush();
                continue;
            }
            let take = bytes.len().min(space);
            self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
            self.len += take;
            bytes = &bytes[take..];
            if self.len == STACK_BUF_LEN {
                self.flush();
            }
        }
        Ok(())
    }
}

impl Drop for StackConsoleWriter {
    fn drop(&mut self) {
        self.flush();
    }
}

#[doc(hidden)]
pub fn _print(args: fmt::Arguments<'_>) {
    let mut w = StackConsoleWriter::new();
    let _ = w.write_fmt(args);
    w.flush();
}

#[doc(hidden)]
pub fn _println(args: fmt::Arguments<'_>) {
    let mut w = StackConsoleWriter::new();
    let _ = w.write_fmt(args);
    let _ = w.write_str("\n");
    w.flush();
}
