//! Zero-allocation formatting and output helpers for kernel console & redirection.

use crate::mmio;

/// Fixed-capacity stack byte buffer implementing `core::fmt::Write`.
pub struct BufWriter<'a> {
    buf: &'a mut [u8],
    len: usize,
}

impl<'a> BufWriter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, len: 0 }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) {
        let avail = self.buf.len().saturating_sub(self.len);
        let take = avail.min(bytes.len());
        self.buf[self.len..self.len + take].copy_from_slice(&bytes[..take]);
        self.len += take;
    }

    pub fn push_str(&mut self, s: &str) {
        self.push_bytes(s.as_bytes());
    }

    pub fn push_u64(&mut self, v: u64) {
        let mut tmp = [0u8; 20];
        let s = fmt_u64_decimal(v, &mut tmp);
        self.push_str(s);
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl<'a> core::fmt::Write for BufWriter<'a> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

/// Immediate UART writer implementing `core::fmt::Write`.
pub struct UartWriter;

impl core::fmt::Write for UartWriter {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        mmio::uart_write_str(s);
        Ok(())
    }
}

pub fn fmt_u32_decimal(mut v: u32, out: &mut [u8; 10]) -> &str {
    let mut pos = out.len();
    loop {
        pos -= 1;
        out[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    core::str::from_utf8(&out[pos..]).unwrap_or("0")
}

pub fn fmt_u64_decimal(mut v: u64, out: &mut [u8; 20]) -> &str {
    if v <= u32::MAX as u64 {
        let mut tmp = [0u8; 10];
        let s = fmt_u32_decimal(v as u32, &mut tmp);
        let start = out.len() - s.len();
        out[start..].copy_from_slice(s.as_bytes());
        return core::str::from_utf8(&out[start..]).unwrap_or("0");
    }
    let mut pos = out.len();
    loop {
        pos -= 1;
        out[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    core::str::from_utf8(&out[pos..]).unwrap_or("0")
}

/// Parse an unsigned decimal integer (`u32`).
pub fn parse_u32(s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut val: u32 = 0;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(val)
}

/// Parse a signed decimal integer (`i32`).
pub fn parse_i32(s: &str) -> Option<i32> {
    if let Some(rest) = s.strip_prefix('-') {
        let u = parse_u32(rest)?;
        if u > (i32::MAX as u32) + 1 {
            None
        } else if u == (i32::MAX as u32) + 1 {
            Some(i32::MIN)
        } else {
            Some(-(u as i32))
        }
    } else if let Some(rest) = s.strip_prefix('+') {
        let u = parse_u32(rest)?;
        if u > i32::MAX as u32 {
            None
        } else {
            Some(u as i32)
        }
    } else {
        let u = parse_u32(s)?;
        if u > i32::MAX as u32 {
            None
        } else {
            Some(u as i32)
        }
    }
}

/// Print formatted text directly to UART TX.
#[macro_export]
macro_rules! kprint {
    ($($arg:tt)*) => {{
        use core::fmt::Write as _;
        let _ = write!($crate::fmt::UartWriter, $($arg)*);
    }};
}

#[macro_export]
macro_rules! kprintln {
    () => {
        $crate::mmio::uart_write_str("\n")
    };
    ($($arg:tt)*) => {{
        use core::fmt::Write as _;
        let _ = write!($crate::fmt::UartWriter, $($arg)*);
        $crate::mmio::uart_write_str("\n");
    }};
}
