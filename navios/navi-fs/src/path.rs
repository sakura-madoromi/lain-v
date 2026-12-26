//! Zero-allocation path normalization and validation helpers.

use crate::{FsError, MAX_NAME_LEN, MAX_PATH_LEN};

const MAX_COMPONENTS: usize = 32;

/// Fixed-capacity normalized UTF-8 path buffer (`no_std` friendly).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathBuf {
    bytes: [u8; MAX_PATH_LEN],
    len: usize,
}

impl PathBuf {
    pub const fn new() -> Self {
        Self {
            bytes: [0u8; MAX_PATH_LEN],
            len: 0,
        }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        // Safety: only validated UTF-8 bytes from `&str` inputs and `'/'` are pushed.
        unsafe { core::str::from_utf8_unchecked(&self.bytes[..self.len]) }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Default for PathBuf {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate a single file or directory component name.
///
/// Rejects empty names, names > 24 bytes, `.`, `..`, `/`, and NUL bytes.
pub fn validate_name(name: &str) -> Result<&[u8], FsError> {
    let bytes = name.as_bytes();
    if bytes.is_empty() {
        return Err(FsError::InvalidName);
    }
    if bytes.len() > MAX_NAME_LEN {
        return Err(FsError::NameTooLong);
    }
    if bytes == b"." || bytes == b".." {
        return Err(FsError::InvalidName);
    }
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' || bytes[i] == 0 {
            return Err(FsError::InvalidName);
        }
        i += 1;
    }
    Ok(bytes)
}

/// Resolve `input` relative to `cwd` into a normalized absolute path written to `out`.
///
/// Handles repeated slashes, `.`, and `..` (clamping `..` at `/`).
/// Returns the number of bytes written to `out`.
pub fn resolve_path(cwd: &str, input: &str, out: &mut [u8]) -> Result<usize, FsError> {
    if input.is_empty() {
        return Err(FsError::InvalidPath);
    }
    if crate::bytes_contain(input.as_bytes(), 0) || crate::bytes_contain(cwd.as_bytes(), 0) {
        return Err(FsError::InvalidPath);
    }

    // Store component byte slices as (start, len) inside an internal staging buffer.
    // We push cwd components first when `input` is relative.
    let mut comp_buf = [0u8; MAX_PATH_LEN];
    let mut comp_off = 0usize;
    let mut starts = [0usize; MAX_COMPONENTS];
    let mut lens = [0usize; MAX_COMPONENTS];
    let mut depth = 0usize;

    let sources: [&str; 2] = if input.starts_with('/') {
        ["", input]
    } else {
        let base = if cwd.is_empty() { "/" } else { cwd };
        [base, input]
    };

    let mut s_idx = 0;
    while s_idx < 2 {
        let src = sources[s_idx].as_bytes();
        let mut i = 0;
        while i < src.len() {
            while i < src.len() && src[i] == b'/' {
                i += 1;
            }
            if i >= src.len() {
                break;
            }
            let start = i;
            while i < src.len() && src[i] != b'/' {
                i += 1;
            }
            let part = &src[start..i];
            if part == b"." {
                continue;
            }
            if part == b".." {
                if depth > 0 {
                    depth -= 1;
                    comp_off = starts[depth];
                }
                continue;
            }
            if part.len() > MAX_NAME_LEN {
                return Err(FsError::NameTooLong);
            }
            if depth >= MAX_COMPONENTS || comp_off + part.len() > MAX_PATH_LEN {
                return Err(FsError::InvalidPath);
            }
            comp_buf[comp_off..comp_off + part.len()].copy_from_slice(part);
            starts[depth] = comp_off;
            lens[depth] = part.len();
            comp_off += part.len();
            depth += 1;
        }
        s_idx += 1;
    }

    if depth == 0 {
        if out.is_empty() {
            return Err(FsError::BufferTooSmall);
        }
        out[0] = b'/';
        return Ok(1);
    }

    let mut total = 0usize;
    let mut k = 0;
    while k < depth {
        total += 1 + lens[k];
        k += 1;
    }
    if total > out.len() {
        return Err(FsError::BufferTooSmall);
    }

    let mut pos = 0usize;
    let mut k = 0;
    while k < depth {
        out[pos] = b'/';
        pos += 1;
        let st = starts[k];
        let ln = lens[k];
        out[pos..pos + ln].copy_from_slice(&comp_buf[st..st + ln]);
        pos += ln;
        k += 1;
    }
    Ok(pos)
}

/// Resolve `input` relative to `cwd` into a fixed-size `PathBuf`.
pub fn resolve_path_to_buf(cwd: &str, input: &str) -> Result<PathBuf, FsError> {
    let mut buf = PathBuf::new();
    let n = resolve_path(cwd, input, &mut buf.bytes)?;
    buf.len = n;
    Ok(buf)
}

/// Split a normalized non-root absolute path into `(parent, leaf_name)`.
pub fn split_parent(normalized: &str) -> Result<(&str, &str), FsError> {
    if normalized == "/" || !normalized.starts_with('/') {
        return Err(FsError::InvalidPath);
    }
    let bytes = normalized.as_bytes();
    let mut slash = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' {
            slash = i;
        }
        i += 1;
    }
    let parent = if slash == 0 { "/" } else { &normalized[..slash] };
    let leaf = &normalized[slash + 1..];
    if leaf.is_empty() {
        return Err(FsError::InvalidPath);
    }
    Ok((parent, leaf))
}
