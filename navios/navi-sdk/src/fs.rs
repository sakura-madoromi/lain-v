//! Ergonomic wrappers for NAVI OS persistent filesystem syscalls.

use navi_abi::{AbiDirEntry, AbiStat, WRITE_APPEND, WRITE_CREATE, WRITE_TRUNCATE};

use crate::runtime;

/// Read from the start of `path` into `buf`, returning bytes read (`0` on empty/EOF).
#[inline]
pub fn read(path: &str, buf: &mut [u8]) -> Result<usize, i32> {
    read_at(path, 0, buf)
}

/// Read from `path` starting at byte `offset` into `buf`, returning bytes read.
#[inline]
pub fn read_at(path: &str, offset: u32, buf: &mut [u8]) -> Result<usize, i32> {
    let api = runtime::api();
    let rc = (api.fs_read)(
        path.as_ptr(),
        path.len(),
        offset,
        buf.as_mut_ptr(),
        buf.len(),
    );
    if rc < 0 {
        Err(rc)
    } else {
        Ok(rc as usize)
    }
}

/// Create or truncate `path` and write `data` at offset 0.
#[inline]
pub fn write(path: &str, data: &[u8]) -> Result<usize, i32> {
    write_at(path, 0, data, WRITE_CREATE | WRITE_TRUNCATE)
}

/// Write `data` to `path` at `offset` with explicit `WRITE_*` flags.
#[inline]
pub fn write_at(path: &str, offset: u32, data: &[u8], flags: u32) -> Result<usize, i32> {
    let api = runtime::api();
    let rc = (api.fs_write)(
        path.as_ptr(),
        path.len(),
        offset,
        data.as_ptr(),
        data.len(),
        flags,
    );
    if rc < 0 {
        Err(rc)
    } else {
        Ok(rc as usize)
    }
}

/// Append `data` to `path` (creating the file if it does not exist).
#[inline]
pub fn append(path: &str, data: &[u8]) -> Result<usize, i32> {
    write_at(path, 0, data, WRITE_CREATE | WRITE_APPEND)
}

/// Query file or directory metadata for `path`.
#[inline]
pub fn stat(path: &str) -> Result<AbiStat, i32> {
    let api = runtime::api();
    let mut out = AbiStat::default();
    let rc = (api.fs_stat)(path.as_ptr(), path.len(), &mut out);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(out)
    }
}

/// Create a directory at `path`.
#[inline]
pub fn mkdir(path: &str) -> Result<(), i32> {
    let api = runtime::api();
    let rc = (api.fs_mkdir)(path.as_ptr(), path.len());
    if rc < 0 {
        Err(rc)
    } else {
        Ok(())
    }
}

/// Remove a file or empty directory at `path`.
#[inline]
pub fn remove(path: &str) -> Result<(), i32> {
    let api = runtime::api();
    let rc = (api.fs_remove)(path.as_ptr(), path.len());
    if rc < 0 {
        Err(rc)
    } else {
        Ok(())
    }
}

/// Read the `index`-th directory entry under `path`.
///
/// Returns `Ok(Some(entry))` if present, `Ok(None)` when `index` is past the end.
#[inline]
pub fn readdir(path: &str, index: u32) -> Result<Option<AbiDirEntry>, i32> {
    let api = runtime::api();
    let mut out = AbiDirEntry::default();
    let rc = (api.fs_readdir)(path.as_ptr(), path.len(), index, &mut out);
    if rc < 0 {
        Err(rc)
    } else if rc == 0 {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}
