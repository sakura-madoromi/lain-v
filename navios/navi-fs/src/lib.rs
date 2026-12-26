//! Persistent `no_std` 512-byte-sector filesystem for NAVI OS (`NAVIFS01`).
//!
//! Designed for zero-allocation execution on RV32IM bare-metal kernels as well
//! as host tooling (`std` feature enabled). All on-disk integers are stored
//! Little-Endian and accessed exclusively via `from_le_bytes` / `to_le_bytes`.

#![cfg_attr(not(feature = "std"), no_std)]

pub mod format;
pub mod fs;
pub mod mem_dev;
pub mod path;

pub use format::{
    DirEntry, FsStats, FsckReport, Inode, NodeKind, Stat, Superblock,
};
pub use fs::NaviFs;
pub use mem_dev::MemBlockDevice;
#[cfg(feature = "std")]
pub use mem_dev::{FileBlockDevice, VecBlockDevice};
pub use path::{resolve_path, resolve_path_to_buf, split_parent, validate_name, PathBuf};

/// Fixed sector and block size in bytes.
pub const SECTOR_SIZE: usize = 512;

/// Filesystem superblock magic bytes (`"NAVIFS01"`).
pub const MAGIC: [u8; 8] = *b"NAVIFS01";

/// On-disk filesystem format version.
pub const VERSION: u32 = 1;

/// Root directory inode index.
pub const ROOT_INODE: u32 = 0;

/// Serialized inode size in bytes (8 per sector).
pub const INODE_SIZE: usize = 64;

/// Number of inodes stored in one 512-byte sector.
pub const INODES_PER_SECTOR: usize = SECTOR_SIZE / INODE_SIZE;

/// Serialized directory entry size in bytes (16 per sector).
pub const DIR_ENTRY_SIZE: usize = 32;

/// Number of directory entries stored in one 512-byte sector.
pub const DIR_ENTRIES_PER_SECTOR: usize = SECTOR_SIZE / DIR_ENTRY_SIZE;

/// Maximum UTF-8 byte length of a single file or directory name.
pub const MAX_NAME_LEN: usize = 24;

/// Maximum byte length of a normalized path in `no_std` helpers.
pub const MAX_PATH_LEN: usize = 256;

/// Number of direct sector pointers embedded in each inode.
pub const DIRECT_BLOCKS: usize = 10;

/// Number of `u32` sector pointers stored in one indirect sector.
pub const PTRS_PER_SECTOR: usize = SECTOR_SIZE / 4;

/// Maximum addressable data sectors per file or directory.
///
/// 10 direct + 128 single-indirect + 128*128 double-indirect = 16,522 sectors
/// (8,459,264 bytes, ~8.07 MiB).
pub const MAX_FILE_BLOCKS: usize =
    DIRECT_BLOCKS + PTRS_PER_SECTOR + PTRS_PER_SECTOR * PTRS_PER_SECTOR;

/// Maximum addressable file size in bytes.
pub const MAX_FILE_SIZE: u64 = (MAX_FILE_BLOCKS as u64) * (SECTOR_SIZE as u64);

/// Sentinel stored in unused directory entry `inode` fields.
pub const UNUSED_INODE: u32 = 0xFFFF_FFFF;

/// Sentinel stored in unallocated inode block pointers (sector 0 is the superblock).
pub const FREE_BLOCK: u32 = 0;

/// Default NAVI OS image size in sectors (2 MiB = 4096 sectors).
pub const DEFAULT_IMAGE_SECTORS: u32 = 4096;

/// Minimum supported disk image size in sectors (64 KiB = 128 sectors).
pub const MIN_IMAGE_SECTORS: u32 = 128;

/// Error type returned by block devices and filesystem operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsError {
    IoError,
    OutOfRange,
    ReadOnly,
    InvalidMagic,
    UnsupportedVersion,
    CorruptSuperblock,
    InvalidImage,
    NotFound,
    AlreadyExists,
    NotADirectory,
    IsADirectory,
    DirectoryNotEmpty,
    InvalidPath,
    InvalidName,
    NameTooLong,
    NoSpace,
    NoInodes,
    FileTooLarge,
    CorruptInode,
    CorruptDirectory,
    BufferTooSmall,
}

#[cfg(feature = "std")]
impl core::fmt::Display for FsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            FsError::IoError => "block device I/O error",
            FsError::OutOfRange => "sector index out of range",
            FsError::ReadOnly => "block device is read-only",
            FsError::InvalidMagic => "invalid filesystem magic",
            FsError::UnsupportedVersion => "unsupported filesystem version",
            FsError::CorruptSuperblock => "corrupt superblock checksum or fields",
            FsError::InvalidImage => "invalid filesystem image geometry",
            FsError::NotFound => "file or directory not found",
            FsError::AlreadyExists => "file or directory already exists",
            FsError::NotADirectory => "not a directory",
            FsError::IsADirectory => "is a directory",
            FsError::DirectoryNotEmpty => "directory not empty",
            FsError::InvalidPath => "invalid path",
            FsError::InvalidName => "invalid entry name",
            FsError::NameTooLong => "entry name exceeds 24 bytes",
            FsError::NoSpace => "no free data blocks",
            FsError::NoInodes => "no free inodes",
            FsError::FileTooLarge => "file exceeds maximum addressable size",
            FsError::CorruptInode => "corrupt inode metadata",
            FsError::CorruptDirectory => "corrupt directory entry",
            FsError::BufferTooSmall => "caller buffer is too small",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for FsError {}

/// Abstract 512-byte sector block device.
pub trait BlockDevice {
    fn num_sectors(&self) -> u32;
    fn read_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR_SIZE]) -> Result<(), FsError>;
    fn write_sector(&mut self, lba: u32, buf: &[u8; SECTOR_SIZE]) -> Result<(), FsError>;
    fn flush(&mut self) -> Result<(), FsError>;
}

/// Simple, alignment-safe FNV-1a 32-bit checksum over `buf`, skipping `[skip_start, skip_end)`.
#[inline]
pub fn fnv1a_32_skip(buf: &[u8], skip_start: usize, skip_end: usize) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    let mut i = 0;
    while i < buf.len() {
        if i < skip_start || i >= skip_end {
            hash ^= buf[i] as u32;
            hash = hash.wrapping_mul(0x0100_0193);
        }
        i += 1;
    }
    hash
}

#[inline]
pub(crate) fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(never)]
pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(never)]
pub(crate) fn bytes_contain(bytes: &[u8], needle: u8) -> bool {
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == needle {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
pub(crate) fn write_u16_le(buf: &mut [u8], off: usize, val: u16) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

#[inline]
pub(crate) fn write_u32_le(buf: &mut [u8], off: usize, val: u32) {
    let b = val.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline]
pub(crate) fn div_ceil_u32(a: u32, b: u32) -> u32 {
    if a == 0 {
        0
    } else {
        (a - 1) / b + 1
    }
}
