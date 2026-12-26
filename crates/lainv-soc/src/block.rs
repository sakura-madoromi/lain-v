//! Virtual Block Device (`VirtBlockDevice`) with 512-byte sectors, MMIO control registers
//! (`0x1000_0500..0x1000_051F`), and 512-byte MMIO sector buffer (`0x1000_3000..0x1000_31FF`).
//!
//! Supports both in-memory disk buffers (`Vec<u8>`) and persistent host file-backed images.

use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::soc::SocError;

// =============================================================================
// Block Device MMIO Address Map & Constants
// =============================================================================

pub const BLK_SECTOR_SIZE: usize = 512;

pub const BLK_STATUS_ADDR: u32 = 0x1000_0500;
pub const BLK_NUM_SECTORS_ADDR: u32 = 0x1000_0504;
pub const BLK_SECTOR_IDX_ADDR: u32 = 0x1000_0508;
pub const BLK_CMD_ADDR: u32 = 0x1000_050C;
pub const BLK_ERR_CODE_ADDR: u32 = 0x1000_0510;

pub const BLK_DATA_BUF_BASE: u32 = 0x1000_3000;
pub const BLK_DATA_BUF_SIZE: usize = BLK_SECTOR_SIZE;

// BLK_STATUS bit masks
pub const BLK_STATUS_PRESENT: u32 = 1 << 0;
pub const BLK_STATUS_READY: u32 = 1 << 1;
pub const BLK_STATUS_ERROR: u32 = 1 << 2;
pub const BLK_STATUS_READONLY: u32 = 1 << 3;

// BLK_CMD opcodes
pub const BLK_CMD_READ_SECTOR: u32 = 1;
pub const BLK_CMD_WRITE_SECTOR: u32 = 2;
pub const BLK_CMD_FLUSH: u32 = 3;

// BLK_ERR_CODE values
pub const BLK_ERR_OK: u32 = 0;
pub const BLK_ERR_NO_DISK: u32 = 1;
pub const BLK_ERR_OUT_OF_RANGE: u32 = 2;
pub const BLK_ERR_IO_ERROR: u32 = 3;
pub const BLK_ERR_READONLY: u32 = 4;

// =============================================================================
// Backing Storage
// =============================================================================

enum BlockBacking {
    None,
    Memory {
        data: Vec<u8>,
        readonly: bool,
    },
    File {
        file: File,
        path: PathBuf,
        num_sectors: u32,
        readonly: bool,
    },
}

impl fmt::Debug for BlockBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "None"),
            Self::Memory { data, readonly } => f
                .debug_struct("Memory")
                .field("sectors", &(data.len() / BLK_SECTOR_SIZE))
                .field("readonly", readonly)
                .finish(),
            Self::File {
                path,
                num_sectors,
                readonly,
                ..
            } => f
                .debug_struct("File")
                .field("path", path)
                .field("num_sectors", num_sectors)
                .field("readonly", readonly)
                .finish(),
        }
    }
}

// =============================================================================
// VirtBlockDevice
// =============================================================================

#[derive(Debug)]
pub struct VirtBlockDevice {
    backing: BlockBacking,
    sector_buf: [u8; BLK_SECTOR_SIZE],
    sector_idx: u32,
    err_code: u32,
    has_error: bool,
    pub reads_completed: u64,
    pub writes_completed: u64,
    pub flushes_completed: u64,
}

impl Default for VirtBlockDevice {
    fn default() -> Self {
        Self::empty()
    }
}

impl VirtBlockDevice {
    /// Create an empty block controller with no disk attached.
    pub fn empty() -> Self {
        Self {
            backing: BlockBacking::None,
            sector_buf: [0u8; BLK_SECTOR_SIZE],
            sector_idx: 0,
            err_code: BLK_ERR_OK,
            has_error: false,
            reads_completed: 0,
            writes_completed: 0,
            flushes_completed: 0,
        }
    }

    /// Create an in-memory block device initialized from `data`.
    /// If `data.len()` is not a multiple of 512, it is zero-padded up to the next sector boundary.
    pub fn from_memory(mut data: Vec<u8>, readonly: bool) -> Self {
        let rem = data.len() % BLK_SECTOR_SIZE;
        if rem != 0 {
            data.resize(data.len() + (BLK_SECTOR_SIZE - rem), 0);
        }
        Self {
            backing: BlockBacking::Memory { data, readonly },
            ..Self::empty()
        }
    }

    /// Create a writable zero-initialized in-memory block device of `num_sectors` 512-byte sectors.
    pub fn with_sectors(num_sectors: u32) -> Self {
        let bytes = (num_sectors as usize)
            .checked_mul(BLK_SECTOR_SIZE)
            .expect("block device size overflow");
        Self::from_memory(vec![0u8; bytes], false)
    }

    /// Open an existing host file as a persistent 512-byte-sector block device.
    pub fn open_file(path: impl AsRef<Path>, readonly: bool) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .write(!readonly)
            .open(&path_buf)?;
        let len = file.metadata()?.len();
        let num_sectors = u32::try_from(len / BLK_SECTOR_SIZE as u64).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "disk image exceeds u32 sector limit",
            )
        })?;
        Ok(Self {
            backing: BlockBacking::File {
                file,
                path: path_buf,
                num_sectors,
                readonly,
            },
            ..Self::empty()
        })
    }

    /// Create (or truncate) a zero-initialized host file-backed disk image of `num_sectors` sectors.
    pub fn create_file(path: impl AsRef<Path>, num_sectors: u32) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path_buf)?;
        let total_bytes = (num_sectors as u64) * (BLK_SECTOR_SIZE as u64);
        file.set_len(total_bytes)?;
        file.sync_all()?;
        Ok(Self {
            backing: BlockBacking::File {
                file,
                path: path_buf,
                num_sectors,
                readonly: false,
            },
            ..Self::empty()
        })
    }

    pub fn is_present(&self) -> bool {
        !matches!(self.backing, BlockBacking::None)
    }

    pub fn is_readonly(&self) -> bool {
        match &self.backing {
            BlockBacking::None => false,
            BlockBacking::Memory { readonly, .. } => *readonly,
            BlockBacking::File { readonly, .. } => *readonly,
        }
    }

    pub fn num_sectors(&self) -> u32 {
        match &self.backing {
            BlockBacking::None => 0,
            BlockBacking::Memory { data, .. } => (data.len() / BLK_SECTOR_SIZE) as u32,
            BlockBacking::File { num_sectors, .. } => *num_sectors,
        }
    }

    pub fn sector_idx(&self) -> u32 {
        self.sector_idx
    }

    pub fn err_code(&self) -> u32 {
        self.err_code
    }

    pub fn has_error(&self) -> bool {
        self.has_error
    }

    pub fn sector_buf(&self) -> &[u8; BLK_SECTOR_SIZE] {
        &self.sector_buf
    }

    /// Snapshot controller register/buffer state for checkpointing.
    pub(crate) fn snapshot_registers(&self) -> (u32, u32, bool, Vec<u8>) {
        (
            self.sector_idx,
            self.err_code,
            self.has_error,
            self.sector_buf.to_vec(),
        )
    }

    /// Restore controller register/buffer state from checkpoint (preserves attached backing).
    pub(crate) fn restore_registers(
        &mut self,
        sector_idx: u32,
        err_code: u32,
        has_error: bool,
        sector_buf: &[u8],
    ) {
        self.sector_idx = sector_idx;
        self.err_code = err_code;
        self.has_error = has_error;
        self.sector_buf.fill(0);
        let n = sector_buf.len().min(BLK_SECTOR_SIZE);
        self.sector_buf[..n].copy_from_slice(&sector_buf[..n]);
    }

    /// Clear sector buffer, LBA, and error latches while preserving the attached backing storage.
    pub fn reset_registers(&mut self) {
        self.sector_buf.fill(0);
        self.sector_idx = 0;
        self.err_code = BLK_ERR_OK;
        self.has_error = false;
    }

    /// Access in-memory backing slice (if backed by memory).
    pub fn memory_bytes(&self) -> Option<&[u8]> {
        match &self.backing {
            BlockBacking::Memory { data, .. } => Some(data.as_slice()),
            _ => None,
        }
    }

    /// Path of the file backing (if backed by a host file).
    pub fn backing_path(&self) -> Option<&Path> {
        match &self.backing {
            BlockBacking::File { path, .. } => Some(path.as_path()),
            _ => None,
        }
    }

    pub fn status_reg(&self) -> u32 {
        let mut status = 0u32;
        if self.is_present() {
            status |= BLK_STATUS_PRESENT | BLK_STATUS_READY;
        }
        if self.has_error {
            status |= BLK_STATUS_ERROR;
        }
        if self.is_readonly() {
            status |= BLK_STATUS_READONLY;
        }
        status
    }

    #[inline]
    pub fn is_data_buf_addr(addr: u32) -> bool {
        addr >= BLK_DATA_BUF_BASE && addr < BLK_DATA_BUF_BASE + BLK_DATA_BUF_SIZE as u32
    }

    #[inline]
    pub fn is_reg_addr(addr: u32) -> bool {
        matches!(
            addr,
            BLK_STATUS_ADDR
                | BLK_NUM_SECTORS_ADDR
                | BLK_SECTOR_IDX_ADDR
                | BLK_CMD_ADDR
                | BLK_ERR_CODE_ADDR
        )
    }

    pub fn read_reg_u32(&self, addr: u32) -> Option<Result<u32, SocError>> {
        match addr {
            BLK_STATUS_ADDR => Some(Ok(self.status_reg())),
            BLK_NUM_SECTORS_ADDR => Some(Ok(self.num_sectors())),
            BLK_SECTOR_IDX_ADDR => Some(Ok(self.sector_idx)),
            BLK_CMD_ADDR => Some(Ok(0)),
            BLK_ERR_CODE_ADDR => Some(Ok(self.err_code)),
            _ => None,
        }
    }

    /// Write a block device register.
    /// Returns `Some(Ok(true))` if a disk command completed (signaling the SoC to latch `EVT_DISK`),
    /// `Some(Ok(false))` if another block register was written, or `None` if `addr` is not a block register.
    pub fn write_reg_u32(&mut self, addr: u32, val: u32) -> Option<Result<bool, SocError>> {
        match addr {
            BLK_SECTOR_IDX_ADDR => {
                self.sector_idx = val;
                Some(Ok(false))
            }
            BLK_CMD_ADDR => {
                let completed = self.execute_cmd(val);
                Some(Ok(completed))
            }
            BLK_STATUS_ADDR | BLK_NUM_SECTORS_ADDR | BLK_ERR_CODE_ADDR => Some(Ok(false)),
            _ => None,
        }
    }

    fn execute_cmd(&mut self, cmd: u32) -> bool {
        match cmd {
            BLK_CMD_READ_SECTOR | BLK_CMD_WRITE_SECTOR | BLK_CMD_FLUSH => {}
            _ => return false,
        }

        self.has_error = false;
        self.err_code = BLK_ERR_OK;

        let num_sectors = self.num_sectors();
        if !self.is_present() {
            self.has_error = true;
            self.err_code = BLK_ERR_NO_DISK;
            return true;
        }

        match cmd {
            BLK_CMD_READ_SECTOR => {
                if self.sector_idx >= num_sectors {
                    self.has_error = true;
                    self.err_code = BLK_ERR_OUT_OF_RANGE;
                    return true;
                }
                let off_bytes = (self.sector_idx as u64) * (BLK_SECTOR_SIZE as u64);
                match &mut self.backing {
                    BlockBacking::None => {
                        self.has_error = true;
                        self.err_code = BLK_ERR_NO_DISK;
                    }
                    BlockBacking::Memory { data, .. } => {
                        let off = off_bytes as usize;
                        self.sector_buf
                            .copy_from_slice(&data[off..off + BLK_SECTOR_SIZE]);
                        self.reads_completed += 1;
                    }
                    BlockBacking::File { file, .. } => {
                        let res = file
                            .seek(SeekFrom::Start(off_bytes))
                            .and_then(|_| file.read_exact(&mut self.sector_buf));
                        if res.is_err() {
                            self.has_error = true;
                            self.err_code = BLK_ERR_IO_ERROR;
                        } else {
                            self.reads_completed += 1;
                        }
                    }
                }
                true
            }
            BLK_CMD_WRITE_SECTOR => {
                if self.is_readonly() {
                    self.has_error = true;
                    self.err_code = BLK_ERR_READONLY;
                    return true;
                }
                if self.sector_idx >= num_sectors {
                    self.has_error = true;
                    self.err_code = BLK_ERR_OUT_OF_RANGE;
                    return true;
                }
                let off_bytes = (self.sector_idx as u64) * (BLK_SECTOR_SIZE as u64);
                match &mut self.backing {
                    BlockBacking::None => {
                        self.has_error = true;
                        self.err_code = BLK_ERR_NO_DISK;
                    }
                    BlockBacking::Memory { data, .. } => {
                        let off = off_bytes as usize;
                        data[off..off + BLK_SECTOR_SIZE].copy_from_slice(&self.sector_buf);
                        self.writes_completed += 1;
                    }
                    BlockBacking::File { file, .. } => {
                        let res = file
                            .seek(SeekFrom::Start(off_bytes))
                            .and_then(|_| file.write_all(&self.sector_buf))
                            .and_then(|_| file.sync_data());
                        if res.is_err() {
                            self.has_error = true;
                            self.err_code = BLK_ERR_IO_ERROR;
                        } else {
                            self.writes_completed += 1;
                        }
                    }
                }
                true
            }
            BLK_CMD_FLUSH => {
                match &mut self.backing {
                    BlockBacking::None => {
                        self.has_error = true;
                        self.err_code = BLK_ERR_NO_DISK;
                    }
                    BlockBacking::Memory { .. } => {
                        self.flushes_completed += 1;
                    }
                    BlockBacking::File { file, readonly, .. } => {
                        if !*readonly && file.sync_all().is_err() {
                            self.has_error = true;
                            self.err_code = BLK_ERR_IO_ERROR;
                        } else {
                            self.flushes_completed += 1;
                        }
                    }
                }
                true
            }
            _ => false,
        }
    }

    pub fn read_buf_u8(&self, addr: u32) -> Result<u8, SocError> {
        let off = blk_buf_offset(addr, 1).ok_or(SocError::MemoryOutOfBounds { addr, size: 1 })?;
        Ok(self.sector_buf[off])
    }

    pub fn read_buf_u16(&self, addr: u32) -> Result<u16, SocError> {
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        let off = blk_buf_offset(addr, 2).ok_or(SocError::MemoryOutOfBounds { addr, size: 2 })?;
        Ok(u16::from_le_bytes([
            self.sector_buf[off],
            self.sector_buf[off + 1],
        ]))
    }

    pub fn read_buf_u32(&self, addr: u32) -> Result<u32, SocError> {
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        let off = blk_buf_offset(addr, 4).ok_or(SocError::MemoryOutOfBounds { addr, size: 4 })?;
        Ok(u32::from_le_bytes([
            self.sector_buf[off],
            self.sector_buf[off + 1],
            self.sector_buf[off + 2],
            self.sector_buf[off + 3],
        ]))
    }

    pub fn write_buf_u8(&mut self, addr: u32, val: u8) -> Result<(), SocError> {
        let off = blk_buf_offset(addr, 1).ok_or(SocError::MemoryOutOfBounds { addr, size: 1 })?;
        self.sector_buf[off] = val;
        Ok(())
    }

    pub fn write_buf_u16(&mut self, addr: u32, val: u16) -> Result<(), SocError> {
        if (addr & 1) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 2 });
        }
        let off = blk_buf_offset(addr, 2).ok_or(SocError::MemoryOutOfBounds { addr, size: 2 })?;
        self.sector_buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    pub fn write_buf_u32(&mut self, addr: u32, val: u32) -> Result<(), SocError> {
        if (addr & 3) != 0 {
            return Err(SocError::MisalignedAccess { addr, align: 4 });
        }
        let off = blk_buf_offset(addr, 4).ok_or(SocError::MemoryOutOfBounds { addr, size: 4 })?;
        self.sector_buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        Ok(())
    }
}

#[inline]
fn blk_buf_offset(addr: u32, width: usize) -> Option<usize> {
    let rel = addr.checked_sub(BLK_DATA_BUF_BASE)? as usize;
    if rel.checked_add(width)? <= BLK_DATA_BUF_SIZE {
        Some(rel)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_block_device_rw_and_errors() {
        let mut dev = VirtBlockDevice::empty();
        assert_eq!(dev.status_reg(), 0);
        assert_eq!(dev.num_sectors(), 0);
        assert_eq!(
            dev.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_READ_SECTOR).unwrap().unwrap(),
            true
        );
        assert_eq!(dev.err_code(), BLK_ERR_NO_DISK);
        assert_eq!(dev.status_reg(), BLK_STATUS_ERROR);

        let mut dev = VirtBlockDevice::with_sectors(4);
        assert_eq!(dev.status_reg(), BLK_STATUS_PRESENT | BLK_STATUS_READY);
        assert_eq!(dev.num_sectors(), 4);

        // Write pattern via 8/16/32-bit buffer accesses into sector 2
        dev.write_buf_u32(BLK_DATA_BUF_BASE, 0xCAFE_BABE).unwrap();
        dev.write_buf_u16(BLK_DATA_BUF_BASE + 4, 0x1337).unwrap();
        dev.write_buf_u8(BLK_DATA_BUF_BASE + 511, 0xA5).unwrap();
        dev.write_reg_u32(BLK_SECTOR_IDX_ADDR, 2).unwrap().unwrap();
        assert!(dev.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_WRITE_SECTOR).unwrap().unwrap());
        assert_eq!(dev.err_code(), BLK_ERR_OK);
        assert_eq!(dev.writes_completed, 1);

        // Overwrite buffer, read back sector 2
        dev.write_buf_u32(BLK_DATA_BUF_BASE, 0).unwrap();
        dev.write_buf_u8(BLK_DATA_BUF_BASE + 511, 0).unwrap();
        assert!(dev.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_READ_SECTOR).unwrap().unwrap());
        assert_eq!(dev.err_code(), BLK_ERR_OK);
        assert_eq!(dev.read_buf_u32(BLK_DATA_BUF_BASE).unwrap(), 0xCAFE_BABE);
        assert_eq!(dev.read_buf_u16(BLK_DATA_BUF_BASE + 4).unwrap(), 0x1337);
        assert_eq!(dev.read_buf_u8(BLK_DATA_BUF_BASE + 511).unwrap(), 0xA5);

        // Out-of-range LBA
        dev.write_reg_u32(BLK_SECTOR_IDX_ADDR, 4).unwrap().unwrap();
        assert!(dev.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_READ_SECTOR).unwrap().unwrap());
        assert_eq!(dev.err_code(), BLK_ERR_OUT_OF_RANGE);
        assert_ne!(dev.status_reg() & BLK_STATUS_ERROR, 0);

        // Alignment check
        assert!(matches!(
            dev.read_buf_u16(BLK_DATA_BUF_BASE + 1),
            Err(SocError::MisalignedAccess { align: 2, .. })
        ));
        assert!(matches!(
            dev.write_buf_u32(BLK_DATA_BUF_BASE + 2, 1),
            Err(SocError::MisalignedAccess { align: 4, .. })
        ));
    }

    #[test]
    fn test_file_backed_block_device_persistence_and_readonly() {
        let mut path = std::env::temp_dir();
        path.push(format!("lainv_blk_test_{}.img", std::process::id()));
        let _ = std::fs::remove_file(&path);

        {
            let mut dev = VirtBlockDevice::create_file(&path, 8).unwrap();
            assert_eq!(dev.num_sectors(), 8);
            dev.write_buf_u32(BLK_DATA_BUF_BASE, 0x4E41_5649).unwrap(); // "NAVI"
            dev.write_buf_u32(BLK_DATA_BUF_BASE + 508, 0xDEAD_BEEF).unwrap();
            dev.write_reg_u32(BLK_SECTOR_IDX_ADDR, 5).unwrap().unwrap();
            assert!(dev.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_WRITE_SECTOR).unwrap().unwrap());
            assert_eq!(dev.err_code(), BLK_ERR_OK);
            assert!(dev.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_FLUSH).unwrap().unwrap());
            assert_eq!(dev.err_code(), BLK_ERR_OK);
        }

        // Reopen readonly and verify persistence + write protection
        {
            let mut ro = VirtBlockDevice::open_file(&path, true).unwrap();
            assert_eq!(
                ro.status_reg(),
                BLK_STATUS_PRESENT | BLK_STATUS_READY | BLK_STATUS_READONLY
            );
            assert_eq!(ro.num_sectors(), 8);
            ro.write_reg_u32(BLK_SECTOR_IDX_ADDR, 5).unwrap().unwrap();
            assert!(ro.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_READ_SECTOR).unwrap().unwrap());
            assert_eq!(ro.err_code(), BLK_ERR_OK);
            assert_eq!(ro.read_buf_u32(BLK_DATA_BUF_BASE).unwrap(), 0x4E41_5649);
            assert_eq!(ro.read_buf_u32(BLK_DATA_BUF_BASE + 508).unwrap(), 0xDEAD_BEEF);

            assert!(ro.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_WRITE_SECTOR).unwrap().unwrap());
            assert_eq!(ro.err_code(), BLK_ERR_READONLY);
            assert_ne!(ro.status_reg() & BLK_STATUS_ERROR, 0);
        }

        let _ = std::fs::remove_file(&path);
    }
}
