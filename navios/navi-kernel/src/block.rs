//! Virtual block device driver and global `NaviFs` mount state.

use crate::mmio;
use core::cell::UnsafeCell;
use navi_fs::{BlockDevice, FsError, FsStats, FsckReport, NaviFs, SECTOR_SIZE};

const FSCK_MAX_DATA_BYTES: usize = 2048; // up to 16,384 sectors (8 MiB)
const FSCK_MAX_INODES: usize = 512;

/// MMIO block device wrapping Lain-V's `VirtBlockDevice` (`0x1000_0500` + `0x1000_3000`).
pub struct SocBlockDevice {
    num_sectors: u32,
    readonly: bool,
}

impl SocBlockDevice {
    pub fn probe() -> Result<Self, FsError> {
        let status = mmio::read_u32(mmio::BLK_STATUS_ADDR);
        if (status & mmio::BLK_STATUS_PRESENT) == 0 {
            return Err(FsError::IoError);
        }
        let num_sectors = mmio::read_u32(mmio::BLK_NUM_SECTORS_ADDR);
        if num_sectors == 0 {
            return Err(FsError::InvalidImage);
        }
        let readonly = (status & mmio::BLK_STATUS_READONLY) != 0;
        Ok(Self {
            num_sectors,
            readonly,
        })
    }

    #[inline]
    pub fn is_readonly(&self) -> bool {
        self.readonly
    }

    fn map_blk_err(code: u32) -> FsError {
        match code {
            mmio::BLK_ERR_OUT_OF_RANGE => FsError::OutOfRange,
            mmio::BLK_ERR_READONLY => FsError::ReadOnly,
            _ => FsError::IoError,
        }
    }

    fn read_data_buf(buf: &mut [u8; SECTOR_SIZE]) {
        let mut off = 0usize;
        while off < SECTOR_SIZE {
            let word = mmio::read_u32(mmio::BLK_DATA_BUF_BASE + off as u32);
            let b = word.to_le_bytes();
            buf[off] = b[0];
            buf[off + 1] = b[1];
            buf[off + 2] = b[2];
            buf[off + 3] = b[3];
            off += 4;
        }
    }

    fn write_data_buf(buf: &[u8; SECTOR_SIZE]) {
        let mut off = 0usize;
        while off < SECTOR_SIZE {
            let word = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            mmio::write_u32(mmio::BLK_DATA_BUF_BASE + off as u32, word);
            off += 4;
        }
    }
}

impl BlockDevice for SocBlockDevice {
    fn num_sectors(&self) -> u32 {
        self.num_sectors
    }

    fn read_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR_SIZE]) -> Result<(), FsError> {
        if lba >= self.num_sectors {
            return Err(FsError::OutOfRange);
        }
        mmio::write_u32(mmio::BLK_SECTOR_IDX_ADDR, lba);
        mmio::write_u32(mmio::BLK_CMD_ADDR, mmio::BLK_CMD_READ_SECTOR);
        mmio::evt_ack(mmio::EVT_HW_DISK);
        let status = mmio::read_u32(mmio::BLK_STATUS_ADDR);
        if (status & mmio::BLK_STATUS_ERROR) != 0 {
            return Err(Self::map_blk_err(mmio::read_u32(mmio::BLK_ERR_CODE_ADDR)));
        }
        Self::read_data_buf(buf);
        Ok(())
    }

    fn write_sector(&mut self, lba: u32, buf: &[u8; SECTOR_SIZE]) -> Result<(), FsError> {
        if self.readonly {
            return Err(FsError::ReadOnly);
        }
        if lba >= self.num_sectors {
            return Err(FsError::OutOfRange);
        }
        Self::write_data_buf(buf);
        mmio::write_u32(mmio::BLK_SECTOR_IDX_ADDR, lba);
        mmio::write_u32(mmio::BLK_CMD_ADDR, mmio::BLK_CMD_WRITE_SECTOR);
        mmio::evt_ack(mmio::EVT_HW_DISK);
        let status = mmio::read_u32(mmio::BLK_STATUS_ADDR);
        if (status & mmio::BLK_STATUS_ERROR) != 0 {
            return Err(Self::map_blk_err(mmio::read_u32(mmio::BLK_ERR_CODE_ADDR)));
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), FsError> {
        mmio::write_u32(mmio::BLK_CMD_ADDR, mmio::BLK_CMD_FLUSH);
        mmio::evt_ack(mmio::EVT_HW_DISK);
        let status = mmio::read_u32(mmio::BLK_STATUS_ADDR);
        if (status & mmio::BLK_STATUS_ERROR) != 0 {
            return Err(Self::map_blk_err(mmio::read_u32(mmio::BLK_ERR_CODE_ADDR)));
        }
        Ok(())
    }
}

struct FsCell(UnsafeCell<Option<NaviFs<SocBlockDevice>>>);
unsafe impl Sync for FsCell {}

static GLOBAL_FS: FsCell = FsCell(UnsafeCell::new(None));

struct FsckScratch {
    seen_data: [u8; FSCK_MAX_DATA_BYTES],
    seen_inodes: [u8; FSCK_MAX_INODES / 8],
    dir_parents: [u32; FSCK_MAX_INODES],
    visited_dirs: [u8; FSCK_MAX_INODES / 8],
    queue: [u32; FSCK_MAX_INODES],
}

struct ScratchCell(UnsafeCell<FsckScratch>);
unsafe impl Sync for ScratchCell {}

static FSCK_SCRATCH: ScratchCell = ScratchCell(UnsafeCell::new(FsckScratch {
    seen_data: [0u8; FSCK_MAX_DATA_BYTES],
    seen_inodes: [0u8; FSCK_MAX_INODES / 8],
    dir_parents: [0u32; FSCK_MAX_INODES],
    visited_dirs: [0u8; FSCK_MAX_INODES / 8],
    queue: [0u32; FSCK_MAX_INODES],
}));

/// Probe and mount `NaviFs` at boot. Returns disk sector count and readonly flag on success.
pub fn init_mount() -> Result<(u32, bool), FsError> {
    let dev = SocBlockDevice::probe()?;
    let sectors = dev.num_sectors();
    let ro = dev.is_readonly();
    let mut fs = NaviFs::mount(dev)?;
    fs.set_clock((mmio::timer_now_ms() / 1000) as u32);
    unsafe {
        *GLOBAL_FS.0.get() = Some(fs);
    }
    Ok((sectors, ro))
}

#[inline]
pub fn is_mounted() -> bool {
    unsafe { (*GLOBAL_FS.0.get()).is_some() }
}

/// Access the mounted global filesystem exclusively (single-hart cooperative kernel).
pub fn with_fs<R>(f: impl FnOnce(&mut NaviFs<SocBlockDevice>) -> Result<R, FsError>) -> Result<R, FsError> {
    unsafe {
        match (*GLOBAL_FS.0.get()).as_mut() {
            Some(fs) => {
                fs.set_clock((mmio::timer_now_ms() / 1000) as u32);
                f(fs)
            }
            None => Err(FsError::IoError),
        }
    }
}

pub fn flush() {
    let _ = with_fs(|fs| fs.flush());
}

pub fn stats() -> Option<FsStats> {
    with_fs(|fs| fs.stats()).ok()
}

pub fn run_fsck() -> Result<FsckReport, FsError> {
    with_fs(|fs| {
        let sb = *fs.superblock();
        let data_bytes = ((sb.data_sectors as usize) + 7) / 8;
        let inode_bytes = ((sb.inode_count as usize) + 7) / 8;
        let ic = sb.inode_count as usize;
        if data_bytes > FSCK_MAX_DATA_BYTES || ic > FSCK_MAX_INODES {
            return Err(FsError::BufferTooSmall);
        }
        unsafe {
            let s = &mut *FSCK_SCRATCH.0.get();
            s.seen_data[..data_bytes].fill(0);
            s.seen_inodes[..inode_bytes].fill(0);
            s.dir_parents[..ic].fill(0);
            s.visited_dirs[..inode_bytes].fill(0);
            s.queue[..ic].fill(0);
            fs.fsck_with_scratch(
                &mut s.seen_data[..data_bytes],
                &mut s.seen_inodes[..inode_bytes],
                &mut s.dir_parents[..ic],
                &mut s.visited_dirs[..inode_bytes],
                &mut s.queue[..ic],
            )
        }
    })
}

pub fn errno_from_fs(err: FsError) -> i32 {
    match err {
        FsError::NotFound => navi_abi::ERR_NOENT,
        FsError::AlreadyExists => navi_abi::ERR_EXIST,
        FsError::NotADirectory => navi_abi::ERR_NOTDIR,
        FsError::IsADirectory => navi_abi::ERR_ISDIR,
        FsError::DirectoryNotEmpty => navi_abi::ERR_NOTEMPTY,
        FsError::NoSpace | FsError::NoInodes => navi_abi::ERR_NOSPC,
        FsError::ReadOnly => navi_abi::ERR_ROFS,
        FsError::InvalidPath
        | FsError::InvalidName
        | FsError::NameTooLong
        | FsError::FileTooLarge
        | FsError::BufferTooSmall => navi_abi::ERR_INVAL,
        _ => navi_abi::ERR_IO,
    }
}

pub fn fs_err_str(err: FsError) -> &'static str {
    match err {
        FsError::IoError => "I/O error",
        FsError::OutOfRange => "sector out of range",
        FsError::ReadOnly => "read-only disk",
        FsError::InvalidMagic => "invalid FS magic",
        FsError::UnsupportedVersion => "unsupported FS version",
        FsError::CorruptSuperblock => "corrupt superblock",
        FsError::InvalidImage => "invalid FS image",
        FsError::NotFound => "not found",
        FsError::AlreadyExists => "already exists",
        FsError::NotADirectory => "not a directory",
        FsError::IsADirectory => "is a directory",
        FsError::DirectoryNotEmpty => "directory not empty",
        FsError::InvalidPath => "invalid path",
        FsError::InvalidName => "invalid name",
        FsError::NameTooLong => "name too long",
        FsError::NoSpace => "no space left",
        FsError::NoInodes => "no free inodes",
        FsError::FileTooLarge => "file too large",
        FsError::CorruptInode => "corrupt inode",
        FsError::CorruptDirectory => "corrupt directory",
        FsError::BufferTooSmall => "buffer too small",
    }
}
