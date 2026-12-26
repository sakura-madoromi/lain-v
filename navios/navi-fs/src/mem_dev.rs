//! Slice-backed (`no_std`), `Vec`-backed, and file-backed (`std`) block devices.

use crate::{BlockDevice, FsError, SECTOR_SIZE};

/// Zero-allocation in-memory block device backed by a caller-owned byte slice.
pub struct MemBlockDevice<'a> {
    data: &'a mut [u8],
    readonly: bool,
}

impl<'a> MemBlockDevice<'a> {
    pub fn new(data: &'a mut [u8]) -> Self {
        Self {
            data,
            readonly: false,
        }
    }

    pub fn new_readonly(data: &'a mut [u8]) -> Self {
        Self {
            data,
            readonly: true,
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.data
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.data
    }
}

impl<'a> BlockDevice for MemBlockDevice<'a> {
    fn num_sectors(&self) -> u32 {
        (self.data.len() / SECTOR_SIZE) as u32
    }

    fn read_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR_SIZE]) -> Result<(), FsError> {
        let start = (lba as usize)
            .checked_mul(SECTOR_SIZE)
            .ok_or(FsError::OutOfRange)?;
        let end = start.checked_add(SECTOR_SIZE).ok_or(FsError::OutOfRange)?;
        if end > self.data.len() {
            return Err(FsError::OutOfRange);
        }
        buf.copy_from_slice(&self.data[start..end]);
        Ok(())
    }

    fn write_sector(&mut self, lba: u32, buf: &[u8; SECTOR_SIZE]) -> Result<(), FsError> {
        if self.readonly {
            return Err(FsError::ReadOnly);
        }
        let start = (lba as usize)
            .checked_mul(SECTOR_SIZE)
            .ok_or(FsError::OutOfRange)?;
        let end = start.checked_add(SECTOR_SIZE).ok_or(FsError::OutOfRange)?;
        if end > self.data.len() {
            return Err(FsError::OutOfRange);
        }
        self.data[start..end].copy_from_slice(buf);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), FsError> {
        Ok(())
    }
}

#[cfg(feature = "std")]
mod std_devs {
    use super::*;
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::path::Path;

    /// Heap-allocated in-memory block device for host tests and image construction.
    #[derive(Clone)]
    pub struct VecBlockDevice {
        data: Vec<u8>,
        readonly: bool,
    }

    impl VecBlockDevice {
        pub fn new_zeroed(num_sectors: u32) -> Self {
            Self {
                data: vec![0u8; (num_sectors as usize) * SECTOR_SIZE],
                readonly: false,
            }
        }

        pub fn from_vec(data: Vec<u8>) -> Self {
            Self {
                data,
                readonly: false,
            }
        }

        pub fn set_readonly(&mut self, readonly: bool) {
            self.readonly = readonly;
        }

        pub fn as_bytes(&self) -> &[u8] {
            &self.data
        }

        pub fn as_bytes_mut(&mut self) -> &mut [u8] {
            &mut self.data
        }

        pub fn into_vec(self) -> Vec<u8> {
            self.data
        }
    }

    impl BlockDevice for VecBlockDevice {
        fn num_sectors(&self) -> u32 {
            (self.data.len() / SECTOR_SIZE) as u32
        }

        fn read_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR_SIZE]) -> Result<(), FsError> {
            let start = (lba as usize)
                .checked_mul(SECTOR_SIZE)
                .ok_or(FsError::OutOfRange)?;
            let end = start.checked_add(SECTOR_SIZE).ok_or(FsError::OutOfRange)?;
            if end > self.data.len() {
                return Err(FsError::OutOfRange);
            }
            buf.copy_from_slice(&self.data[start..end]);
            Ok(())
        }

        fn write_sector(&mut self, lba: u32, buf: &[u8; SECTOR_SIZE]) -> Result<(), FsError> {
            if self.readonly {
                return Err(FsError::ReadOnly);
            }
            let start = (lba as usize)
                .checked_mul(SECTOR_SIZE)
                .ok_or(FsError::OutOfRange)?;
            let end = start.checked_add(SECTOR_SIZE).ok_or(FsError::OutOfRange)?;
            if end > self.data.len() {
                return Err(FsError::OutOfRange);
            }
            self.data[start..end].copy_from_slice(buf);
            Ok(())
        }

        fn flush(&mut self) -> Result<(), FsError> {
            Ok(())
        }
    }

    /// Host file-backed block device for `navifs-mkfs` and persistence tests.
    pub struct FileBlockDevice {
        file: File,
        sectors: u32,
        readonly: bool,
    }

    impl FileBlockDevice {
        /// Create or truncate a disk image file to `num_sectors * 512` zero bytes.
        pub fn create(path: impl AsRef<Path>, num_sectors: u32) -> Result<Self, FsError> {
            let len = (num_sectors as u64)
                .checked_mul(SECTOR_SIZE as u64)
                .ok_or(FsError::InvalidImage)?;
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
                .map_err(|_| FsError::IoError)?;
            file.set_len(len).map_err(|_| FsError::IoError)?;
            Ok(Self {
                file,
                sectors: num_sectors,
                readonly: false,
            })
        }

        /// Open an existing disk image file.
        pub fn open(path: impl AsRef<Path>, readonly: bool) -> Result<Self, FsError> {
            let file = OpenOptions::new()
                .read(true)
                .write(!readonly)
                .open(path)
                .map_err(|_| FsError::IoError)?;
            let len = file.metadata().map_err(|_| FsError::IoError)?.len();
            let sectors = (len / (SECTOR_SIZE as u64)) as u32;
            Ok(Self {
                file,
                sectors,
                readonly,
            })
        }
    }

    impl BlockDevice for FileBlockDevice {
        fn num_sectors(&self) -> u32 {
            self.sectors
        }

        fn read_sector(&mut self, lba: u32, buf: &mut [u8; SECTOR_SIZE]) -> Result<(), FsError> {
            if lba >= self.sectors {
                return Err(FsError::OutOfRange);
            }
            let offset = (lba as u64) * (SECTOR_SIZE as u64);
            self.file
                .seek(SeekFrom::Start(offset))
                .map_err(|_| FsError::IoError)?;
            self.file.read_exact(buf).map_err(|_| FsError::IoError)?;
            Ok(())
        }

        fn write_sector(&mut self, lba: u32, buf: &[u8; SECTOR_SIZE]) -> Result<(), FsError> {
            if self.readonly {
                return Err(FsError::ReadOnly);
            }
            if lba >= self.sectors {
                return Err(FsError::OutOfRange);
            }
            let offset = (lba as u64) * (SECTOR_SIZE as u64);
            self.file
                .seek(SeekFrom::Start(offset))
                .map_err(|_| FsError::IoError)?;
            self.file.write_all(buf).map_err(|_| FsError::IoError)?;
            Ok(())
        }

        fn flush(&mut self) -> Result<(), FsError> {
            if self.readonly {
                return Ok(());
            }
            self.file.flush().map_err(|_| FsError::IoError)?;
            self.file.sync_all().map_err(|_| FsError::IoError)?;
            Ok(())
        }
    }
}

#[cfg(feature = "std")]
pub use std_devs::{FileBlockDevice, VecBlockDevice};
