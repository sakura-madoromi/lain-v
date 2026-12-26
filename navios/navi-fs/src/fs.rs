//! Core `NaviFs<D: BlockDevice>` implementation.

use crate::format::{DirEntry, FsStats, FsckReport, Inode, NodeKind, Stat, Superblock};
use crate::path::{resolve_path_to_buf, split_parent, validate_name};
use crate::{
    div_ceil_u32, read_u32_le, write_u32_le, BlockDevice, DIRECT_BLOCKS, DIR_ENTRY_SIZE,
    FREE_BLOCK, FsError, INODES_PER_SECTOR, INODE_SIZE, MAX_FILE_BLOCKS, PTRS_PER_SECTOR,
    ROOT_INODE, SECTOR_SIZE,
};

const SINGLE_IND_START: u32 = DIRECT_BLOCKS as u32;
const SINGLE_IND_END: u32 = SINGLE_IND_START + (PTRS_PER_SECTOR as u32);
const DOUBLE_IND_START: u32 = SINGLE_IND_END;
const DOUBLE_IND_SPAN: u32 = (PTRS_PER_SECTOR * PTRS_PER_SECTOR) as u32;
const DOUBLE_IND_END: u32 = DOUBLE_IND_START + DOUBLE_IND_SPAN;

#[cfg(not(feature = "std"))]
const NO_STD_MAX_FSCK_DATA_BYTES: usize = 2048; // up to 16,384 sectors (8 MiB)
#[cfg(not(feature = "std"))]
const NO_STD_MAX_FSCK_INODES: usize = 512;

/// Persistent `NAVIFS01` filesystem mounted over a `BlockDevice`.
pub struct NaviFs<D: BlockDevice> {
    dev: D,
    sb: Superblock,
    now: u32,
}

impl<D: BlockDevice> NaviFs<D> {
    /// Format `dev` with a fresh `NAVIFS01` filesystem using a default inode count.
    pub fn format(dev: D) -> Result<Self, FsError> {
        let total = dev.num_sectors();
        let inode_count = Superblock::default_inode_count(total);
        Self::format_with_inodes(dev, inode_count)
    }

    /// Format `dev` with an explicit `inode_count` (must be a multiple of 8, `>= 8`).
    pub fn format_with_inodes(mut dev: D, inode_count: u32) -> Result<Self, FsError> {
        let total = dev.num_sectors();
        let sb = Superblock::compute(total, inode_count)?;

        let zero = [0u8; SECTOR_SIZE];

        // Clear inode bitmap, data bitmap, and inode table.
        let meta_end = sb.data_start_lba;
        let mut lba = 1u32;
        while lba < meta_end {
            dev.write_sector(lba, &zero)?;
            lba += 1;
        }

        // Write superblock at sector 0.
        let mut sb_sec = [0u8; SECTOR_SIZE];
        sb.encode_into(&mut sb_sec);
        dev.write_sector(0, &sb_sec)?;

        let mut fs = Self { dev, sb, now: 0 };

        // Allocate root directory inode (index 0) and create "." and ".." entries.
        fs.set_bitmap_bit(sb.inode_bitmap_lba, sb.inode_bitmap_sectors, ROOT_INODE, true)?;
        let root_inode = Inode::new(NodeKind::Dir, 0);
        fs.write_inode(ROOT_INODE, &root_inode)?;
        fs.init_dir_dots(ROOT_INODE, ROOT_INODE)?;
        fs.flush()?;
        Ok(fs)
    }

    /// Mount an existing `NAVIFS01` filesystem from `dev`.
    pub fn mount(mut dev: D) -> Result<Self, FsError> {
        let mut sb_sec = [0u8; SECTOR_SIZE];
        dev.read_sector(0, &mut sb_sec)?;
        let sb = Superblock::decode_and_validate(&sb_sec, dev.num_sectors())?;
        Ok(Self { dev, sb, now: 0 })
    }

    /// Consume the filesystem handle and return the underlying block device.
    pub fn into_device(self) -> D {
        self.dev
    }

    /// Immutable reference to the underlying block device.
    pub fn device(&self) -> &D {
        &self.dev
    }

    /// Mutable reference to the underlying block device.
    pub fn device_mut(&mut self) -> &mut D {
        &mut self.dev
    }

    /// Cached superblock metadata.
    pub fn superblock(&self) -> &Superblock {
        &self.sb
    }

    /// Set the timestamp value written to `ctime`/`mtime` on subsequent mutations.
    pub fn set_clock(&mut self, now: u32) {
        self.now = now;
    }

    /// Flush the underlying block device.
    pub fn flush(&mut self) -> Result<(), FsError> {
        self.dev.flush()
    }

    /// Resolve a path to its inode index.
    pub fn lookup(&mut self, path: &str) -> Result<u32, FsError> {
        let norm = resolve_path_to_buf("/", path)?;
        self.lookup_normalized(norm.as_str())
    }

    fn lookup_normalized(&mut self, normalized: &str) -> Result<u32, FsError> {
        if normalized == "/" {
            return Ok(self.sb.root_inode);
        }
        let mut cur = self.sb.root_inode;
        let bytes = normalized.as_bytes();
        let mut i = 1usize; // skip leading '/'
        while i < bytes.len() {
            let start = i;
            while i < bytes.len() && bytes[i] != b'/' {
                i += 1;
            }
            let name = &bytes[start..i];
            let inode = self.read_inode(cur)?;
            if inode.kind != NodeKind::Dir {
                return Err(FsError::NotADirectory);
            }
            cur = self.dir_find_inode(cur, &inode, name)?;
            if i < bytes.len() && bytes[i] == b'/' {
                i += 1;
            }
        }
        Ok(cur)
    }

    #[inline(never)]
    fn dir_find_inode(
        &mut self,
        dir_ino: u32,
        dir_inode: &Inode,
        name: &[u8],
    ) -> Result<u32, FsError> {
        let found = self.dir_find(dir_ino, dir_inode, name)?;
        match found {
            Some((child, _)) => Ok(child),
            None => Err(FsError::NotFound),
        }
    }

    /// Return metadata for `path`.
    pub fn stat(&mut self, path: &str) -> Result<Stat, FsError> {
        let ino = self.lookup(path)?;
        self.stat_inode(ino)
    }

    /// Return metadata for an inode index.
    pub fn stat_inode(&mut self, ino: u32) -> Result<Stat, FsError> {
        let inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        let blocks = self.count_inode_blocks(&inode)?;
        Ok(Stat {
            inode: ino,
            kind: inode.kind,
            flags: inode.flags,
            size: inode.size,
            blocks,
            ctime: inode.ctime,
            mtime: inode.mtime,
        })
    }

    /// Update the `mtime` timestamp for `path`.
    pub fn set_timestamp(&mut self, path: &str, now: u32) -> Result<(), FsError> {
        let ino = self.lookup(path)?;
        let mut inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        inode.mtime = now;
        self.write_inode(ino, &inode)
    }

    /// Create an empty regular file at `path`. Fails if it already exists.
    pub fn create_file(&mut self, path: &str) -> Result<u32, FsError> {
        let norm = resolve_path_to_buf("/", path)?;
        let (parent_path, leaf) = split_parent(norm.as_str())?;
        let leaf_bytes = validate_name(leaf)?;
        let parent_ino = self.lookup_normalized(parent_path)?;
        let mut parent = self.read_inode(parent_ino)?;
        if parent.kind != NodeKind::Dir {
            return Err(FsError::NotADirectory);
        }
        if self.dir_find(parent_ino, &parent, leaf_bytes)?.is_some() {
            return Err(FsError::AlreadyExists);
        }

        let ino = self.alloc_inode()?;
        let new_inode = Inode::new(NodeKind::File, self.now);
        if let Err(e) = self.write_inode(ino, &new_inode) {
            let _ = self.free_inode(ino);
            return Err(e);
        }
        let entry = match DirEntry::new(ino, NodeKind::File, leaf_bytes) {
            Ok(e) => e,
            Err(e) => {
                let _ = self.free_inode(ino);
                return Err(e);
            }
        };
        if let Err(e) = self.dir_add_entry(parent_ino, &mut parent, &entry) {
            let _ = self.free_inode(ino);
            return Err(e);
        }
        parent.mtime = self.now;
        self.write_inode(parent_ino, &parent)?;
        Ok(ino)
    }

    /// Create a file if missing, otherwise truncate it, then write `data` from offset 0.
    pub fn write_file(&mut self, path: &str, data: &[u8]) -> Result<(), FsError> {
        if (data.len() as u64) > crate::MAX_FILE_SIZE {
            return Err(FsError::FileTooLarge);
        }
        let (ino, created) = match self.lookup(path) {
            Ok(i) => {
                let inode = self.read_inode(i)?;
                if inode.kind == NodeKind::Dir {
                    return Err(FsError::IsADirectory);
                }
                (i, false)
            }
            Err(FsError::NotFound) => (self.create_file(path)?, true),
            Err(e) => return Err(e),
        };
        if let Err(e) = self.truncate_inode(ino, 0) {
            if created {
                let _ = self.remove_file(path);
            }
            return Err(e);
        }
        if !data.is_empty() {
            if let Err(e) = self.write_at_inode(ino, 0, data) {
                if created {
                    let _ = self.remove_file(path);
                }
                return Err(e);
            }
        }
        Ok(())
    }

    /// Write `data` into the regular file at `path` starting at `offset`.
    pub fn write_at(&mut self, path: &str, offset: u32, data: &[u8]) -> Result<usize, FsError> {
        let ino = self.lookup(path)?;
        self.write_at_inode(ino, offset, data)
    }

    /// Write `data` into regular file inode `ino` starting at `offset`.
    pub fn write_at_inode(
        &mut self,
        ino: u32,
        offset: u32,
        data: &[u8],
    ) -> Result<usize, FsError> {
        let mut inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        if inode.kind != NodeKind::File {
            return Err(FsError::IsADirectory);
        }
        let res = self.write_inode_bytes(ino, &mut inode, offset, data);
        inode.mtime = self.now;
        self.write_inode(ino, &inode)?;
        res
    }

    /// Read bytes from regular file at `path` starting at `offset` into `buf`.
    /// Returns bytes read (`0` when `offset >= file_size`).
    pub fn read_at(&mut self, path: &str, offset: u32, buf: &mut [u8]) -> Result<usize, FsError> {
        let ino = self.lookup(path)?;
        self.read_at_inode(ino, offset, buf)
    }

    /// Read bytes from regular file inode `ino` starting at `offset` into `buf`.
    pub fn read_at_inode(
        &mut self,
        ino: u32,
        offset: u32,
        buf: &mut [u8],
    ) -> Result<usize, FsError> {
        let inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        if inode.kind != NodeKind::File {
            return Err(FsError::IsADirectory);
        }
        self.read_inode_bytes(&inode, offset, buf)
    }

    /// Read an entire file into `buf`. Returns `BufferTooSmall` if `buf.len() < size`.
    pub fn read_file(&mut self, path: &str, buf: &mut [u8]) -> Result<usize, FsError> {
        let ino = self.lookup(path)?;
        let inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        if inode.kind != NodeKind::File {
            return Err(FsError::IsADirectory);
        }
        let size = inode.size as usize;
        if buf.len() < size {
            return Err(FsError::BufferTooSmall);
        }
        self.read_inode_bytes(&inode, 0, &mut buf[..size])
    }

    /// Read an entire file into a newly allocated `Vec<u8>` (`std` feature only).
    #[cfg(feature = "std")]
    pub fn read_file_vec(&mut self, path: &str) -> Result<Vec<u8>, FsError> {
        let ino = self.lookup(path)?;
        let inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        if inode.kind != NodeKind::File {
            return Err(FsError::IsADirectory);
        }
        let mut out = vec![0u8; inode.size as usize];
        self.read_inode_bytes(&inode, 0, &mut out)?;
        Ok(out)
    }

    /// Resize a regular file to `new_size` bytes (zero-extending or reclaiming blocks).
    pub fn truncate(&mut self, path: &str, new_size: u32) -> Result<(), FsError> {
        let ino = self.lookup(path)?;
        self.truncate_inode(ino, new_size)
    }

    /// Resize regular file inode `ino` to `new_size` bytes.
    pub fn truncate_inode(&mut self, ino: u32, new_size: u32) -> Result<(), FsError> {
        let mut inode = self.read_inode(ino)?;
        if inode.kind == NodeKind::Free {
            return Err(FsError::NotFound);
        }
        if inode.kind != NodeKind::File {
            return Err(FsError::IsADirectory);
        }
        if (new_size as u64) > crate::MAX_FILE_SIZE {
            return Err(FsError::FileTooLarge);
        }
        if new_size < inode.size {
            self.shrink_inode_data(&mut inode, new_size)?;
        }
        inode.size = new_size;
        inode.mtime = self.now;
        self.write_inode(ino, &inode)
    }

    /// Remove a regular file and reclaim all of its data blocks and inode.
    pub fn remove_file(&mut self, path: &str) -> Result<(), FsError> {
        let norm = resolve_path_to_buf("/", path)?;
        let (parent_path, leaf) = split_parent(norm.as_str())?;
        let leaf_bytes = validate_name(leaf)?;
        let parent_ino = self.lookup_normalized(parent_path)?;
        let mut parent = self.read_inode(parent_ino)?;
        if parent.kind != NodeKind::Dir {
            return Err(FsError::NotADirectory);
        }
        let (target_ino, slot_off) = self
            .dir_find(parent_ino, &parent, leaf_bytes)?
            .ok_or(FsError::NotFound)?;
        let mut target = self.read_inode(target_ino)?;
        if target.kind == NodeKind::Dir {
            return Err(FsError::IsADirectory);
        }
        if target.kind != NodeKind::File {
            return Err(FsError::CorruptInode);
        }

        self.free_all_blocks(&mut target)?;
        target = Inode::empty();
        self.write_inode(target_ino, &target)?;
        self.free_inode(target_ino)?;
        self.dir_clear_slot(parent_ino, &mut parent, slot_off)?;
        parent.mtime = self.now;
        self.write_inode(parent_ino, &parent)?;
        Ok(())
    }

    /// Remove an empty directory (containing only `.` and `..`) and reclaim its blocks and inode.
    pub fn remove_dir(&mut self, path: &str) -> Result<(), FsError> {
        let norm = resolve_path_to_buf("/", path)?;
        if norm.as_str() == "/" {
            return Err(FsError::InvalidPath);
        }
        let (parent_path, leaf) = split_parent(norm.as_str())?;
        let leaf_bytes = validate_name(leaf)?;
        let parent_ino = self.lookup_normalized(parent_path)?;
        let mut parent = self.read_inode(parent_ino)?;
        if parent.kind != NodeKind::Dir {
            return Err(FsError::NotADirectory);
        }
        let (target_ino, slot_off) = self
            .dir_find(parent_ino, &parent, leaf_bytes)?
            .ok_or(FsError::NotFound)?;
        let mut target = self.read_inode(target_ino)?;
        if target.kind != NodeKind::Dir {
            return Err(FsError::NotADirectory);
        }
        if !self.dir_is_empty(&target)? {
            return Err(FsError::DirectoryNotEmpty);
        }

        self.free_all_blocks(&mut target)?;
        target = Inode::empty();
        self.write_inode(target_ino, &target)?;
        self.free_inode(target_ino)?;
        self.dir_clear_slot(parent_ino, &mut parent, slot_off)?;
        parent.mtime = self.now;
        self.write_inode(parent_ino, &parent)?;
        Ok(())
    }

    /// Remove either a regular file or an empty directory at `path`.
    pub fn remove(&mut self, path: &str) -> Result<(), FsError> {
        let ino = self.lookup(path)?;
        let inode = self.read_inode(ino)?;
        match inode.kind {
            NodeKind::File => self.remove_file(path),
            NodeKind::Dir => self.remove_dir(path),
            NodeKind::Free => Err(FsError::NotFound),
        }
    }

    /// Create a directory at `path`. Parent must already exist.
    pub fn mkdir(&mut self, path: &str) -> Result<u32, FsError> {
        let norm = resolve_path_to_buf("/", path)?;
        if norm.as_str() == "/" {
            return Err(FsError::AlreadyExists);
        }
        let (parent_path, leaf) = split_parent(norm.as_str())?;
        let leaf_bytes = validate_name(leaf)?;
        let parent_ino = self.lookup_normalized(parent_path)?;
        let mut parent = self.read_inode(parent_ino)?;
        if parent.kind != NodeKind::Dir {
            return Err(FsError::NotADirectory);
        }
        if self.dir_find(parent_ino, &parent, leaf_bytes)?.is_some() {
            return Err(FsError::AlreadyExists);
        }

        let ino = self.alloc_inode()?;
        let new_inode = Inode::new(NodeKind::Dir, self.now);
        if let Err(e) = self.write_inode(ino, &new_inode) {
            let _ = self.free_inode(ino);
            return Err(e);
        }
        if let Err(e) = self.init_dir_dots(ino, parent_ino) {
            if let Ok(mut created) = self.read_inode(ino) {
                let _ = self.free_all_blocks(&mut created);
            }
            let _ = self.write_inode(ino, &Inode::empty());
            let _ = self.free_inode(ino);
            return Err(e);
        }
        let entry = match DirEntry::new(ino, NodeKind::Dir, leaf_bytes) {
            Ok(e) => e,
            Err(e) => {
                if let Ok(mut created) = self.read_inode(ino) {
                    let _ = self.free_all_blocks(&mut created);
                }
                let _ = self.write_inode(ino, &Inode::empty());
                let _ = self.free_inode(ino);
                return Err(e);
            }
        };
        if let Err(e) = self.dir_add_entry(parent_ino, &mut parent, &entry) {
            if let Ok(mut created) = self.read_inode(ino) {
                let _ = self.free_all_blocks(&mut created);
            }
            let _ = self.write_inode(ino, &Inode::empty());
            let _ = self.free_inode(ino);
            return Err(e);
        }
        parent.mtime = self.now;
        self.write_inode(parent_ino, &parent)?;
        Ok(ino)
    }

    /// Recursively create `path` and any missing parent directories.
    pub fn mkdir_all(&mut self, path: &str) -> Result<u32, FsError> {
        let norm = resolve_path_to_buf("/", path)?;
        let s = norm.as_str();
        if s == "/" {
            return Ok(self.sb.root_inode);
        }
        let bytes = s.as_bytes();
        let mut i = 1usize;
        let mut cur = self.sb.root_inode;
        while i < bytes.len() {
            let start = i;
            while i < bytes.len() && bytes[i] != b'/' {
                i += 1;
            }
            let prefix = &s[..i];
            match self.lookup_normalized(prefix) {
                Ok(ino) => {
                    let inode = self.read_inode(ino)?;
                    if inode.kind != NodeKind::Dir {
                        return Err(FsError::NotADirectory);
                    }
                    cur = ino;
                }
                Err(FsError::NotFound) => {
                    cur = self.mkdir(prefix)?;
                }
                Err(e) => return Err(e),
            }
            if start == i {
                break;
            }
            if i < bytes.len() && bytes[i] == b'/' {
                i += 1;
            }
        }
        Ok(cur)
    }

    /// Iterate directory entries excluding `.` and `..`.
    /// Stops early if `f` returns `false`. Returns number of entries yielded.
    pub fn read_dir<F>(&mut self, path: &str, mut f: F) -> Result<usize, FsError>
    where
        F: FnMut(&DirEntry) -> bool,
    {
        self.read_dir_inner(path, false, &mut f)
    }

    /// Iterate all directory entries including `.` and `..`.
    pub fn read_dir_all<F>(&mut self, path: &str, mut f: F) -> Result<usize, FsError>
    where
        F: FnMut(&DirEntry) -> bool,
    {
        self.read_dir_inner(path, true, &mut f)
    }

    fn read_dir_inner<F>(
        &mut self,
        path: &str,
        include_dots: bool,
        f: &mut F,
    ) -> Result<usize, FsError>
    where
        F: FnMut(&DirEntry) -> bool,
    {
        let ino = self.lookup(path)?;
        let inode = self.read_inode(ino)?;
        if inode.kind != NodeKind::Dir {
            return Err(FsError::NotADirectory);
        }
        let mut raw = [0u8; DIR_ENTRY_SIZE];
        let mut off = 0u32;
        let mut yielded = 0usize;
        while off + (DIR_ENTRY_SIZE as u32) <= inode.size {
            let n = self.read_inode_bytes(&inode, off, &mut raw)?;
            if n < DIR_ENTRY_SIZE {
                break;
            }
            let entry = DirEntry::decode_from(&raw)?;
            if entry.is_used() {
                let name = entry.name_bytes();
                let is_dot = name == b"." || name == b"..";
                if include_dots || !is_dot {
                    yielded += 1;
                    if !f(&entry) {
                        break;
                    }
                }
            }
            off += DIR_ENTRY_SIZE as u32;
        }
        Ok(yielded)
    }

    /// Copy up to `out.len()` directory entries (excluding `.` and `..`) into `out`.
    pub fn read_dir_slice(&mut self, path: &str, out: &mut [DirEntry]) -> Result<usize, FsError> {
        let mut count = 0usize;
        self.read_dir(path, |entry| {
            if count < out.len() {
                out[count] = *entry;
                count += 1;
                count < out.len()
            } else {
                false
            }
        })?;
        Ok(count)
    }

    /// Fetch the `index`-th directory entry (excluding `.` and `..`), if present.
    pub fn read_dir_at(&mut self, path: &str, index: u32) -> Result<Option<DirEntry>, FsError> {
        let mut cur = 0u32;
        let mut found = None;
        self.read_dir(path, |entry| {
            if cur == index {
                found = Some(*entry);
                false
            } else {
                cur += 1;
                true
            }
        })?;
        Ok(found)
    }

    /// Return aggregate block, inode, and byte usage statistics.
    pub fn stats(&mut self) -> Result<FsStats, FsError> {
        let used_blocks = self.count_bitmap_used(
            self.sb.data_bitmap_lba,
            self.sb.data_bitmap_sectors,
            self.sb.data_sectors,
        )?;
        let used_inodes = self.count_bitmap_used(
            self.sb.inode_bitmap_lba,
            self.sb.inode_bitmap_sectors,
            self.sb.inode_count,
        )?;
        let free_blocks = self.sb.data_sectors.saturating_sub(used_blocks);
        let free_inodes = self.sb.inode_count.saturating_sub(used_inodes);
        let total_bytes = (self.sb.data_sectors as u64) * (SECTOR_SIZE as u64);
        let used_bytes = (used_blocks as u64) * (SECTOR_SIZE as u64);
        let free_bytes = (free_blocks as u64) * (SECTOR_SIZE as u64);
        Ok(FsStats {
            total_sectors: self.sb.total_sectors,
            data_sectors: self.sb.data_sectors,
            used_blocks,
            free_blocks,
            total_inodes: self.sb.inode_count,
            used_inodes,
            free_inodes,
            total_bytes,
            used_bytes,
            free_bytes,
        })
    }

    /// Run a full filesystem integrity check.
    ///
    /// With `feature = "std"`, supports any image size dynamically.
    /// Under `no_std`, uses fixed stack buffers supporting up to 8 MiB images (16,384 sectors)
    /// and 512 inodes; use `fsck_with_scratch` for larger images or tighter stacks.
    #[cfg(feature = "std")]
    pub fn fsck(&mut self) -> Result<FsckReport, FsError> {
        let data_bytes = div_ceil_u32(self.sb.data_sectors, 8) as usize;
        let inode_bytes = div_ceil_u32(self.sb.inode_count, 8) as usize;
        let ic = self.sb.inode_count as usize;
        let mut seen_data = vec![0u8; data_bytes];
        let mut seen_inodes = vec![0u8; inode_bytes];
        let mut dir_parents = vec![0u32; ic];
        let mut visited_dirs = vec![0u8; inode_bytes];
        let mut queue = vec![0u32; ic];
        self.fsck_with_scratch(
            &mut seen_data,
            &mut seen_inodes,
            &mut dir_parents,
            &mut visited_dirs,
            &mut queue,
        )
    }

    /// Run a full filesystem integrity check without heap allocation (up to 8 MiB / 512 inodes).
    #[cfg(not(feature = "std"))]
    pub fn fsck(&mut self) -> Result<FsckReport, FsError> {
        let data_bytes = div_ceil_u32(self.sb.data_sectors, 8) as usize;
        let inode_bytes = div_ceil_u32(self.sb.inode_count, 8) as usize;
        let ic = self.sb.inode_count as usize;
        if data_bytes > NO_STD_MAX_FSCK_DATA_BYTES || ic > NO_STD_MAX_FSCK_INODES {
            return Err(FsError::BufferTooSmall);
        }
        let mut seen_data = [0u8; NO_STD_MAX_FSCK_DATA_BYTES];
        let mut seen_inodes = [0u8; NO_STD_MAX_FSCK_INODES / 8];
        let mut dir_parents = [0u32; NO_STD_MAX_FSCK_INODES];
        let mut visited_dirs = [0u8; NO_STD_MAX_FSCK_INODES / 8];
        let mut queue = [0u32; NO_STD_MAX_FSCK_INODES];
        self.fsck_with_scratch(
            &mut seen_data[..data_bytes],
            &mut seen_inodes[..inode_bytes],
            &mut dir_parents[..ic],
            &mut visited_dirs[..inode_bytes],
            &mut queue[..ic],
        )
    }

    /// Caller-buffered `fsck` suitable for strict zero-allocation environments.
    ///
    /// Required buffer lengths:
    /// - `seen_data.len() >= div_ceil(data_sectors, 8)`
    /// - `seen_inodes.len() >= div_ceil(inode_count, 8)`
    /// - `visited_dirs.len() >= div_ceil(inode_count, 8)`
    /// - `dir_parents.len() >= inode_count`
    /// - `queue.len() >= inode_count`
    pub fn fsck_with_scratch(
        &mut self,
        seen_data: &mut [u8],
        seen_inodes: &mut [u8],
        dir_parents: &mut [u32],
        visited_dirs: &mut [u8],
        queue: &mut [u32],
    ) -> Result<FsckReport, FsError> {
        let mut report = FsckReport::default();

        // 1. Re-read and validate superblock directly from disk.
        let mut sb_sec = [0u8; SECTOR_SIZE];
        self.dev.read_sector(0, &mut sb_sec)?;
        let sb = match Superblock::decode_and_validate(&sb_sec, self.dev.num_sectors()) {
            Ok(s) => {
                report.superblock_ok = true;
                s
            }
            Err(_) => {
                report.superblock_ok = false;
                return Ok(report);
            }
        };

        let need_data = div_ceil_u32(sb.data_sectors, 8) as usize;
        let need_ino = div_ceil_u32(sb.inode_count, 8) as usize;
        let ic = sb.inode_count as usize;
        if seen_data.len() < need_data
            || seen_inodes.len() < need_ino
            || visited_dirs.len() < need_ino
            || dir_parents.len() < ic
            || queue.len() < ic
        {
            return Err(FsError::BufferTooSmall);
        }

        seen_data[..need_data].fill(0);
        seen_inodes[..need_ino].fill(0);
        visited_dirs[..need_ino].fill(0);
        dir_parents[..ic].fill(crate::UNUSED_INODE);

        // 2. Scan all inodes and record every claimed block (including indirect & double-indirect).
        let mut ino = 0u32;
        while ino < sb.inode_count {
            let inode = match self.read_inode(ino) {
                Ok(i) => i,
                Err(_) => {
                    report.invalid_dir_entries += 1;
                    ino += 1;
                    continue;
                }
            };
            if inode.kind == NodeKind::Free {
                ino += 1;
                continue;
            }
            set_bit(seen_inodes, ino as usize);
            report.live_inodes += 1;
            match inode.kind {
                NodeKind::File => report.live_files += 1,
                NodeKind::Dir => report.live_dirs += 1,
                NodeKind::Free => {}
            }

            let mut i = 0usize;
            while i < DIRECT_BLOCKS {
                let lba = inode.direct[i];
                if lba != FREE_BLOCK {
                    self.fsck_claim_block(&sb, lba, seen_data, &mut report);
                }
                i += 1;
            }

            if inode.indirect != FREE_BLOCK {
                let ind_lba = inode.indirect;
                let ok = self.fsck_claim_block(&sb, ind_lba, seen_data, &mut report);
                if ok {
                    let mut ind_sec = [0u8; SECTOR_SIZE];
                    self.dev.read_sector(ind_lba, &mut ind_sec)?;
                    let mut p = 0usize;
                    while p < PTRS_PER_SECTOR {
                        let ptr = read_u32_le(&ind_sec, p * 4);
                        if ptr != FREE_BLOCK {
                            self.fsck_claim_block(&sb, ptr, seen_data, &mut report);
                        }
                        p += 1;
                    }
                }
            }

            if inode.double_indirect != FREE_BLOCK {
                let l1_lba = inode.double_indirect;
                let l1_ok = self.fsck_claim_block(&sb, l1_lba, seen_data, &mut report);
                if l1_ok {
                    let mut l1_sec = [0u8; SECTOR_SIZE];
                    self.dev.read_sector(l1_lba, &mut l1_sec)?;
                    let mut p1 = 0usize;
                    while p1 < PTRS_PER_SECTOR {
                        let l2_lba = read_u32_le(&l1_sec, p1 * 4);
                        if l2_lba != FREE_BLOCK {
                            let l2_ok =
                                self.fsck_claim_block(&sb, l2_lba, seen_data, &mut report);
                            if l2_ok {
                                let mut l2_sec = [0u8; SECTOR_SIZE];
                                self.dev.read_sector(l2_lba, &mut l2_sec)?;
                                let mut p2 = 0usize;
                                while p2 < PTRS_PER_SECTOR {
                                    let ptr = read_u32_le(&l2_sec, p2 * 4);
                                    if ptr != FREE_BLOCK {
                                        self.fsck_claim_block(&sb, ptr, seen_data, &mut report);
                                    }
                                    p2 += 1;
                                }
                            }
                        }
                        p1 += 1;
                    }
                }
            }

            ino += 1;
        }

        // 3. Cross-check inode bitmap against live inodes.
        let mut sec_buf = [0u8; SECTOR_SIZE];
        let mut s = 0u32;
        while s < sb.inode_bitmap_sectors {
            self.dev.read_sector(sb.inode_bitmap_lba + s, &mut sec_buf)?;
            let base = s * (SECTOR_SIZE as u32 * 8);
            let mut b = 0u32;
            while b < (SECTOR_SIZE as u32 * 8) {
                let idx = base + b;
                if idx >= sb.inode_count {
                    break;
                }
                let on_disk = get_bit(&sec_buf, b as usize);
                let live = get_bit(seen_inodes, idx as usize);
                if on_disk && !live {
                    report.leaked_inodes += 1;
                } else if !on_disk && live {
                    report.unmarked_inodes += 1;
                }
                b += 1;
            }
            s += 1;
        }

        // 4. Cross-check data bitmap against claimed blocks.
        let mut s = 0u32;
        while s < sb.data_bitmap_sectors {
            self.dev.read_sector(sb.data_bitmap_lba + s, &mut sec_buf)?;
            let base = s * (SECTOR_SIZE as u32 * 8);
            let mut b = 0u32;
            while b < (SECTOR_SIZE as u32 * 8) {
                let idx = base + b;
                if idx >= sb.data_sectors {
                    break;
                }
                let on_disk = get_bit(&sec_buf, b as usize);
                let claimed = get_bit(seen_data, idx as usize);
                if on_disk && !claimed {
                    report.leaked_blocks += 1;
                } else if !on_disk && claimed {
                    report.unmarked_blocks += 1;
                }
                b += 1;
            }
            s += 1;
        }

        // 5. Walk directory tree from root iteratively (detects cycles, bad links, orphans).
        // Reuse `seen_inodes` to mark reachable live inodes by clearing reached bits.
        let root = sb.root_inode;
        let root_inode = self.read_inode(root)?;
        if root_inode.kind != NodeKind::Dir {
            report.dir_link_errors += 1;
            return Ok(report);
        }

        let mut q_head = 0usize;
        let mut q_tail = 0usize;
        queue[q_tail] = root;
        q_tail += 1;
        set_bit(visited_dirs, root as usize);
        dir_parents[root as usize] = root;
        clear_bit(seen_inodes, root as usize);

        let mut raw_a = [0u8; DIR_ENTRY_SIZE];
        let mut raw_b = [0u8; DIR_ENTRY_SIZE];

        while q_head < q_tail {
            let dir_ino = queue[q_head];
            q_head += 1;
            let expected_parent = dir_parents[dir_ino as usize];
            let dir_inode = self.read_inode(dir_ino)?;
            if dir_inode.kind != NodeKind::Dir {
                report.dir_link_errors += 1;
                continue;
            }
            if dir_inode.size % (DIR_ENTRY_SIZE as u32) != 0 {
                report.invalid_dir_entries += 1;
            }

            let mut saw_dot = false;
            let mut saw_dotdot = false;
            let mut off = 0u32;
            while off + (DIR_ENTRY_SIZE as u32) <= dir_inode.size {
                self.read_inode_bytes(&dir_inode, off, &mut raw_a)?;
                let entry = match DirEntry::decode_from(&raw_a) {
                    Ok(e) => e,
                    Err(_) => {
                        report.invalid_dir_entries += 1;
                        off += DIR_ENTRY_SIZE as u32;
                        continue;
                    }
                };
                if !entry.is_used() {
                    off += DIR_ENTRY_SIZE as u32;
                    continue;
                }
                if entry.name_str().is_err() {
                    report.invalid_dir_entries += 1;
                    off += DIR_ENTRY_SIZE as u32;
                    continue;
                }
                let name = entry.name_bytes();
                if entry.inode >= sb.inode_count {
                    report.invalid_dir_entries += 1;
                    off += DIR_ENTRY_SIZE as u32;
                    continue;
                }

                if name == b"." {
                    saw_dot = true;
                    if entry.inode != dir_ino || entry.kind != NodeKind::Dir {
                        report.dir_link_errors += 1;
                    }
                } else if name == b".." {
                    saw_dotdot = true;
                    if entry.inode != expected_parent || entry.kind != NodeKind::Dir {
                        report.dir_link_errors += 1;
                    }
                } else {
                    if crate::bytes_contain(name, b'/') || crate::bytes_contain(name, 0) {
                        report.invalid_dir_entries += 1;
                    }
                    // Check duplicate names earlier in the same directory.
                    let mut prev_off = 0u32;
                    while prev_off < off {
                        self.read_inode_bytes(&dir_inode, prev_off, &mut raw_b)?;
                        if let Ok(prev) = DirEntry::decode_from(&raw_b) {
                            if prev.is_used() && prev.name_bytes() == name {
                                report.invalid_dir_entries += 1;
                                break;
                            }
                        }
                        prev_off += DIR_ENTRY_SIZE as u32;
                    }

                    let target_inode = match self.read_inode(entry.inode) {
                        Ok(i) => i,
                        Err(_) => {
                            report.invalid_dir_entries += 1;
                            off += DIR_ENTRY_SIZE as u32;
                            continue;
                        }
                    };
                    if target_inode.kind == NodeKind::Free || target_inode.kind != entry.kind {
                        report.invalid_dir_entries += 1;
                        off += DIR_ENTRY_SIZE as u32;
                        continue;
                    }

                    if target_inode.kind == NodeKind::Dir {
                        if get_bit(visited_dirs, entry.inode as usize) {
                            report.cycle_errors += 1;
                        } else {
                            set_bit(visited_dirs, entry.inode as usize);
                            dir_parents[entry.inode as usize] = dir_ino;
                            clear_bit(seen_inodes, entry.inode as usize);
                            if q_tail < queue.len() {
                                queue[q_tail] = entry.inode;
                                q_tail += 1;
                            }
                        }
                    } else {
                        clear_bit(seen_inodes, entry.inode as usize);
                    }
                }

                off += DIR_ENTRY_SIZE as u32;
            }

            if !saw_dot || !saw_dotdot {
                report.dir_link_errors += 1;
            }
        }

        // Any bit still set in `seen_inodes` is a live inode unreachable from root.
        let mut idx = 0u32;
        while idx < sb.inode_count {
            if get_bit(seen_inodes, idx as usize) {
                report.orphan_inodes += 1;
            }
            idx += 1;
        }

        Ok(report)
    }

    fn fsck_claim_block(
        &self,
        sb: &Superblock,
        lba: u32,
        seen_data: &mut [u8],
        report: &mut FsckReport,
    ) -> bool {
        if !sb.is_valid_data_lba(lba) {
            report.out_of_range_blocks += 1;
            return false;
        }
        let rel = (lba - sb.data_start_lba) as usize;
        if get_bit(seen_data, rel) {
            report.duplicate_blocks += 1;
            return false;
        }
        set_bit(seen_data, rel);
        report.claimed_blocks += 1;
        true
    }

    // --- Internal directory helpers ---

    fn init_dir_dots(&mut self, dir_ino: u32, parent_ino: u32) -> Result<(), FsError> {
        let mut dir_inode = self.read_inode(dir_ino)?;
        let dot = DirEntry::new(dir_ino, NodeKind::Dir, b".")?;
        let dotdot = DirEntry::new(parent_ino, NodeKind::Dir, b"..")?;
        let mut buf = [0u8; DIR_ENTRY_SIZE * 2];
        dot.encode_into(&mut buf[0..DIR_ENTRY_SIZE]);
        dotdot.encode_into(&mut buf[DIR_ENTRY_SIZE..DIR_ENTRY_SIZE * 2]);
        let res = self.write_inode_bytes(dir_ino, &mut dir_inode, 0, &buf);
        dir_inode.mtime = self.now;
        let _ = self.write_inode(dir_ino, &dir_inode);
        res.map(|_| ())
    }

    fn dir_find(
        &mut self,
        _dir_ino: u32,
        dir_inode: &Inode,
        name: &[u8],
    ) -> Result<Option<(u32, u32)>, FsError> {
        let mut raw = [0u8; DIR_ENTRY_SIZE];
        let mut off = 0u32;
        while off + (DIR_ENTRY_SIZE as u32) <= dir_inode.size {
            let n = self.read_inode_bytes(dir_inode, off, &mut raw)?;
            if n < DIR_ENTRY_SIZE {
                break;
            }
            let entry = DirEntry::decode_from(&raw)?;
            if entry.is_used() && entry.name_bytes() == name {
                return Ok(Some((entry.inode, off)));
            }
            off += DIR_ENTRY_SIZE as u32;
        }
        Ok(None)
    }

    fn dir_is_empty(&mut self, dir_inode: &Inode) -> Result<bool, FsError> {
        let mut raw = [0u8; DIR_ENTRY_SIZE];
        let mut off = 0u32;
        while off + (DIR_ENTRY_SIZE as u32) <= dir_inode.size {
            let n = self.read_inode_bytes(dir_inode, off, &mut raw)?;
            if n < DIR_ENTRY_SIZE {
                break;
            }
            let entry = DirEntry::decode_from(&raw)?;
            if entry.is_used() {
                let name = entry.name_bytes();
                if name != b"." && name != b".." {
                    return Ok(false);
                }
            }
            off += DIR_ENTRY_SIZE as u32;
        }
        Ok(true)
    }

    fn dir_add_entry(
        &mut self,
        dir_ino: u32,
        dir_inode: &mut Inode,
        entry: &DirEntry,
    ) -> Result<(), FsError> {
        let mut raw = [0u8; DIR_ENTRY_SIZE];
        let mut off = 0u32;
        let mut target_off = dir_inode.size;
        while off + (DIR_ENTRY_SIZE as u32) <= dir_inode.size {
            let n = self.read_inode_bytes(dir_inode, off, &mut raw)?;
            if n < DIR_ENTRY_SIZE {
                break;
            }
            let existing = DirEntry::decode_from(&raw)?;
            if !existing.is_used() {
                target_off = off;
                break;
            }
            off += DIR_ENTRY_SIZE as u32;
        }
        entry.encode_into(&mut raw);
        let res = self.write_inode_bytes(dir_ino, dir_inode, target_off, &raw);
        if res.is_err() {
            let _ = self.write_inode(dir_ino, dir_inode);
        }
        res.map(|_| ())
    }

    fn dir_clear_slot(
        &mut self,
        dir_ino: u32,
        dir_inode: &mut Inode,
        slot_off: u32,
    ) -> Result<(), FsError> {
        let mut raw = [0u8; DIR_ENTRY_SIZE];
        DirEntry::unused().encode_into(&mut raw);
        self.write_inode_bytes(dir_ino, dir_inode, slot_off, &raw)?;
        Ok(())
    }

    // --- Internal byte I/O over inode block tree ---

    fn read_inode_bytes(
        &mut self,
        inode: &Inode,
        offset: u32,
        buf: &mut [u8],
    ) -> Result<usize, FsError> {
        if buf.is_empty() || offset >= inode.size {
            return Ok(0);
        }
        let avail = (inode.size - offset) as usize;
        let to_read = core::cmp::min(buf.len(), avail);
        let mut sec = [0u8; SECTOR_SIZE];
        let mut done = 0usize;

        while done < to_read {
            let cur = offset + (done as u32);
            let logical = cur / (SECTOR_SIZE as u32);
            let sec_off = (cur % (SECTOR_SIZE as u32)) as usize;
            let chunk = core::cmp::min(SECTOR_SIZE - sec_off, to_read - done);

            let lba = self.get_block(inode, logical)?;
            if lba == FREE_BLOCK {
                buf[done..done + chunk].fill(0);
            } else {
                self.dev.read_sector(lba, &mut sec)?;
                buf[done..done + chunk].copy_from_slice(&sec[sec_off..sec_off + chunk]);
            }
            done += chunk;
        }
        Ok(to_read)
    }

    fn write_inode_bytes(
        &mut self,
        _ino: u32,
        inode: &mut Inode,
        offset: u32,
        data: &[u8],
    ) -> Result<usize, FsError> {
        if data.is_empty() {
            return Ok(0);
        }
        let end = (offset as u64)
            .checked_add(data.len() as u64)
            .ok_or(FsError::FileTooLarge)?;
        if end > crate::MAX_FILE_SIZE {
            return Err(FsError::FileTooLarge);
        }

        let mut sec = [0u8; SECTOR_SIZE];
        let mut done = 0usize;
        while done < data.len() {
            let cur = offset + (done as u32);
            let logical = cur / (SECTOR_SIZE as u32);
            let sec_off = (cur % (SECTOR_SIZE as u32)) as usize;
            let chunk = core::cmp::min(SECTOR_SIZE - sec_off, data.len() - done);

            let lba = self.get_or_alloc_block(inode, logical)?;
            if sec_off == 0 && chunk == SECTOR_SIZE {
                sec.copy_from_slice(&data[done..done + SECTOR_SIZE]);
                self.dev.write_sector(lba, &sec)?;
            } else {
                self.dev.read_sector(lba, &mut sec)?;
                sec[sec_off..sec_off + chunk].copy_from_slice(&data[done..done + chunk]);
                self.dev.write_sector(lba, &sec)?;
            }
            done += chunk;
            let written_end = cur + (chunk as u32);
            if written_end > inode.size {
                inode.size = written_end;
            }
        }
        Ok(done)
    }

    // --- Block pointer lookup, allocation, and reclamation ---

    fn get_block(&mut self, inode: &Inode, logical: u32) -> Result<u32, FsError> {
        if logical < SINGLE_IND_START {
            return Ok(inode.direct[logical as usize]);
        }
        if logical < SINGLE_IND_END {
            if inode.indirect == FREE_BLOCK {
                return Ok(FREE_BLOCK);
            }
            self.validate_data_lba(inode.indirect)?;
            let mut ind = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.indirect, &mut ind)?;
            let idx = (logical - SINGLE_IND_START) as usize;
            let ptr = read_u32_le(&ind, idx * 4);
            if ptr != FREE_BLOCK {
                self.validate_data_lba(ptr)?;
            }
            return Ok(ptr);
        }
        if logical < DOUBLE_IND_END {
            if inode.double_indirect == FREE_BLOCK {
                return Ok(FREE_BLOCK);
            }
            self.validate_data_lba(inode.double_indirect)?;
            let rel = logical - DOUBLE_IND_START;
            let i1 = (rel / (PTRS_PER_SECTOR as u32)) as usize;
            let i2 = (rel % (PTRS_PER_SECTOR as u32)) as usize;

            let mut l1 = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.double_indirect, &mut l1)?;
            let l2_lba = read_u32_le(&l1, i1 * 4);
            if l2_lba == FREE_BLOCK {
                return Ok(FREE_BLOCK);
            }
            self.validate_data_lba(l2_lba)?;

            let mut l2 = [0u8; SECTOR_SIZE];
            self.dev.read_sector(l2_lba, &mut l2)?;
            let ptr = read_u32_le(&l2, i2 * 4);
            if ptr != FREE_BLOCK {
                self.validate_data_lba(ptr)?;
            }
            return Ok(ptr);
        }
        Err(FsError::FileTooLarge)
    }

    fn get_or_alloc_block(&mut self, inode: &mut Inode, logical: u32) -> Result<u32, FsError> {
        if logical >= (MAX_FILE_BLOCKS as u32) {
            return Err(FsError::FileTooLarge);
        }

        // Direct block.
        if logical < SINGLE_IND_START {
            let idx = logical as usize;
            if inode.direct[idx] != FREE_BLOCK {
                self.validate_data_lba(inode.direct[idx])?;
                return Ok(inode.direct[idx]);
            }
            let lba = self.alloc_zeroed_block()?;
            inode.direct[idx] = lba;
            return Ok(lba);
        }

        // Single-indirect block.
        if logical < SINGLE_IND_END {
            let idx = (logical - SINGLE_IND_START) as usize;
            let mut allocated_ind = false;
            if inode.indirect == FREE_BLOCK {
                inode.indirect = self.alloc_zeroed_block()?;
                allocated_ind = true;
            } else {
                self.validate_data_lba(inode.indirect)?;
            }

            let mut ind = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.indirect, &mut ind)?;
            let existing = read_u32_le(&ind, idx * 4);
            if existing != FREE_BLOCK {
                self.validate_data_lba(existing)?;
                return Ok(existing);
            }

            let data_lba = match self.alloc_zeroed_block() {
                Ok(b) => b,
                Err(e) => {
                    if allocated_ind {
                        let old = inode.indirect;
                        inode.indirect = FREE_BLOCK;
                        let _ = self.free_block(old);
                    }
                    return Err(e);
                }
            };
            write_u32_le(&mut ind, idx * 4, data_lba);
            if let Err(e) = self.dev.write_sector(inode.indirect, &ind) {
                let _ = self.free_block(data_lba);
                if allocated_ind {
                    let old = inode.indirect;
                    inode.indirect = FREE_BLOCK;
                    let _ = self.free_block(old);
                }
                return Err(e);
            }
            return Ok(data_lba);
        }

        // Double-indirect block.
        let rel = logical - DOUBLE_IND_START;
        let i1 = (rel / (PTRS_PER_SECTOR as u32)) as usize;
        let i2 = (rel % (PTRS_PER_SECTOR as u32)) as usize;

        let mut allocated_l1 = false;
        if inode.double_indirect == FREE_BLOCK {
            inode.double_indirect = self.alloc_zeroed_block()?;
            allocated_l1 = true;
        } else {
            self.validate_data_lba(inode.double_indirect)?;
        }

        let mut l1 = [0u8; SECTOR_SIZE];
        self.dev.read_sector(inode.double_indirect, &mut l1)?;
        let mut l2_lba = read_u32_le(&l1, i1 * 4);
        let mut allocated_l2 = false;
        if l2_lba == FREE_BLOCK {
            l2_lba = match self.alloc_zeroed_block() {
                Ok(b) => b,
                Err(e) => {
                    if allocated_l1 {
                        let old = inode.double_indirect;
                        inode.double_indirect = FREE_BLOCK;
                        let _ = self.free_block(old);
                    }
                    return Err(e);
                }
            };
            allocated_l2 = true;
            write_u32_le(&mut l1, i1 * 4, l2_lba);
            if let Err(e) = self.dev.write_sector(inode.double_indirect, &l1) {
                let _ = self.free_block(l2_lba);
                if allocated_l1 {
                    let old = inode.double_indirect;
                    inode.double_indirect = FREE_BLOCK;
                    let _ = self.free_block(old);
                }
                return Err(e);
            }
        } else {
            self.validate_data_lba(l2_lba)?;
        }

        let mut l2 = [0u8; SECTOR_SIZE];
        self.dev.read_sector(l2_lba, &mut l2)?;
        let existing = read_u32_le(&l2, i2 * 4);
        if existing != FREE_BLOCK {
            self.validate_data_lba(existing)?;
            return Ok(existing);
        }

        let data_lba = match self.alloc_zeroed_block() {
            Ok(b) => b,
            Err(e) => {
                if allocated_l2 {
                    write_u32_le(&mut l1, i1 * 4, FREE_BLOCK);
                    let _ = self.dev.write_sector(inode.double_indirect, &l1);
                    let _ = self.free_block(l2_lba);
                }
                if allocated_l1 {
                    let old = inode.double_indirect;
                    inode.double_indirect = FREE_BLOCK;
                    let _ = self.free_block(old);
                }
                return Err(e);
            }
        };

        write_u32_le(&mut l2, i2 * 4, data_lba);
        if let Err(e) = self.dev.write_sector(l2_lba, &l2) {
            let _ = self.free_block(data_lba);
            if allocated_l2 {
                write_u32_le(&mut l1, i1 * 4, FREE_BLOCK);
                let _ = self.dev.write_sector(inode.double_indirect, &l1);
                let _ = self.free_block(l2_lba);
            }
            if allocated_l1 {
                let old = inode.double_indirect;
                inode.double_indirect = FREE_BLOCK;
                let _ = self.free_block(old);
            }
            return Err(e);
        }
        Ok(data_lba)
    }

    fn shrink_inode_data(&mut self, inode: &mut Inode, new_size: u32) -> Result<(), FsError> {
        let keep_blocks = div_ceil_u32(new_size, SECTOR_SIZE as u32);

        // Zero trailing bytes in the last partial sector so future growth doesn't expose stale data.
        let tail_off = (new_size % (SECTOR_SIZE as u32)) as usize;
        if tail_off != 0 {
            let last_logical = new_size / (SECTOR_SIZE as u32);
            let lba = self.get_block(inode, last_logical)?;
            if lba != FREE_BLOCK {
                let mut sec = [0u8; SECTOR_SIZE];
                self.dev.read_sector(lba, &mut sec)?;
                sec[tail_off..SECTOR_SIZE].fill(0);
                self.dev.write_sector(lba, &sec)?;
            }
        }

        // Free direct blocks >= keep_blocks.
        let mut i = keep_blocks as usize;
        while i < DIRECT_BLOCKS {
            let lba = inode.direct[i];
            if lba != FREE_BLOCK {
                self.free_block(lba)?;
                inode.direct[i] = FREE_BLOCK;
            }
            i += 1;
        }

        // Free single-indirect entries >= keep_blocks.
        if inode.indirect != FREE_BLOCK {
            let mut ind = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.indirect, &mut ind)?;
            let mut dirty = false;
            let mut any_left = false;
            let mut p = 0usize;
            while p < PTRS_PER_SECTOR {
                let ptr = read_u32_le(&ind, p * 4);
                if ptr != FREE_BLOCK {
                    let logical = SINGLE_IND_START + (p as u32);
                    if logical >= keep_blocks {
                        self.free_block(ptr)?;
                        write_u32_le(&mut ind, p * 4, FREE_BLOCK);
                        dirty = true;
                    } else {
                        any_left = true;
                    }
                }
                p += 1;
            }
            if !any_left {
                let old = inode.indirect;
                inode.indirect = FREE_BLOCK;
                self.free_block(old)?;
            } else if dirty {
                self.dev.write_sector(inode.indirect, &ind)?;
            }
        }

        // Free double-indirect entries >= keep_blocks.
        if inode.double_indirect != FREE_BLOCK {
            let mut l1 = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.double_indirect, &mut l1)?;
            let mut l1_dirty = false;
            let mut l1_any = false;
            let mut p1 = 0usize;
            while p1 < PTRS_PER_SECTOR {
                let l2_lba = read_u32_le(&l1, p1 * 4);
                if l2_lba != FREE_BLOCK {
                    let mut l2 = [0u8; SECTOR_SIZE];
                    self.dev.read_sector(l2_lba, &mut l2)?;
                    let mut l2_dirty = false;
                    let mut l2_any = false;
                    let base = DOUBLE_IND_START + (p1 as u32) * (PTRS_PER_SECTOR as u32);
                    let mut p2 = 0usize;
                    while p2 < PTRS_PER_SECTOR {
                        let ptr = read_u32_le(&l2, p2 * 4);
                        if ptr != FREE_BLOCK {
                            let logical = base + (p2 as u32);
                            if logical >= keep_blocks {
                                self.free_block(ptr)?;
                                write_u32_le(&mut l2, p2 * 4, FREE_BLOCK);
                                l2_dirty = true;
                            } else {
                                l2_any = true;
                            }
                        }
                        p2 += 1;
                    }
                    if !l2_any {
                        self.free_block(l2_lba)?;
                        write_u32_le(&mut l1, p1 * 4, FREE_BLOCK);
                        l1_dirty = true;
                    } else {
                        l1_any = true;
                        if l2_dirty {
                            self.dev.write_sector(l2_lba, &l2)?;
                        }
                    }
                }
                p1 += 1;
            }
            if !l1_any {
                let old = inode.double_indirect;
                inode.double_indirect = FREE_BLOCK;
                self.free_block(old)?;
            } else if l1_dirty {
                self.dev.write_sector(inode.double_indirect, &l1)?;
            }
        }

        Ok(())
    }

    fn free_all_blocks(&mut self, inode: &mut Inode) -> Result<(), FsError> {
        self.shrink_inode_data(inode, 0)
    }

    fn count_inode_blocks(&mut self, inode: &Inode) -> Result<u32, FsError> {
        let mut count = 0u32;
        let mut i = 0usize;
        while i < DIRECT_BLOCKS {
            if inode.direct[i] != FREE_BLOCK {
                count += 1;
            }
            i += 1;
        }
        if inode.indirect != FREE_BLOCK {
            count += 1;
            let mut ind = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.indirect, &mut ind)?;
            count += count_nonzero_ptrs(&ind);
        }
        if inode.double_indirect != FREE_BLOCK {
            count += 1;
            let mut l1 = [0u8; SECTOR_SIZE];
            self.dev.read_sector(inode.double_indirect, &mut l1)?;
            let mut l2 = [0u8; SECTOR_SIZE];
            let mut p1 = 0usize;
            while p1 < PTRS_PER_SECTOR {
                let l2_lba = read_u32_le(&l1, p1 * 4);
                p1 += 1;
                if l2_lba != FREE_BLOCK {
                    count += 1;
                    self.dev.read_sector(l2_lba, &mut l2)?;
                    count += count_nonzero_ptrs(&l2);
                }
            }
        }
        Ok(count)
    }

    // --- Inode & bitmap helpers ---

    fn read_inode(&mut self, ino: u32) -> Result<Inode, FsError> {
        if ino >= self.sb.inode_count {
            return Err(FsError::CorruptInode);
        }
        let sec_idx = ino / (INODES_PER_SECTOR as u32);
        let off = ((ino % (INODES_PER_SECTOR as u32)) as usize) * INODE_SIZE;
        let mut sec = [0u8; SECTOR_SIZE];
        self.dev.read_sector(self.sb.inode_table_lba + sec_idx, &mut sec)?;
        Inode::decode_from(&sec[off..off + INODE_SIZE])
    }

    fn write_inode(&mut self, ino: u32, inode: &Inode) -> Result<(), FsError> {
        if ino >= self.sb.inode_count {
            return Err(FsError::CorruptInode);
        }
        let sec_idx = ino / (INODES_PER_SECTOR as u32);
        let off = ((ino % (INODES_PER_SECTOR as u32)) as usize) * INODE_SIZE;
        let mut sec = [0u8; SECTOR_SIZE];
        self.dev.read_sector(self.sb.inode_table_lba + sec_idx, &mut sec)?;
        inode.encode_into(&mut sec[off..off + INODE_SIZE]);
        self.dev.write_sector(self.sb.inode_table_lba + sec_idx, &sec)
    }

    fn alloc_inode(&mut self) -> Result<u32, FsError> {
        let idx = self.alloc_bitmap_bit(
            self.sb.inode_bitmap_lba,
            self.sb.inode_bitmap_sectors,
            self.sb.inode_count,
            FsError::NoInodes,
        )?;
        Ok(idx)
    }

    fn free_inode(&mut self, ino: u32) -> Result<(), FsError> {
        if ino >= self.sb.inode_count {
            return Err(FsError::CorruptInode);
        }
        self.set_bitmap_bit(self.sb.inode_bitmap_lba, self.sb.inode_bitmap_sectors, ino, false)
    }

    fn alloc_zeroed_block(&mut self) -> Result<u32, FsError> {
        let rel = self.alloc_bitmap_bit(
            self.sb.data_bitmap_lba,
            self.sb.data_bitmap_sectors,
            self.sb.data_sectors,
            FsError::NoSpace,
        )?;
        let lba = self.sb.data_start_lba + rel;
        let zero = [0u8; SECTOR_SIZE];
        if let Err(e) = self.dev.write_sector(lba, &zero) {
            let _ = self.set_bitmap_bit(
                self.sb.data_bitmap_lba,
                self.sb.data_bitmap_sectors,
                rel,
                false,
            );
            return Err(e);
        }
        Ok(lba)
    }

    fn free_block(&mut self, lba: u32) -> Result<(), FsError> {
        self.validate_data_lba(lba)?;
        let rel = lba - self.sb.data_start_lba;
        self.set_bitmap_bit(
            self.sb.data_bitmap_lba,
            self.sb.data_bitmap_sectors,
            rel,
            false,
        )
    }

    #[inline]
    fn validate_data_lba(&self, lba: u32) -> Result<(), FsError> {
        if self.sb.is_valid_data_lba(lba) {
            Ok(())
        } else {
            Err(FsError::CorruptInode)
        }
    }

    fn alloc_bitmap_bit(
        &mut self,
        bm_lba: u32,
        bm_sectors: u32,
        total_bits: u32,
        exhausted: FsError,
    ) -> Result<u32, FsError> {
        let mut sec = [0u8; SECTOR_SIZE];
        let mut s = 0u32;
        while s < bm_sectors {
            self.dev.read_sector(bm_lba + s, &mut sec)?;
            let base = s * (SECTOR_SIZE as u32 * 8);
            let mut byte_idx = 0usize;
            while byte_idx < SECTOR_SIZE {
                let byte = sec[byte_idx];
                if byte != 0xFF {
                    let mut bit = 0u32;
                    while bit < 8 {
                        let global = base + (byte_idx as u32) * 8 + bit;
                        if global >= total_bits {
                            return Err(exhausted);
                        }
                        let mask = 1u8 << bit;
                        if (byte & mask) == 0 {
                            sec[byte_idx] = byte | mask;
                            self.dev.write_sector(bm_lba + s, &sec)?;
                            return Ok(global);
                        }
                        bit += 1;
                    }
                }
                byte_idx += 1;
            }
            s += 1;
        }
        Err(exhausted)
    }

    fn set_bitmap_bit(
        &mut self,
        bm_lba: u32,
        bm_sectors: u32,
        bit_idx: u32,
        value: bool,
    ) -> Result<(), FsError> {
        let bits_per_sec = (SECTOR_SIZE * 8) as u32;
        let s = bit_idx / bits_per_sec;
        if s >= bm_sectors {
            return Err(FsError::OutOfRange);
        }
        let within = (bit_idx % bits_per_sec) as usize;
        let byte_idx = within / 8;
        let mask = 1u8 << (within % 8);
        let mut sec = [0u8; SECTOR_SIZE];
        self.dev.read_sector(bm_lba + s, &mut sec)?;
        if value {
            sec[byte_idx] |= mask;
        } else {
            sec[byte_idx] &= !mask;
        }
        self.dev.write_sector(bm_lba + s, &sec)
    }

    fn count_bitmap_used(
        &mut self,
        bm_lba: u32,
        bm_sectors: u32,
        total_bits: u32,
    ) -> Result<u32, FsError> {
        let mut sec = [0u8; SECTOR_SIZE];
        let mut used = 0u32;
        let mut s = 0u32;
        while s < bm_sectors {
            self.dev.read_sector(bm_lba + s, &mut sec)?;
            let base = s * (SECTOR_SIZE as u32 * 8);
            let mut byte_idx = 0usize;
            while byte_idx < SECTOR_SIZE {
                let mut byte = sec[byte_idx];
                let mut bit = 0u32;
                while bit < 8 {
                    let global = base + (byte_idx as u32) * 8 + bit;
                    if global >= total_bits {
                        return Ok(used);
                    }
                    if (byte & 1) != 0 {
                        used += 1;
                    }
                    byte >>= 1;
                    bit += 1;
                }
                byte_idx += 1;
            }
            s += 1;
        }
        Ok(used)
    }
}

#[inline(never)]
fn step_count_if_used(count: u32, ptr: u32) -> u32 {
    if ptr != FREE_BLOCK {
        count + 1
    } else {
        count
    }
}

#[inline(never)]
fn next_ptr_off(off: usize) -> usize {
    off + 4
}

#[inline(never)]
fn count_nonzero_ptrs(sec: &[u8; SECTOR_SIZE]) -> u32 {
    let mut count = 0u32;
    let mut off = 0usize;
    while off < SECTOR_SIZE {
        let ptr = read_u32_le(sec, off);
        off = next_ptr_off(off);
        count = step_count_if_used(count, ptr);
    }
    count
}

#[inline]
fn get_bit(bits: &[u8], idx: usize) -> bool {
    (bits[idx / 8] & (1u8 << (idx % 8))) != 0
}

#[inline]
fn set_bit(bits: &mut [u8], idx: usize) {
    bits[idx / 8] |= 1u8 << (idx % 8);
}

#[inline]
fn clear_bit(bits: &mut [u8], idx: usize) {
    bits[idx / 8] &= !(1u8 << (idx % 8));
}
