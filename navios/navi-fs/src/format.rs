//! On-disk data structures and serialization helpers for `NAVIFS01`.

use crate::{
    div_ceil_u32, fnv1a_32_skip, read_u16_le, read_u32_le, write_u16_le, write_u32_le,
    DIRECT_BLOCKS, DIR_ENTRY_SIZE, FsError, INODES_PER_SECTOR, INODE_SIZE, MAGIC, MAX_NAME_LEN,
    ROOT_INODE, SECTOR_SIZE, UNUSED_INODE, VERSION,
};

const SB_CHECKSUM_OFF: usize = 60;
const SB_CHECKSUM_END: usize = 64;
const BITS_PER_SECTOR: u32 = (SECTOR_SIZE * 8) as u32;

/// Kind of filesystem node stored in an inode or directory entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeKind {
    Free = 0,
    File = 1,
    Dir = 2,
}

impl NodeKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(NodeKind::Free),
            1 => Some(NodeKind::File),
            2 => Some(NodeKind::Dir),
            _ => None,
        }
    }
}

/// Sector 0 superblock metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Superblock {
    pub magic: [u8; 8],
    pub version: u32,
    pub total_sectors: u32,
    pub inode_count: u32,
    pub inode_bitmap_lba: u32,
    pub inode_bitmap_sectors: u32,
    pub data_bitmap_lba: u32,
    pub data_bitmap_sectors: u32,
    pub inode_table_lba: u32,
    pub inode_table_sectors: u32,
    pub data_start_lba: u32,
    pub data_sectors: u32,
    pub root_inode: u32,
    pub block_size: u32,
    pub checksum: u32,
}

impl Superblock {
    /// Compute layout geometry for a fresh filesystem on `total_sectors`.
    pub fn compute(total_sectors: u32, inode_count: u32) -> Result<Self, FsError> {
        if total_sectors < crate::MIN_IMAGE_SECTORS {
            return Err(FsError::InvalidImage);
        }
        if inode_count < 8 || inode_count > 65536 || inode_count % (INODES_PER_SECTOR as u32) != 0 {
            return Err(FsError::InvalidImage);
        }

        let inode_bitmap_lba = 1u32;
        let inode_bitmap_sectors = div_ceil_u32(inode_count, BITS_PER_SECTOR);
        let inode_table_sectors = div_ceil_u32(inode_count, INODES_PER_SECTOR as u32);

        let fixed_overhead = 1u32
            .checked_add(inode_bitmap_sectors)
            .and_then(|v| v.checked_add(inode_table_sectors))
            .ok_or(FsError::InvalidImage)?;

        if total_sectors <= fixed_overhead + 4 {
            return Err(FsError::InvalidImage);
        }

        let available = total_sectors - fixed_overhead;
        // Each data bitmap sector covers 4096 data sectors and consumes 1 sector itself.
        let data_bitmap_sectors = div_ceil_u32(available, BITS_PER_SECTOR + 1);
        if data_bitmap_sectors == 0 || available <= data_bitmap_sectors {
            return Err(FsError::InvalidImage);
        }

        let data_bitmap_lba = inode_bitmap_lba + inode_bitmap_sectors;
        let inode_table_lba = data_bitmap_lba + data_bitmap_sectors;
        let data_start_lba = inode_table_lba + inode_table_sectors;
        let data_sectors = total_sectors - data_start_lba;

        let mut sb = Self {
            magic: MAGIC,
            version: VERSION,
            total_sectors,
            inode_count,
            inode_bitmap_lba,
            inode_bitmap_sectors,
            data_bitmap_lba,
            data_bitmap_sectors,
            inode_table_lba,
            inode_table_sectors,
            data_start_lba,
            data_sectors,
            root_inode: ROOT_INODE,
            block_size: SECTOR_SIZE as u32,
            checksum: 0,
        };
        let mut raw = [0u8; SECTOR_SIZE];
        sb.encode_into(&mut raw);
        sb.checksum = read_u32_le(&raw, SB_CHECKSUM_OFF);
        Ok(sb)
    }

    /// Pick a balanced default inode count for `total_sectors`.
    pub fn default_inode_count(total_sectors: u32) -> u32 {
        if total_sectors < 512 {
            64
        } else if total_sectors < 2048 {
            128
        } else if total_sectors < 16384 {
            256
        } else {
            512
        }
    }

    /// Encode the superblock (and update its FNV-1a checksum) into a 512-byte sector.
    pub fn encode_into(&self, out: &mut [u8; SECTOR_SIZE]) {
        out.fill(0);
        out[0..8].copy_from_slice(&self.magic);
        write_u32_le(out, 8, self.version);
        write_u32_le(out, 12, self.total_sectors);
        write_u32_le(out, 16, self.inode_count);
        write_u32_le(out, 20, self.inode_bitmap_lba);
        write_u32_le(out, 24, self.inode_bitmap_sectors);
        write_u32_le(out, 28, self.data_bitmap_lba);
        write_u32_le(out, 32, self.data_bitmap_sectors);
        write_u32_le(out, 36, self.inode_table_lba);
        write_u32_le(out, 40, self.inode_table_sectors);
        write_u32_le(out, 44, self.data_start_lba);
        write_u32_le(out, 48, self.data_sectors);
        write_u32_le(out, 52, self.root_inode);
        write_u32_le(out, 56, self.block_size);
        let csum = fnv1a_32_skip(out, SB_CHECKSUM_OFF, SB_CHECKSUM_END);
        write_u32_le(out, SB_CHECKSUM_OFF, csum);
    }

    /// Decode and strictly validate a superblock sector against device capacity.
    pub fn decode_and_validate(raw: &[u8; SECTOR_SIZE], device_sectors: u32) -> Result<Self, FsError> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&raw[0..8]);
        if magic != MAGIC {
            return Err(FsError::InvalidMagic);
        }

        let version = read_u32_le(raw, 8);
        if version != VERSION {
            return Err(FsError::UnsupportedVersion);
        }

        let stored_csum = read_u32_le(raw, SB_CHECKSUM_OFF);
        let computed_csum = fnv1a_32_skip(raw, SB_CHECKSUM_OFF, SB_CHECKSUM_END);
        if stored_csum != computed_csum {
            return Err(FsError::CorruptSuperblock);
        }

        let sb = Self {
            magic,
            version,
            total_sectors: read_u32_le(raw, 12),
            inode_count: read_u32_le(raw, 16),
            inode_bitmap_lba: read_u32_le(raw, 20),
            inode_bitmap_sectors: read_u32_le(raw, 24),
            data_bitmap_lba: read_u32_le(raw, 28),
            data_bitmap_sectors: read_u32_le(raw, 32),
            inode_table_lba: read_u32_le(raw, 36),
            inode_table_sectors: read_u32_le(raw, 40),
            data_start_lba: read_u32_le(raw, 44),
            data_sectors: read_u32_le(raw, 48),
            root_inode: read_u32_le(raw, 52),
            block_size: read_u32_le(raw, 56),
            checksum: stored_csum,
        };

        if sb.block_size != SECTOR_SIZE as u32 {
            return Err(FsError::CorruptSuperblock);
        }
        if sb.total_sectors < crate::MIN_IMAGE_SECTORS || sb.total_sectors > device_sectors {
            return Err(FsError::CorruptSuperblock);
        }
        if sb.inode_count == 0 || sb.root_inode >= sb.inode_count {
            return Err(FsError::CorruptSuperblock);
        }
        if sb.inode_bitmap_lba < 1
            || sb.inode_bitmap_sectors == 0
            || sb.data_bitmap_sectors == 0
            || sb.inode_table_sectors == 0
            || sb.data_sectors == 0
        {
            return Err(FsError::CorruptSuperblock);
        }

        let ibm_end = sb
            .inode_bitmap_lba
            .checked_add(sb.inode_bitmap_sectors)
            .ok_or(FsError::CorruptSuperblock)?;
        let dbm_end = sb
            .data_bitmap_lba
            .checked_add(sb.data_bitmap_sectors)
            .ok_or(FsError::CorruptSuperblock)?;
        let it_end = sb
            .inode_table_lba
            .checked_add(sb.inode_table_sectors)
            .ok_or(FsError::CorruptSuperblock)?;
        let data_end = sb
            .data_start_lba
            .checked_add(sb.data_sectors)
            .ok_or(FsError::CorruptSuperblock)?;

        if ibm_end > sb.data_bitmap_lba
            || dbm_end > sb.inode_table_lba
            || it_end > sb.data_start_lba
            || data_end > sb.total_sectors
        {
            return Err(FsError::CorruptSuperblock);
        }

        let ibm_cap = sb.inode_bitmap_sectors.saturating_mul(BITS_PER_SECTOR);
        let it_cap = sb.inode_table_sectors.saturating_mul(INODES_PER_SECTOR as u32);
        let dbm_cap = sb.data_bitmap_sectors.saturating_mul(BITS_PER_SECTOR);
        if sb.inode_count > ibm_cap || sb.inode_count > it_cap || sb.data_sectors > dbm_cap {
            return Err(FsError::CorruptSuperblock);
        }

        Ok(sb)
    }

    #[inline]
    pub fn is_valid_data_lba(&self, lba: u32) -> bool {
        lba >= self.data_start_lba && lba < self.data_start_lba.saturating_add(self.data_sectors)
    }
}

/// Serialized 64-byte on-disk inode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inode {
    pub kind: NodeKind,
    pub flags: u8,
    pub reserved: u16,
    pub size: u32,
    pub direct: [u32; DIRECT_BLOCKS],
    pub indirect: u32,
    pub double_indirect: u32,
    pub ctime: u32,
    pub mtime: u32,
}

impl Inode {
    pub const fn empty() -> Self {
        Self {
            kind: NodeKind::Free,
            flags: 0,
            reserved: 0,
            size: 0,
            direct: [0u32; DIRECT_BLOCKS],
            indirect: 0,
            double_indirect: 0,
            ctime: 0,
            mtime: 0,
        }
    }

    pub const fn new(kind: NodeKind, now: u32) -> Self {
        Self {
            kind,
            flags: 0,
            reserved: 0,
            size: 0,
            direct: [0u32; DIRECT_BLOCKS],
            indirect: 0,
            double_indirect: 0,
            ctime: now,
            mtime: now,
        }
    }

    pub fn encode_into(&self, out: &mut [u8]) {
        debug_assert!(out.len() >= INODE_SIZE);
        out[0..INODE_SIZE].fill(0);
        out[0] = self.kind as u8;
        out[1] = self.flags;
        write_u16_le(out, 2, self.reserved);
        write_u32_le(out, 4, self.size);
        let mut i = 0;
        while i < DIRECT_BLOCKS {
            write_u32_le(out, 8 + i * 4, self.direct[i]);
            i += 1;
        }
        write_u32_le(out, 48, self.indirect);
        write_u32_le(out, 52, self.double_indirect);
        write_u32_le(out, 56, self.ctime);
        write_u32_le(out, 60, self.mtime);
    }

    pub fn decode_from(raw: &[u8]) -> Result<Self, FsError> {
        debug_assert!(raw.len() >= INODE_SIZE);
        let kind = NodeKind::from_u8(raw[0]).ok_or(FsError::CorruptInode)?;
        let mut direct = [0u32; DIRECT_BLOCKS];
        let mut i = 0;
        while i < DIRECT_BLOCKS {
            direct[i] = read_u32_le(raw, 8 + i * 4);
            i += 1;
        }
        Ok(Self {
            kind,
            flags: raw[1],
            reserved: read_u16_le(raw, 2),
            size: read_u32_le(raw, 4),
            direct,
            indirect: read_u32_le(raw, 48),
            double_indirect: read_u32_le(raw, 52),
            ctime: read_u32_le(raw, 56),
            mtime: read_u32_le(raw, 60),
        })
    }
}

/// Serialized 32-byte on-disk directory entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub inode: u32,
    pub name_len: u8,
    pub kind: NodeKind,
    pub reserved: u16,
    pub name: [u8; MAX_NAME_LEN],
}

impl DirEntry {
    pub const fn unused() -> Self {
        Self {
            inode: UNUSED_INODE,
            name_len: 0,
            kind: NodeKind::Free,
            reserved: 0,
            name: [0u8; MAX_NAME_LEN],
        }
    }

    pub fn new(inode: u32, kind: NodeKind, name_bytes: &[u8]) -> Result<Self, FsError> {
        if name_bytes.is_empty() {
            return Err(FsError::InvalidName);
        }
        if name_bytes.len() > MAX_NAME_LEN {
            return Err(FsError::NameTooLong);
        }
        let mut name = [0u8; MAX_NAME_LEN];
        name[..name_bytes.len()].copy_from_slice(name_bytes);
        Ok(Self {
            inode,
            name_len: name_bytes.len() as u8,
            kind,
            reserved: 0,
            name,
        })
    }

    #[inline]
    pub fn is_used(&self) -> bool {
        self.inode != UNUSED_INODE && self.name_len > 0 && self.kind != NodeKind::Free
    }

    #[inline]
    pub fn name_bytes(&self) -> &[u8] {
        let len = core::cmp::min(self.name_len as usize, MAX_NAME_LEN);
        &self.name[..len]
    }

    pub fn name_str(&self) -> Result<&str, FsError> {
        core::str::from_utf8(self.name_bytes()).map_err(|_| FsError::CorruptDirectory)
    }

    pub fn encode_into(&self, out: &mut [u8]) {
        debug_assert!(out.len() >= DIR_ENTRY_SIZE);
        out[0..DIR_ENTRY_SIZE].fill(0);
        write_u32_le(out, 0, self.inode);
        out[4] = self.name_len;
        out[5] = self.kind as u8;
        write_u16_le(out, 6, self.reserved);
        out[8..8 + MAX_NAME_LEN].copy_from_slice(&self.name);
    }

    pub fn decode_from(raw: &[u8]) -> Result<Self, FsError> {
        debug_assert!(raw.len() >= DIR_ENTRY_SIZE);
        let inode = read_u32_le(raw, 0);
        let name_len = raw[4];
        let kind_raw = raw[5];
        let reserved = read_u16_le(raw, 6);
        let mut name = [0u8; MAX_NAME_LEN];
        name.copy_from_slice(&raw[8..8 + MAX_NAME_LEN]);

        if inode == UNUSED_INODE || name_len == 0 {
            return Ok(Self::unused());
        }
        if name_len as usize > MAX_NAME_LEN {
            return Err(FsError::CorruptDirectory);
        }
        let kind = NodeKind::from_u8(kind_raw).ok_or(FsError::CorruptDirectory)?;
        if kind == NodeKind::Free {
            return Err(FsError::CorruptDirectory);
        }
        Ok(Self {
            inode,
            name_len,
            kind,
            reserved,
            name,
        })
    }
}

/// Public file/directory metadata returned by `stat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat {
    pub inode: u32,
    pub kind: NodeKind,
    pub flags: u8,
    pub size: u32,
    pub blocks: u32,
    pub ctime: u32,
    pub mtime: u32,
}

/// Aggregate capacity and utilization summary returned by `stats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FsStats {
    pub total_sectors: u32,
    pub data_sectors: u32,
    pub used_blocks: u32,
    pub free_blocks: u32,
    pub total_inodes: u32,
    pub used_inodes: u32,
    pub free_inodes: u32,
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
}

/// Consistency check report produced by `NaviFs::fsck`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FsckReport {
    pub superblock_ok: bool,
    pub live_inodes: u32,
    pub live_files: u32,
    pub live_dirs: u32,
    pub claimed_blocks: u32,
    pub duplicate_blocks: u32,
    pub out_of_range_blocks: u32,
    pub leaked_blocks: u32,
    pub unmarked_blocks: u32,
    pub leaked_inodes: u32,
    pub unmarked_inodes: u32,
    pub orphan_inodes: u32,
    pub invalid_dir_entries: u32,
    pub dir_link_errors: u32,
    pub cycle_errors: u32,
}

impl FsckReport {
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.superblock_ok
            && self.duplicate_blocks == 0
            && self.out_of_range_blocks == 0
            && self.leaked_blocks == 0
            && self.unmarked_blocks == 0
            && self.leaked_inodes == 0
            && self.unmarked_inodes == 0
            && self.orphan_inodes == 0
            && self.invalid_dir_entries == 0
            && self.dir_link_errors == 0
            && self.cycle_errors == 0
    }
}
