//! Strict RV32IM ELF32 PIE (`ET_DYN`) loader reading directly from `navi-fs`.

use crate::block;
use core::cell::UnsafeCell;
use core::ptr::{read_volatile, write_volatile};
use navi_fs::{FsError, NodeKind};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFDATA2LSB: u8 = 1;
const ET_DYN: u16 = 3;
const EM_RISCV: u16 = 243;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;

const DT_NULL: i32 = 0;
const DT_RELA: i32 = 7;
const DT_RELASZ: i32 = 8;
const DT_RELAENT: i32 = 9;
const DT_REL: i32 = 17;

const R_RISCV_RELATIVE: u32 = 3;

const MAX_PHDRS: usize = 16;
const ELF_HDR_SIZE: usize = 52;
const PHDR_MIN_SIZE: usize = 32;
const CHUNK_SIZE: usize = 512;

#[derive(Clone, Copy, Debug)]
pub struct LoadedImage {
    pub entry_addr: usize,
    pub mem_base: usize,
    pub mem_size: usize,
}

#[derive(Clone, Copy, Debug)]
pub enum LoadError {
    Fs(FsError),
    IsDirectory,
    BadMagic,
    BadClassOrEndian,
    NotPieElf,
    BadArch,
    BadHeader,
    TooManyPhdrs,
    SegmentOverflow,
    SlotTooSmall,
    BadDynamic,
    UnsupportedReloc,
    BadEntry,
}

impl LoadError {
    pub fn as_str(self) -> &'static str {
        match self {
            LoadError::Fs(e) => block::fs_err_str(e),
            LoadError::IsDirectory => "path is a directory",
            LoadError::BadMagic => "invalid ELF magic",
            LoadError::BadClassOrEndian => "expected ELF32 little-endian",
            LoadError::NotPieElf => "expected ET_DYN PIE executable",
            LoadError::BadArch => "expected EM_RISCV (243)",
            LoadError::BadHeader => "corrupt ELF header",
            LoadError::TooManyPhdrs => "too many program headers",
            LoadError::SegmentOverflow => "ELF segment bounds overflow",
            LoadError::SlotTooSmall => "ELF image exceeds app slot limit",
            LoadError::BadDynamic => "invalid PT_DYNAMIC / RELA table",
            LoadError::UnsupportedReloc => "unsupported ELF relocation type",
            LoadError::BadEntry => "invalid or unaligned ELF entry point",
        }
    }

    pub fn to_errno(self) -> i32 {
        match self {
            LoadError::Fs(e) => block::errno_from_fs(e),
            LoadError::IsDirectory => navi_abi::ERR_ISDIR,
            LoadError::SlotTooSmall => navi_abi::ERR_NOMEM,
            _ => navi_abi::ERR_INVAL,
        }
    }
}

struct LoaderScratch {
    hdr: [u8; ELF_HDR_SIZE],
    phdrs: [u8; MAX_PHDRS * 32],
    chunk: [u8; CHUNK_SIZE],
}

struct ScratchCell(UnsafeCell<LoaderScratch>);
unsafe impl Sync for ScratchCell {}

static SCRATCH: ScratchCell = ScratchCell(UnsafeCell::new(LoaderScratch {
    hdr: [0u8; ELF_HDR_SIZE],
    phdrs: [0u8; MAX_PHDRS * 32],
    chunk: [0u8; CHUNK_SIZE],
}));

#[inline]
fn u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_exact_at(ino: u32, offset: u32, dst: &mut [u8]) -> Result<(), LoadError> {
    let mut done = 0usize;
    while done < dst.len() {
        let off = offset
            .checked_add(done as u32)
            .ok_or(LoadError::SegmentOverflow)?;
        let n = block::with_fs(|fs| fs.read_at_inode(ino, off, &mut dst[done..]))
            .map_err(LoadError::Fs)?;
        if n == 0 {
            return Err(LoadError::BadHeader);
        }
        done += n;
    }
    Ok(())
}

fn zero_mem(addr: usize, len: usize) {
    let mut i = 0usize;
    if (addr & 3) == 0 {
        while i + 4 <= len {
            unsafe {
                write_volatile((addr + i) as *mut u32, 0);
            }
            i += 4;
        }
    }
    while i < len {
        unsafe {
            write_volatile((addr + i) as *mut u8, 0);
        }
        i += 1;
    }
}

fn copy_to_mem(addr: usize, src: &[u8]) {
    let mut i = 0usize;
    if (addr & 3) == 0 && ((src.as_ptr() as usize) & 3) == 0 {
        while i + 4 <= src.len() {
            let w = u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
            unsafe {
                write_volatile((addr + i) as *mut u32, w);
            }
            i += 4;
        }
    }
    while i < src.len() {
        unsafe {
            write_volatile((addr + i) as *mut u8, src[i]);
        }
        i += 1;
    }
}

/// Load a PIE ELF32 binary from `abs_path` in `navi-fs` into `slot_base[..mem_limit]`.
pub fn load_elf(abs_path: &str, slot_base: usize, mem_limit: usize) -> Result<LoadedImage, LoadError> {
    let (ino, file_size) = block::with_fs(|fs| {
        let st = fs.stat(abs_path)?;
        Ok((st.inode, st.size, st.kind))
    })
    .map_err(LoadError::Fs)
    .and_then(|(ino, size, kind)| {
        if kind != NodeKind::File {
            Err(LoadError::IsDirectory)
        } else {
            Ok((ino, size))
        }
    })?;

    if (file_size as usize) < ELF_HDR_SIZE {
        return Err(LoadError::BadHeader);
    }

    let scratch = unsafe { &mut *SCRATCH.0.get() };
    read_exact_at(ino, 0, &mut scratch.hdr)?;

    let hdr = &scratch.hdr;
    if hdr[0..4] != ELF_MAGIC {
        return Err(LoadError::BadMagic);
    }
    if hdr[4] != ELFCLASS32 || hdr[5] != ELFDATA2LSB {
        return Err(LoadError::BadClassOrEndian);
    }
    if u16_le(hdr, 16) != ET_DYN {
        return Err(LoadError::NotPieElf);
    }
    if u16_le(hdr, 18) != EM_RISCV {
        return Err(LoadError::BadArch);
    }

    let e_entry = u32_le(hdr, 24) as usize;
    let e_phoff = u32_le(hdr, 28);
    let e_phentsize = u16_le(hdr, 42) as usize;
    let e_phnum = u16_le(hdr, 44) as usize;

    if e_phnum == 0 || e_phentsize < PHDR_MIN_SIZE {
        return Err(LoadError::BadHeader);
    }
    if e_phnum > MAX_PHDRS {
        return Err(LoadError::TooManyPhdrs);
    }

    let ph_table_bytes = e_phentsize
        .checked_mul(e_phnum)
        .ok_or(LoadError::BadHeader)?;
    let ph_end = e_phoff
        .checked_add(ph_table_bytes as u32)
        .ok_or(LoadError::BadHeader)?;
    if ph_end > file_size {
        return Err(LoadError::BadHeader);
    }

    // Read program headers (supporting standard 32-byte entries; read entry-by-entry if wider).
    for i in 0..e_phnum {
        let src_off = e_phoff
            .checked_add((i * e_phentsize) as u32)
            .ok_or(LoadError::BadHeader)?;
        read_exact_at(ino, src_off, &mut scratch.phdrs[i * 32..(i + 1) * 32])?;
    }

    // Pass 1: validate PT_LOAD segments and compute total memory footprint.
    let mut mem_size: usize = 0;
    let mut load_count: usize = 0;
    let mut dyn_vaddr: Option<(usize, usize)> = None;

    for i in 0..e_phnum {
        let p = &scratch.phdrs[i * 32..(i + 1) * 32];
        let p_type = u32_le(p, 0);
        let p_offset = u32_le(p, 4);
        let p_vaddr = u32_le(p, 8) as usize;
        let p_filesz = u32_le(p, 16) as usize;
        let p_memsz = u32_le(p, 20) as usize;

        if p_type == PT_LOAD {
            if p_memsz < p_filesz {
                return Err(LoadError::SegmentOverflow);
            }
            let file_end = p_offset
                .checked_add(p_filesz as u32)
                .ok_or(LoadError::SegmentOverflow)?;
            if file_end > file_size {
                return Err(LoadError::SegmentOverflow);
            }
            let seg_end = p_vaddr
                .checked_add(p_memsz)
                .ok_or(LoadError::SegmentOverflow)?;
            if seg_end > mem_limit {
                return Err(LoadError::SlotTooSmall);
            }
            if seg_end > mem_size {
                mem_size = seg_end;
            }
            load_count += 1;
        } else if p_type == PT_DYNAMIC {
            let dyn_end = p_vaddr
                .checked_add(p_memsz)
                .ok_or(LoadError::BadDynamic)?;
            if dyn_end > mem_limit || (p_vaddr & 3) != 0 {
                return Err(LoadError::BadDynamic);
            }
            dyn_vaddr = Some((p_vaddr, p_memsz));
        }
    }

    if load_count == 0 || mem_size == 0 {
        return Err(LoadError::BadHeader);
    }

    // Zero entire image span (covers `.bss` and any gaps between segments).
    zero_mem(slot_base, mem_size);

    // Pass 2: stream PT_LOAD file contents directly into the slot.
    for i in 0..e_phnum {
        let p = &scratch.phdrs[i * 32..(i + 1) * 32];
        let p_type = u32_le(p, 0);
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = u32_le(p, 4);
        let p_vaddr = u32_le(p, 8) as usize;
        let p_filesz = u32_le(p, 16) as usize;

        let mut copied = 0usize;
        while copied < p_filesz {
            let take = (p_filesz - copied).min(CHUNK_SIZE);
            let off = p_offset
                .checked_add(copied as u32)
                .ok_or(LoadError::SegmentOverflow)?;
            read_exact_at(ino, off, &mut scratch.chunk[..take])?;
            copy_to_mem(slot_base + p_vaddr + copied, &scratch.chunk[..take]);
            copied += take;
        }
    }

    // Pass 3: parse PT_DYNAMIC and apply R_RISCV_RELATIVE relocations (OVERWRITE rule).
    if let Some((dvaddr, dsize)) = dyn_vaddr {
        if dvaddr
            .checked_add(dsize)
            .map(|end| end <= mem_size)
            .unwrap_or(false)
        {
            let mut rela_vaddr: Option<usize> = None;
            let mut rela_sz: usize = 0;
            let mut rela_ent: usize = 12;

            let mut off = 0usize;
            while off + 8 <= dsize {
                let d_tag = unsafe { read_volatile((slot_base + dvaddr + off) as *const i32) };
                let d_val = unsafe { read_volatile((slot_base + dvaddr + off + 4) as *const u32) };
                match d_tag {
                    DT_NULL => break,
                    DT_RELA => rela_vaddr = Some(d_val as usize),
                    DT_RELASZ => rela_sz = d_val as usize,
                    DT_RELAENT => rela_ent = d_val as usize,
                    DT_REL => return Err(LoadError::BadDynamic),
                    _ => {}
                }
                off += 8;
            }

            if let Some(rvaddr) = rela_vaddr {
                if rela_sz > 0 {
                    if rela_ent < 12 || (rela_sz % rela_ent) != 0 {
                        return Err(LoadError::BadDynamic);
                    }
                    let rela_end = rvaddr
                        .checked_add(rela_sz)
                        .ok_or(LoadError::BadDynamic)?;
                    if rela_end > mem_size || (rvaddr & 3) != 0 {
                        return Err(LoadError::BadDynamic);
                    }

                    let mut roff = 0usize;
                    while roff < rela_sz {
                        let ent_addr = slot_base + rvaddr + roff;
                        let r_offset = unsafe { read_volatile(ent_addr as *const u32) } as usize;
                        let r_info = unsafe { read_volatile((ent_addr + 4) as *const u32) };
                        let r_addend = unsafe { read_volatile((ent_addr + 8) as *const i32) };
                        let r_type = r_info & 0xFF;

                        if r_type != R_RISCV_RELATIVE {
                            return Err(LoadError::UnsupportedReloc);
                        }
                        if (r_offset & 3) != 0
                            || r_offset
                                .checked_add(4)
                                .map(|e| e > mem_size)
                                .unwrap_or(true)
                        {
                            return Err(LoadError::SegmentOverflow);
                        }

                        // OVERWRITE (never +=): app.ld emits zeroed placeholder words.
                        let relocated = (slot_base as u32).wrapping_add(r_addend as u32);
                        unsafe {
                            write_volatile((slot_base + r_offset) as *mut u32, relocated);
                        }
                        roff += rela_ent;
                    }
                }
            }
        } else {
            return Err(LoadError::BadDynamic);
        }
    }

    if e_entry >= mem_size || (e_entry & 3) != 0 {
        return Err(LoadError::BadEntry);
    }

    Ok(LoadedImage {
        entry_addr: slot_base + e_entry,
        mem_base: slot_base,
        mem_size,
    })
}
