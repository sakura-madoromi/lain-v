use navi_fs::{
    resolve_path_to_buf, BlockDevice, DirEntry, FileBlockDevice, FsError, MemBlockDevice, NaviFs,
    NodeKind, VecBlockDevice, DEFAULT_IMAGE_SECTORS, SECTOR_SIZE,
};
use std::time::{SystemTime, UNIX_EPOCH};

fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 5)) as u8))
        .collect()
}

fn temp_image_path(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("navi_fs_test_{}_{}_{}.img", name, std::process::id(), nanos))
}

#[test]
fn format_mount_and_empty_stats() {
    let dev = VecBlockDevice::new_zeroed(DEFAULT_IMAGE_SECTORS);
    let mut fs = NaviFs::format(dev).expect("format 2 MiB image");
    let stats = fs.stats().unwrap();
    assert_eq!(stats.total_sectors, DEFAULT_IMAGE_SECTORS);
    assert_eq!(stats.used_inodes, 1); // root
    assert_eq!(stats.used_blocks, 1); // root dir data sector (. and ..)
    assert!(stats.free_blocks > 4000);
    let report = fs.fsck().unwrap();
    assert!(report.is_clean(), "unexpected fsck report: {:?}", report);

    let dev = fs.into_device();
    let mut fs2 = NaviFs::mount(dev).expect("remount");
    let root_stat = fs2.stat("/").unwrap();
    assert_eq!(root_stat.kind, NodeKind::Dir);
    assert_eq!(root_stat.inode, 0);
    assert!(fs2.fsck().unwrap().is_clean());
}

#[test]
fn zero_alloc_mem_device_and_min_image_size() {
    let mut storage = vec![0u8; 128 * SECTOR_SIZE]; // 64 KiB minimum
    {
        let dev = MemBlockDevice::new(&mut storage);
        let mut fs = NaviFs::format(dev).expect("format 64 KiB image");
        fs.write_file("/hello.txt", b"Wired online").unwrap();
        let mut buf = [0u8; 64];
        let n = fs.read_file("/hello.txt", &mut buf).unwrap();
        assert_eq!(&buf[..n], b"Wired online");
        assert!(fs.fsck().unwrap().is_clean());
    }
    let dev = MemBlockDevice::new_readonly(&mut storage);
    let mut fs = NaviFs::mount(dev).expect("remount readonly");
    let mut buf = [0u8; 64];
    let n = fs.read_file("/hello.txt", &mut buf).unwrap();
    assert_eq!(&buf[..n], b"Wired online");
    assert_eq!(fs.write_file("/hello.txt", b"fail"), Err(FsError::ReadOnly));
}

#[test]
fn large_file_single_and_double_indirect_and_reclaim() {
    // 2 MiB image: test file > 200 KiB crossing direct (5K), single-indirect (+64K), and double-indirect!
    let dev = VecBlockDevice::new_zeroed(DEFAULT_IMAGE_SECTORS);
    let mut fs = NaviFs::format(dev).unwrap();
    let base_stats = fs.stats().unwrap();

    let size = 210 * 1024 + 137; // 215,177 bytes (~421 sectors, well into double-indirect)
    let payload = pattern_bytes(size, 0x5A);
    fs.write_file("/big.elf", &payload).unwrap();

    let st = fs.stat("/big.elf").unwrap();
    assert_eq!(st.size as usize, size);
    assert!(st.blocks > 420); // includes indirect + L1 + L2 metadata sectors

    let read_back = fs.read_file_vec("/big.elf").unwrap();
    assert_eq!(read_back, payload);

    // Truncate back down into single-indirect range and check tail zeroing + reclamation.
    let mid_size = 40 * 1024 + 33;
    fs.truncate("/big.elf", mid_size as u32).unwrap();
    let mid_read = fs.read_file_vec("/big.elf").unwrap();
    assert_eq!(mid_read, &payload[..mid_size]);
    let mid_stats = fs.stats().unwrap();
    assert!(mid_stats.used_blocks < base_stats.used_blocks + 100);
    assert!(fs.fsck().unwrap().is_clean());

    // Extend file via write_at past EOF (creates sparse hole) and verify zeros in hole.
    let marker = b"SPARSE_MARKER_END";
    let hole_offset = 120 * 1024;
    fs.write_at("/big.elf", hole_offset, marker).unwrap();
    let mut hole_check = vec![0xAAu8; 32];
    fs.read_at("/big.elf", 80 * 1024, &mut hole_check).unwrap();
    assert!(hole_check.iter().all(|&b| b == 0));
    let mut marker_check = vec![0u8; marker.len()];
    fs.read_at("/big.elf", hole_offset, &mut marker_check).unwrap();
    assert_eq!(&marker_check[..], marker);
    assert!(fs.fsck().unwrap().is_clean());

    // Delete large file and confirm ALL data + indirect + L1/L2 sectors are reclaimed.
    fs.remove_file("/big.elf").unwrap();
    let after_stats = fs.stats().unwrap();
    assert_eq!(after_stats.used_blocks, base_stats.used_blocks);
    assert_eq!(after_stats.used_inodes, base_stats.used_inodes);
    assert!(fs.fsck().unwrap().is_clean());
}

#[test]
fn random_offset_reads_and_writes() {
    let dev = VecBlockDevice::new_zeroed(DEFAULT_IMAGE_SECTORS);
    let mut fs = NaviFs::format(dev).unwrap();

    let total = 100 * 1024usize;
    let mut expected = vec![0u8; total];
    fs.create_file("/rand.bin").unwrap();

    let mut lcg: u32 = 0x1234_5678;
    for step in 0..80u32 {
        lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
        let off = (lcg as usize) % (total - 2048);
        lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
        let len = 1 + ((lcg as usize) % 1500);
        let chunk = pattern_bytes(len, step as u8);
        fs.write_at("/rand.bin", off as u32, &chunk).unwrap();
        expected[off..off + len].copy_from_slice(&chunk);
    }

    // Ensure full length matches max written end.
    let actual = fs.read_file_vec("/rand.bin").unwrap();
    assert_eq!(actual, &expected[..actual.len()]);

    // Random sub-range reads across sector boundaries.
    for _ in 0..40 {
        lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
        let off = (lcg as usize) % (actual.len() - 600);
        let len = 1 + ((lcg as usize) % 600);
        let mut buf = vec![0u8; len];
        let n = fs.read_at("/rand.bin", off as u32, &mut buf).unwrap();
        assert_eq!(n, len);
        assert_eq!(&buf[..], &actual[off..off + len]);
    }

    assert!(fs.fsck().unwrap().is_clean());
}

#[test]
fn mkdir_nested_paths_dotdot_and_directory_growth() {
    let dev = VecBlockDevice::new_zeroed(DEFAULT_IMAGE_SECTORS);
    let mut fs = NaviFs::format(dev).unwrap();

    fs.mkdir_all("/www/assets/js").unwrap();
    fs.write_file("/www/index.html", b"<h1>NAVI OS</h1>").unwrap();
    fs.write_file("/www/assets/js/../app.css", b"body{}").unwrap();

    assert_eq!(resolve_path_to_buf("/www/assets", "../index.html").unwrap().as_str(), "/www/index.html");
    assert_eq!(resolve_path_to_buf("/www", "../../../../etc/motd").unwrap().as_str(), "/etc/motd");
    assert_eq!(resolve_path_to_buf("/a/b/c", "./../d//e/.").unwrap().as_str(), "/a/b/d/e");

    let css = fs.read_file_vec("/www/assets/app.css").unwrap();
    assert_eq!(css, b"body{}");
    let html = fs.read_file_vec("/www/assets/.././index.html").unwrap();
    assert_eq!(html, b"<h1>NAVI OS</h1>");

    // Create 40 files in one directory to force growth across 3 directory sectors (> 16 entries/sector).
    fs.mkdir("/many").unwrap();
    for i in 0..40 {
        let p = format!("/many/file_{:02}.txt", i);
        fs.write_file(&p, format!("entry {}", i).as_bytes()).unwrap();
    }
    let mut names = Vec::new();
    fs.read_dir("/many", |e| {
        names.push(e.name_str().unwrap().to_string());
        true
    })
    .unwrap();
    assert_eq!(names.len(), 40);

    // Slice & index helpers.
    let mut slice = [DirEntry::unused(); 8];
    let n = fs.read_dir_slice("/many", &mut slice).unwrap();
    assert_eq!(n, 8);
    let tenth = fs.read_dir_at("/many", 10).unwrap().unwrap();
    assert_eq!(tenth.name_str().unwrap(), "file_10.txt");
    assert!(fs.read_dir_at("/many", 40).unwrap().is_none());

    // Cannot remove non-empty directory.
    assert_eq!(fs.remove_dir("/many"), Err(FsError::DirectoryNotEmpty));

    // Delete every file and then remove directory cleanly.
    for i in 0..40 {
        fs.remove_file(&format!("/many/file_{:02}.txt", i)).unwrap();
    }
    fs.remove_dir("/many").unwrap();
    assert_eq!(fs.lookup("/many"), Err(FsError::NotFound));
    assert!(fs.fsck().unwrap().is_clean());
}

#[test]
fn persistence_across_file_remount() {
    let path = temp_image_path("persist");
    {
        let dev = FileBlockDevice::create(&path, DEFAULT_IMAGE_SECTORS).unwrap();
        let mut fs = NaviFs::format(dev).unwrap();
        fs.mkdir_all("/bin").unwrap();
        fs.mkdir_all("/etc").unwrap();
        fs.write_file("/etc/motd", b"Welcome to NAVI OS\n").unwrap();
        fs.write_file("/bin/httpd.elf", &pattern_bytes(95_000, 0x33)).unwrap();
        fs.flush().unwrap();
        assert!(fs.fsck().unwrap().is_clean());
    }
    {
        let dev = FileBlockDevice::open(&path, false).unwrap();
        let mut fs = NaviFs::mount(dev).unwrap();
        assert_eq!(fs.read_file_vec("/etc/motd").unwrap(), b"Welcome to NAVI OS\n");
        assert_eq!(fs.read_file_vec("/bin/httpd.elf").unwrap(), pattern_bytes(95_000, 0x33));
        assert!(fs.fsck().unwrap().is_clean());
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn fsck_detects_corruption() {
    // 1. Corrupt superblock checksum.
    let dev = VecBlockDevice::new_zeroed(256);
    let mut fs = NaviFs::format(dev).unwrap();
    fs.write_file("/a.txt", b"hello world").unwrap();
    let mut raw_dev = fs.into_device();
    let mut sb_sec = [0u8; SECTOR_SIZE];
    raw_dev.read_sector(0, &mut sb_sec).unwrap();
    sb_sec[12] ^= 0x01; // flip bit in total_sectors without updating checksum
    raw_dev.write_sector(0, &sb_sec).unwrap();
    assert_eq!(NaviFs::mount(raw_dev.clone()).err(), Some(FsError::CorruptSuperblock));

    // 2. Corrupt data bitmap (leaked block + unmarked block).
    let dev2 = VecBlockDevice::new_zeroed(256);
    let mut fs2 = NaviFs::format(dev2).unwrap();
    fs2.write_file("/a.txt", b"hello").unwrap();
    let dbm_lba = fs2.superblock().data_bitmap_lba;
    let mut dbm = [0u8; SECTOR_SIZE];
    fs2.device_mut().read_sector(dbm_lba, &mut dbm).unwrap();
    dbm[0] ^= 0b0000_0010; // clear one allocated block bit -> unmarked
    dbm[1] |= 0b0000_0001; // set an unallocated block bit -> leaked
    fs2.device_mut().write_sector(dbm_lba, &mut dbm).unwrap();
    let rep = fs2.fsck().unwrap();
    assert!(!rep.is_clean());
    assert_eq!(rep.unmarked_blocks, 1);
    assert_eq!(rep.leaked_blocks, 1);

    // 3. Duplicate block claim across two files.
    let dev3 = VecBlockDevice::new_zeroed(256);
    let mut fs3 = NaviFs::format(dev3).unwrap();
    fs3.write_file("/f1", b"one").unwrap();
    fs3.write_file("/f2", b"two").unwrap();
    let it_lba = fs3.superblock().inode_table_lba;
    let mut it = [0u8; SECTOR_SIZE];
    fs3.device_mut().read_sector(it_lba, &mut it).unwrap();
    // Inode 1 is /f1 (offset 64), inode 2 is /f2 (offset 128). Copy direct[0] (offset +8).
    let f1_b0 = [it[64 + 8], it[64 + 9], it[64 + 10], it[64 + 11]];
    it[128 + 8..128 + 12].copy_from_slice(&f1_b0);
    fs3.device_mut().write_sector(it_lba, &mut it).unwrap();
    let rep3 = fs3.fsck().unwrap();
    assert!(!rep3.is_clean());
    assert!(rep3.duplicate_blocks >= 1);
}

#[test]
fn validation_and_error_cases() {
    let dev = VecBlockDevice::new_zeroed(128);
    let mut fs = NaviFs::format(dev).unwrap();

    // Name > 24 bytes rejected.
    assert_eq!(fs.create_file("/this_filename_is_definitely_longer_than_24_bytes"), Err(FsError::NameTooLong));
    // Duplicate create rejected.
    fs.create_file("/dup").unwrap();
    assert_eq!(fs.create_file("/dup"), Err(FsError::AlreadyExists));
    // Directory vs file mismatch.
    fs.mkdir("/dir").unwrap();
    assert_eq!(fs.write_file("/dir", b"x"), Err(FsError::IsADirectory));
    assert_eq!(fs.remove_file("/dir"), Err(FsError::IsADirectory));
    assert_eq!(fs.remove_dir("/dup"), Err(FsError::NotADirectory));
    // BufferTooSmall.
    fs.write_file("/dup", b"0123456789").unwrap();
    let mut small = [0u8; 4];
    assert_eq!(fs.read_file("/dup", &mut small), Err(FsError::BufferTooSmall));
    // Disk full rollback leaves fsck clean and does not leak blocks or leave /toobig.
    let pre_stats = fs.stats().unwrap();
    let big = vec![0x77u8; 100 * 1024]; // larger than 64 KiB image
    assert_eq!(fs.write_file("/toobig", &big), Err(FsError::NoSpace));
    assert_eq!(fs.lookup("/toobig"), Err(FsError::NotFound));
    let post_stats = fs.stats().unwrap();
    assert_eq!(post_stats.used_blocks, pre_stats.used_blocks);
    assert_eq!(post_stats.used_inodes, pre_stats.used_inodes);
    assert!(fs.fsck().unwrap().is_clean());
}
