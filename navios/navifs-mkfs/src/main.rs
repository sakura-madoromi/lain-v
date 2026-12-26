//! `navifs-mkfs` — Host disk image builder and inspector for `NAVIFS01`.
//!
//! Subcommands:
//!   navifs-mkfs format <img_path> [--size-kb <N>]
//!   navifs-mkfs pack   <img_path> [--size-kb <N>] --root <host_dir>
//!   navifs-mkfs ls     <img_path> [path]
//!   navifs-mkfs cat    <img_path> <path>
//!   navifs-mkfs fsck   <img_path>

use navi_fs::{FileBlockDevice, FsckReport, NaviFs, NodeKind, SECTOR_SIZE};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

const DEFAULT_SIZE_KB: u32 = 2048;

fn usage() -> &'static str {
    "Usage:
  navifs-mkfs format <img_path> [--size-kb <N>]
  navifs-mkfs pack   <img_path> [--size-kb <N>] --root <host_dir>
  navifs-mkfs ls     <img_path> [path]
  navifs-mkfs cat    <img_path> <path>
  navifs-mkfs fsck   <img_path>"
}

fn size_kb_to_sectors(size_kb: u32) -> Result<u32, String> {
    if size_kb < 64 {
        return Err(format!("--size-kb must be >= 64 (got {})", size_kb));
    }
    let bytes = (size_kb as u64)
        .checked_mul(1024)
        .ok_or_else(|| "image size overflow".to_string())?;
    let sectors = bytes / (SECTOR_SIZE as u64);
    u32::try_from(sectors).map_err(|_| "sector count overflow".to_string())
}

fn parse_size_kb(args: &[String], idx: &mut usize) -> Result<u32, String> {
    *idx += 1;
    let val = args
        .get(*idx)
        .ok_or_else(|| "missing value after --size-kb".to_string())?;
    val.parse::<u32>()
        .map_err(|_| format!("invalid --size-kb value: '{}'", val))
}

fn import_dir_recursive(
    fs_img: &mut NaviFs<FileBlockDevice>,
    host_dir: &Path,
    guest_dir: &str,
    files_imported: &mut u32,
    dirs_imported: &mut u32,
    bytes_imported: &mut u64,
) -> Result<(), String> {
    let mut entries: Vec<_> = fs::read_dir(host_dir)
        .map_err(|e| format!("failed to read '{}': {}", host_dir.display(), e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("directory iteration error in '{}': {}", host_dir.display(), e))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name_os = entry.file_name();
        let name = name_os
            .to_str()
            .ok_or_else(|| format!("non-UTF8 filename in '{}'", host_dir.display()))?;
        let guest_path = if guest_dir == "/" {
            format!("/{}", name)
        } else {
            format!("{}/{}", guest_dir, name)
        };
        let meta = fs::metadata(entry.path())
            .map_err(|e| format!("stat failed on '{}': {}", entry.path().display(), e))?;

        if meta.is_dir() {
            fs_img
                .mkdir(&guest_path)
                .map_err(|e| format!("mkdir '{}' failed: {}", guest_path, e))?;
            *dirs_imported += 1;
            import_dir_recursive(
                fs_img,
                &entry.path(),
                &guest_path,
                files_imported,
                dirs_imported,
                bytes_imported,
            )?;
        } else if meta.is_file() {
            let data = fs::read(entry.path())
                .map_err(|e| format!("read failed on '{}': {}", entry.path().display(), e))?;
            fs_img
                .write_file(&guest_path, &data)
                .map_err(|e| format!("write '{}' failed: {}", guest_path, e))?;
            *files_imported += 1;
            *bytes_imported += data.len() as u64;
        }
    }
    Ok(())
}

fn print_fsck_report(report: &FsckReport) {
    println!(
        "fsck: {} (live={} files={} dirs={} claimed_blocks={} dup={} oor={} leaked_blk={} unmarked_blk={} leaked_ino={} unmarked_ino={} orphan={} bad_dir={} link_err={} cycles={})",
        if report.is_clean() { "CLEAN" } else { "ERRORS" },
        report.live_inodes,
        report.live_files,
        report.live_dirs,
        report.claimed_blocks,
        report.duplicate_blocks,
        report.out_of_range_blocks,
        report.leaked_blocks,
        report.unmarked_blocks,
        report.leaked_inodes,
        report.unmarked_inodes,
        report.orphan_inodes,
        report.invalid_dir_entries,
        report.dir_link_errors,
        report.cycle_errors,
    );
}

fn cmd_format(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(usage().to_string());
    }
    let img_path = &args[0];
    let mut size_kb = DEFAULT_SIZE_KB;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size-kb" => size_kb = parse_size_kb(args, &mut i)?,
            other => return Err(format!("unknown argument: '{}'", other)),
        }
        i += 1;
    }
    let sectors = size_kb_to_sectors(size_kb)?;
    let dev = FileBlockDevice::create(img_path, sectors)
        .map_err(|e| format!("create '{}' failed: {}", img_path, e))?;
    let mut fs_img = NaviFs::format(dev).map_err(|e| format!("format failed: {}", e))?;
    fs_img.flush().map_err(|e| format!("flush failed: {}", e))?;
    let stats = fs_img.stats().map_err(|e| format!("stats failed: {}", e))?;
    println!(
        "formatted {} ({} KiB, {} sectors, {} data blocks, {} inodes)",
        img_path, size_kb, stats.total_sectors, stats.data_sectors, stats.total_inodes
    );
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(usage().to_string());
    }
    let img_path = &args[0];
    let mut size_kb = DEFAULT_SIZE_KB;
    let mut root_dir: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--size-kb" => size_kb = parse_size_kb(args, &mut i)?,
            "--root" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| "missing value after --root".to_string())?;
                root_dir = Some(v.clone());
            }
            other => return Err(format!("unknown argument: '{}'", other)),
        }
        i += 1;
    }
    let root = root_dir.ok_or_else(|| "pack requires --root <host_dir>".to_string())?;
    let root_path = Path::new(&root);
    if !root_path.is_dir() {
        return Err(format!("--root '{}' is not a directory", root));
    }

    let sectors = size_kb_to_sectors(size_kb)?;
    let dev = FileBlockDevice::create(img_path, sectors)
        .map_err(|e| format!("create '{}' failed: {}", img_path, e))?;
    let mut fs_img = NaviFs::format(dev).map_err(|e| format!("format failed: {}", e))?;

    let mut files = 0u32;
    let mut dirs = 0u32;
    let mut bytes = 0u64;
    import_dir_recursive(&mut fs_img, root_path, "/", &mut files, &mut dirs, &mut bytes)?;
    fs_img.flush().map_err(|e| format!("flush failed: {}", e))?;

    let stats = fs_img.stats().map_err(|e| format!("stats failed: {}", e))?;
    let report = fs_img.fsck().map_err(|e| format!("fsck failed: {}", e))?;
    println!(
        "packed {} from {} ({} files, {} dirs, {} bytes; used {}/{} blocks, {}/{} inodes)",
        img_path,
        root,
        files,
        dirs,
        bytes,
        stats.used_blocks,
        stats.data_sectors,
        stats.used_inodes,
        stats.total_inodes
    );
    print_fsck_report(&report);
    if !report.is_clean() {
        return Err("packed image failed fsck".to_string());
    }
    Ok(())
}

fn cmd_ls(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.len() > 2 {
        return Err(usage().to_string());
    }
    let img_path = &args[0];
    let guest_path = args.get(1).map(|s| s.as_str()).unwrap_or("/");
    let dev = FileBlockDevice::open(img_path, true)
        .map_err(|e| format!("open '{}' failed: {}", img_path, e))?;
    let mut fs_img = NaviFs::mount(dev).map_err(|e| format!("mount failed: {}", e))?;
    let st = fs_img
        .stat(guest_path)
        .map_err(|e| format!("stat '{}' failed: {}", guest_path, e))?;
    if st.kind == NodeKind::File {
        println!("f {:>8}  {}", st.size, guest_path);
        return Ok(());
    }
    let mut items = Vec::new();
    fs_img
        .read_dir(guest_path, |entry| {
            if let Ok(name) = entry.name_str() {
                items.push((entry.inode, entry.kind, name.to_string()));
            }
            true
        })
        .map_err(|e| format!("read_dir '{}' failed: {}", guest_path, e))?;

    for (ino, kind, name) in items {
        let size = fs_img.stat_inode(ino).map(|s| s.size).unwrap_or(0);
        let tag = match kind {
            NodeKind::Dir => "d",
            NodeKind::File => "f",
            NodeKind::Free => "?",
        };
        println!("{} {:>8}  {}", tag, size, name);
    }
    Ok(())
}

fn cmd_cat(args: &[String]) -> Result<(), String> {
    if args.len() != 2 {
        return Err(usage().to_string());
    }
    let img_path = &args[0];
    let guest_path = &args[1];
    let dev = FileBlockDevice::open(img_path, true)
        .map_err(|e| format!("open '{}' failed: {}", img_path, e))?;
    let mut fs_img = NaviFs::mount(dev).map_err(|e| format!("mount failed: {}", e))?;
    let data = fs_img
        .read_file_vec(guest_path)
        .map_err(|e| format!("read '{}' failed: {}", guest_path, e))?;
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(&data)
        .map_err(|e| format!("stdout write failed: {}", e))?;
    lock.flush()
        .map_err(|e| format!("stdout flush failed: {}", e))?;
    Ok(())
}

fn cmd_fsck(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err(usage().to_string());
    }
    let img_path = &args[0];
    let dev = FileBlockDevice::open(img_path, true)
        .map_err(|e| format!("open '{}' failed: {}", img_path, e))?;
    let mut fs_img = NaviFs::mount(dev).map_err(|e| format!("mount failed: {}", e))?;
    let report = fs_img.fsck().map_err(|e| format!("fsck failed: {}", e))?;
    print_fsck_report(&report);
    if report.is_clean() {
        Ok(())
    } else {
        Err("filesystem check reported errors".to_string())
    }
}

fn run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(usage().to_string());
    }
    match args[0].as_str() {
        "format" => cmd_format(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "ls" => cmd_ls(&args[1..]),
        "cat" => cmd_cat(&args[1..]),
        "fsck" => cmd_fsck(&args[1..]),
        "-h" | "--help" | "help" => {
            println!("{}", usage());
            Ok(())
        }
        other => Err(format!("unknown subcommand '{}'\n\n{}", other, usage())),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {}", msg);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn pack_ls_cat_fsck_roundtrip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("navifs_mkfs_test_{}_{}", std::process::id(), nanos));
        let root = base.join("root");
        let img = base.join("disk.img");
        fs::create_dir_all(root.join("www")).unwrap();
        fs::create_dir_all(root.join("bin")).unwrap();
        fs::write(root.join("www/index.html"), b"<h1>Hello NAVI</h1>\n").unwrap();
        let big: Vec<u8> = (0..150_000usize).map(|i| (i % 251) as u8).collect();
        fs::write(root.join("bin/httpd.elf"), &big).unwrap();

        run(&[
            "pack".into(),
            img.to_string_lossy().into(),
            "--size-kb".into(),
            "2048".into(),
            "--root".into(),
            root.to_string_lossy().into(),
        ])
        .expect("pack");

        run(&["ls".into(), img.to_string_lossy().into(), "/".into()]).expect("ls /");
        run(&["ls".into(), img.to_string_lossy().into(), "/www".into()]).expect("ls /www");
        run(&["fsck".into(), img.to_string_lossy().into()]).expect("fsck");

        let dev = FileBlockDevice::open(&img, true).unwrap();
        let mut fs_img = NaviFs::mount(dev).unwrap();
        assert_eq!(fs_img.read_file_vec("/www/index.html").unwrap(), b"<h1>Hello NAVI</h1>\n");
        assert_eq!(fs_img.read_file_vec("/bin/httpd.elf").unwrap(), big);

        let _ = fs::remove_dir_all(&base);
    }
}
