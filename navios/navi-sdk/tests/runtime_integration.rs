use std::cell::RefCell;
use std::collections::VecDeque;
use std::ptr;

use navi_abi::{
    AbiDirEntry, AbiNetStats, AbiProcInfo, AbiStat, AbiSysInfo, AppArgs, NaviApiTable, PollOutcome,
    PollStatus, APP_CMD_DROP, APP_CMD_INIT, APP_CMD_POLL, APP_FLAG_BACKGROUND, ERR_ABI_MISMATCH,
    ERR_AGAIN, ERR_EOF, ERR_INVAL, EVT_CHILD_EXIT, EVT_NET_RX, EVT_TIMER, EVT_UART_RX,
    FS_KIND_FILE, NAVI_ABI_VERSION,
};
use navi_sdk::__private::{AsyncAppRunner, SyncAppRunner};
use navi_sdk::future::{select2, Either};
use navi_sdk::{fs, net, println, process, stdin, sys, time};

#[derive(Default)]
struct MockKernel {
    stdout: Vec<u8>,
    stdin_q: VecDeque<u8>,
    stdin_eof: bool,
    now_ms: u64,
    pid: u32,
    exit_hints: Vec<i32>,
    killed: Vec<u32>,
    spawned: Vec<(String, String, bool)>,
    child_exit: Option<(u32, i32)>,
    fs_data: Vec<u8>,
    accept_ready: bool,
    tcp_rx: VecDeque<u8>,
    tcp_tx: Vec<u8>,
    tcp_tx_cap: usize,
    closed_handles: Vec<i32>,
    drop_count: u32,
}

thread_local! {
    static MOCK: RefCell<MockKernel> = RefCell::new(MockKernel::default());
}

fn reset_mock() {
    MOCK.with(|m| {
        let mut k = m.borrow_mut();
        *k = MockKernel {
            pid: 7,
            tcp_tx_cap: 1024,
            ..Default::default()
        };
    });
}

extern "C" fn mock_write_stdout(ptr: *const u8, len: usize) -> i32 {
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    MOCK.with(|m| m.borrow_mut().stdout.extend_from_slice(slice));
    len as i32
}

extern "C" fn mock_read_stdin(buf: *mut u8, cap: usize) -> i32 {
    MOCK.with(|m| {
        let mut k = m.borrow_mut();
        let mut n = 0;
        while n < cap {
            match k.stdin_q.pop_front() {
                Some(b) => {
                    unsafe { buf.add(n).write(b) };
                    n += 1;
                }
                None => break,
            }
        }
        if n > 0 {
            n as i32
        } else if k.stdin_eof {
            ERR_EOF
        } else {
            0
        }
    })
}

extern "C" fn mock_get_pid() -> u32 {
    MOCK.with(|m| m.borrow().pid)
}

extern "C" fn mock_spawn(
    path_ptr: *const u8,
    path_len: usize,
    args_ptr: *const u8,
    args_len: usize,
    background: u32,
) -> i32 {
    let path = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(path_ptr, path_len)).to_owned()
    };
    let args = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(args_ptr, args_len)).to_owned()
    };
    MOCK.with(|m| m.borrow_mut().spawned.push((path, args, background != 0)));
    42
}

extern "C" fn mock_kill(pid: u32) -> i32 {
    MOCK.with(|m| m.borrow_mut().killed.push(pid));
    0
}

extern "C" fn mock_exit_hint(code: i32) {
    MOCK.with(|m| m.borrow_mut().exit_hints.push(code));
}

extern "C" fn mock_try_wait(pid: u32, exit_code_out: *mut i32) -> i32 {
    MOCK.with(|m| match m.borrow().child_exit {
        Some((cpid, code)) if cpid == pid => {
            if !exit_code_out.is_null() {
                unsafe { exit_code_out.write(code) };
            }
            1
        }
        _ => 0,
    })
}

extern "C" fn mock_proc_info(index: u32, out: *mut AbiProcInfo) -> i32 {
    if index > 0 {
        return 0;
    }
    let mut info = AbiProcInfo::default();
    info.pid = 7;
    info.name[..4].copy_from_slice(b"test");
    info.name_len = 4;
    unsafe { out.write(info) };
    1
}

extern "C" fn mock_now_ms() -> u64 {
    MOCK.with(|m| m.borrow().now_ms)
}

extern "C" fn mock_fs_read(
    _p: *const u8,
    _pl: usize,
    offset: u32,
    buf: *mut u8,
    cap: usize,
) -> i32 {
    MOCK.with(|m| {
        let k = m.borrow();
        let off = offset as usize;
        if off >= k.fs_data.len() {
            return 0;
        }
        let n = (k.fs_data.len() - off).min(cap);
        unsafe { ptr::copy_nonoverlapping(k.fs_data.as_ptr().add(off), buf, n) };
        n as i32
    })
}

extern "C" fn mock_fs_write(
    _p: *const u8,
    _pl: usize,
    offset: u32,
    data: *const u8,
    len: usize,
    flags: u32,
) -> i32 {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    MOCK.with(|m| {
        let mut k = m.borrow_mut();
        if (flags & navi_abi::WRITE_TRUNCATE) != 0 {
            k.fs_data.clear();
        }
        if (flags & navi_abi::WRITE_APPEND) != 0 {
            k.fs_data.extend_from_slice(bytes);
        } else {
            let off = offset as usize;
            if k.fs_data.len() < off + len {
                k.fs_data.resize(off + len, 0);
            }
            k.fs_data[off..off + len].copy_from_slice(bytes);
        }
    });
    len as i32
}

extern "C" fn mock_fs_stat(_p: *const u8, _pl: usize, out: *mut AbiStat) -> i32 {
    let len = MOCK.with(|m| m.borrow().fs_data.len() as u32);
    unsafe {
        out.write(AbiStat {
            inode: 3,
            size: len,
            kind: FS_KIND_FILE,
            flags: 0,
            _pad: 0,
            ctime: 1,
            mtime: 2,
        });
    }
    0
}

extern "C" fn mock_fs_mkdir(_p: *const u8, _pl: usize) -> i32 {
    0
}

extern "C" fn mock_fs_remove(_p: *const u8, _pl: usize) -> i32 {
    MOCK.with(|m| m.borrow_mut().fs_data.clear());
    0
}

extern "C" fn mock_fs_readdir(_p: *const u8, _pl: usize, index: u32, out: *mut AbiDirEntry) -> i32 {
    if index > 0 {
        return 0;
    }
    let mut e = AbiDirEntry::default();
    e.inode = 3;
    e.kind = FS_KIND_FILE;
    e.name[..5].copy_from_slice(b"a.txt");
    e.name_len = 5;
    unsafe { out.write(e) };
    1
}

extern "C" fn mock_net_rx_frame(_buf: *mut u8, _cap: usize) -> i32 {
    ERR_AGAIN
}

extern "C" fn mock_net_tx_frame(_data: *const u8, len: usize) -> i32 {
    len as i32
}

extern "C" fn mock_net_tcp_listen(_port: u16) -> i32 {
    10
}

extern "C" fn mock_net_tcp_accept(_listener: i32) -> i32 {
    MOCK.with(|m| {
        if m.borrow().accept_ready {
            20
        } else {
            ERR_AGAIN
        }
    })
}

extern "C" fn mock_net_tcp_recv(_conn: i32, buf: *mut u8, cap: usize) -> i32 {
    MOCK.with(|m| {
        let mut k = m.borrow_mut();
        let mut n = 0;
        while n < cap {
            match k.tcp_rx.pop_front() {
                Some(b) => {
                    unsafe { buf.add(n).write(b) };
                    n += 1;
                }
                None => break,
            }
        }
        if n > 0 {
            n as i32
        } else {
            ERR_AGAIN
        }
    })
}

extern "C" fn mock_net_tcp_send(_conn: i32, data: *const u8, len: usize) -> i32 {
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    MOCK.with(|m| {
        let mut k = m.borrow_mut();
        if k.tcp_tx_cap == 0 {
            return ERR_AGAIN;
        }
        let n = len.min(k.tcp_tx_cap);
        k.tcp_tx.extend_from_slice(&slice[..n]);
        k.tcp_tx_cap -= n;
        n as i32
    })
}

extern "C" fn mock_net_tcp_close(handle: i32) -> i32 {
    MOCK.with(|m| m.borrow_mut().closed_handles.push(handle));
    0
}

extern "C" fn mock_net_stats(out: *mut AbiNetStats) -> i32 {
    unsafe {
        out.write(AbiNetStats {
            link_up: 1,
            rx_packets: 9,
            tx_packets: 4,
            ..Default::default()
        });
    }
    0
}

extern "C" fn mock_sys_info(out: *mut AbiSysInfo) -> i32 {
    unsafe {
        out.write(AbiSysInfo {
            uptime_ms: 1234,
            ram_total_bytes: 2 * 1024 * 1024,
            ram_used_bytes: 65536,
            ..Default::default()
        });
    }
    0
}

fn mock_api() -> NaviApiTable {
    NaviApiTable {
        abi_version: NAVI_ABI_VERSION,
        struct_size: NaviApiTable::STRUCT_SIZE,
        write_stdout: mock_write_stdout,
        read_stdin: mock_read_stdin,
        get_pid: mock_get_pid,
        spawn: mock_spawn,
        kill: mock_kill,
        exit_hint: mock_exit_hint,
        try_wait: mock_try_wait,
        proc_info: mock_proc_info,
        now_ms: mock_now_ms,
        fs_read: mock_fs_read,
        fs_write: mock_fs_write,
        fs_stat: mock_fs_stat,
        fs_mkdir: mock_fs_mkdir,
        fs_remove: mock_fs_remove,
        fs_readdir: mock_fs_readdir,
        net_rx_frame: mock_net_rx_frame,
        net_tx_frame: mock_net_tx_frame,
        net_tcp_listen: mock_net_tcp_listen,
        net_tcp_accept: mock_net_tcp_accept,
        net_tcp_recv: mock_net_tcp_recv,
        net_tcp_send: mock_net_tcp_send,
        net_tcp_close: mock_net_tcp_close,
        net_stats: mock_net_stats,
        sys_info: mock_sys_info,
    }
}

fn make_args(args: &str, cwd: &str, flags: u32) -> AppArgs {
    AppArgs {
        struct_size: AppArgs::STRUCT_SIZE,
        pid: 7,
        ppid: 1,
        stdout_fd: 0,
        stdin_fd: 0,
        flags,
        args_ptr: args.as_ptr(),
        args_len: args.len(),
        cwd_ptr: cwd.as_ptr(),
        cwd_len: cwd.len(),
    }
}

// Single sequential test because navi-sdk stores process-global state in .bss (one app per ELF).
#[test]
fn sdk_runtime_abi_async_and_sync_end_to_end() {
    reset_mock();
    let runner = AsyncAppRunner::<4096>::new();
    let mut bad_api = mock_api();
    bad_api.abi_version = 999;
    let mut out = PollOutcome::ready();

    // 1. ABI mismatch and null API pointer rejected cleanly.
    unsafe {
        assert_eq!(
            runner.dispatch(APP_CMD_INIT, &bad_api as *const _ as usize, 0, &mut out, || async {
                0
            }),
            ERR_ABI_MISMATCH
        );
        assert_eq!(
            runner.dispatch(APP_CMD_INIT, 0, 0, &mut out, || async { 0 }),
            ERR_INVAL
        );
        let mut short_api = mock_api();
        short_api.struct_size = NaviApiTable::STRUCT_SIZE - 4;
        assert_eq!(
            runner.dispatch(
                APP_CMD_INIT,
                &short_api as *const _ as usize,
                0,
                &mut out,
                || async { 0 }
            ),
            ERR_ABI_MISMATCH
        );
    }

    // 2. Async lifecycle: print, args_iter, yield, sleep, fs, net (accept + partial write_all),
    //    select2 wait-hint merging, stdin read_line, spawn/wait, sys_info, drop.
    let cli = "alpha \"beta gamma\" delta";
    let app_args = make_args(cli, "/var", APP_FLAG_BACKGROUND);
    let api = mock_api();

    let fut_factory = || async {
        assert_eq!(process::id(), 7);
        assert_eq!(process::ppid(), 1);
        assert!(process::is_background());
        assert_eq!(process::cwd(), "/var");
        let mut it = process::args_iter();
        assert_eq!(it.next(), Some("alpha"));
        assert_eq!(it.next(), Some("beta gamma"));
        assert_eq!(it.next(), Some("delta"));
        assert_eq!(it.next(), None);

        println!("booted");
        process::yield_now().await;
        time::sleep_ms(50).await;

        assert_eq!(fs::write("/a.txt", b"hello").unwrap(), 5);
        assert_eq!(fs::append("/a.txt", b"!").unwrap(), 1);
        let mut buf = [0u8; 16];
        assert_eq!(fs::read("/a.txt", &mut buf).unwrap(), 6);
        assert_eq!(&buf[..6], b"hello!");
        assert_eq!(fs::stat("/a.txt").unwrap().size, 6);
        assert_eq!(fs::readdir("/", 0).unwrap().unwrap().name_str(), "a.txt");
        assert_eq!(fs::readdir("/", 1).unwrap(), None);

        assert_eq!(net::stats().unwrap().rx_packets, 9);
        assert_eq!(sys::info().unwrap().uptime_ms, 1234);

        let listener = net::TcpListener::bind(80).unwrap();
        let mut line = [0u8; 16];
        match select2(listener.accept(), stdin::read_line(&mut line)).await {
            Either::First(Ok(stream)) => {
                let mut rx = [0u8; 8];
                let n = stream.read(&mut rx).await.unwrap();
                assert_eq!(&rx[..n], b"GET");
                stream.write_all(b"OK!!").await.unwrap();
                // Drop closes stream (20) and listener (10) automatically.
            }
            _ => panic!("expected TCP accept branch"),
        }

        let child = process::spawn("/bin/app.elf", "x", false).unwrap();
        assert_eq!(process::wait(child).await.unwrap(), 3);
        0
    };

    unsafe {
        assert_eq!(
            runner.dispatch(
                APP_CMD_INIT,
                &api as *const _ as usize,
                &app_args as *const _ as usize,
                &mut out,
                fut_factory
            ),
            0
        );

        // Poll 1: yield_now -> Yield
        assert_eq!(runner.dispatch(APP_CMD_POLL, 0, 0, &mut out, fut_factory), 0);
        assert_eq!(out.status_enum(), Some(PollStatus::Yield));

        // Poll 2: sleep_ms(50) -> Wait(EVT_TIMER, 50)
        assert_eq!(runner.dispatch(APP_CMD_POLL, 0, 0, &mut out, fut_factory), 0);
        assert_eq!(out, PollOutcome::wait(EVT_TIMER, 50));

        // Poll 3: advance clock past deadline -> reaches select2(accept, read_line)
        MOCK.with(|m| m.borrow_mut().now_ms = 55);
        assert_eq!(
            runner.dispatch(APP_CMD_POLL, EVT_TIMER as usize, 55, &mut out, fut_factory),
            0
        );
        assert_eq!(out, PollOutcome::wait(EVT_NET_RX | EVT_UART_RX, 0));

        // Poll 4: accept ready, tcp_rx empty -> Wait(EVT_NET_RX, 0)
        MOCK.with(|m| m.borrow_mut().accept_ready = true);
        assert_eq!(
            runner.dispatch(APP_CMD_POLL, EVT_NET_RX as usize, 60, &mut out, fut_factory),
            0
        );
        assert_eq!(out, PollOutcome::wait(EVT_NET_RX, 0));

        // Poll 5: rx delivers "GET", tx_cap only allows 2 bytes -> write_all waits on EVT_NET_RX
        MOCK.with(|m| {
            let mut k = m.borrow_mut();
            k.tcp_rx.extend(b"GET");
            k.tcp_tx_cap = 2;
        });
        assert_eq!(
            runner.dispatch(APP_CMD_POLL, EVT_NET_RX as usize, 61, &mut out, fut_factory),
            0
        );
        assert_eq!(out, PollOutcome::wait(EVT_NET_RX, 0));
        assert_eq!(MOCK.with(|m| m.borrow().tcp_tx.clone()), b"OK");

        // Poll 6: refill tx_cap -> finishes write_all, drops handles 20 & 10, spawns child 42, waits on EVT_CHILD_EXIT
        MOCK.with(|m| m.borrow_mut().tcp_tx_cap = 16);
        assert_eq!(
            runner.dispatch(APP_CMD_POLL, EVT_NET_RX as usize, 62, &mut out, fut_factory),
            0
        );
        assert_eq!(out, PollOutcome::wait(EVT_CHILD_EXIT, 0));
        assert_eq!(MOCK.with(|m| m.borrow().tcp_tx.clone()), b"OK!!");
        assert_eq!(MOCK.with(|m| m.borrow().closed_handles.clone()), vec![20]);

        // Poll 7: child exits with 3 -> main returns Exit(0), dropping listener (10)
        MOCK.with(|m| m.borrow_mut().child_exit = Some((42, 3)));
        assert_eq!(
            runner.dispatch(APP_CMD_POLL, EVT_CHILD_EXIT as usize, 70, &mut out, fut_factory),
            0
        );
        assert_eq!(out, PollOutcome::exit(0));
        assert_eq!(MOCK.with(|m| m.borrow().closed_handles.clone()), vec![20, 10]);
        assert_eq!(MOCK.with(|m| m.borrow().stdout.clone()), b"booted\n");

        assert_eq!(runner.dispatch(APP_CMD_DROP, 0, 0, &mut out, fut_factory), 0);
    }

    // 3. Early exit drops the running Future and returns the early exit code.
    reset_mock();
    struct DropGuard;
    impl Drop for DropGuard {
        fn drop(&mut self) {
            MOCK.with(|m| m.borrow_mut().drop_count += 1);
        }
    }
    let early_runner = AsyncAppRunner::<1024>::new();
    let early_fut = || async {
        let _guard = DropGuard;
        process::exit_now(19).await
    };
    unsafe {
        assert_eq!(
            early_runner.dispatch(APP_CMD_INIT, &api as *const _ as usize, 0, &mut out, early_fut),
            0
        );
        assert_eq!(
            early_runner.dispatch(APP_CMD_POLL, 0, 0, &mut out, early_fut),
            0
        );
        assert_eq!(out, PollOutcome::exit(19));
        assert_eq!(MOCK.with(|m| m.borrow().drop_count), 1);
        assert_eq!(MOCK.with(|m| m.borrow().exit_hints.clone()), vec![19]);
        assert_eq!(early_runner.dispatch(APP_CMD_DROP, 0, 0, &mut out, early_fut), 0);
    }

    // 4. UTF-8 boundary truncation + default cwd == "/" + SyncAppRunner.
    reset_mock();
    let mut long_utf8 = "a".repeat(255);
    long_utf8.push('é'); // 2-byte UTF-8 straddling byte 256
    let utf8_args = make_args(&long_utf8, "", 0);
    let sync_runner = SyncAppRunner::new();
    let sync_main = || -> Result<(), i32> {
        assert_eq!(process::args().len(), 255);
        assert_eq!(process::cwd(), "/");
        Err(-5)
    };
    unsafe {
        assert_eq!(
            sync_runner.dispatch(
                APP_CMD_INIT,
                &api as *const _ as usize,
                &utf8_args as *const _ as usize,
                &mut out,
                sync_main
            ),
            0
        );
        assert_eq!(sync_runner.dispatch(APP_CMD_POLL, 0, 0, &mut out, sync_main), 0);
        assert_eq!(out, PollOutcome::exit(-5));
        assert_eq!(sync_runner.dispatch(APP_CMD_DROP, 0, 0, &mut out, sync_main), 0);
    }
}
