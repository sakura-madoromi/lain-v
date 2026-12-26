#![no_std]
#![no_main]

use navi_sdk::future::{select2, Either};
use navi_sdk::{fs, net, println, process, stdin, sys, time};

#[navi_sdk::main(future_bytes = 8192, stack = 16384)]
async fn main() -> Result<i32, i32> {
    let mut tok_count: i32 = 0;
    for tok in process::args_iter() {
        println!("arg[{}]={}", tok_count, tok);
        tok_count += 1;
    }

    let info = sys::info()?;
    let used_pct = if info.ram_total_bytes > 0 {
        (info.ram_used_bytes * 100) / info.ram_total_bytes
    } else {
        0
    };
    println!(
        "pid={} cwd={} ram={}% uptime={}ms",
        process::id(),
        process::cwd(),
        used_pct,
        info.uptime_ms
    );

    let _ = fs::mkdir("/tmp");
    let _ = fs::write("/tmp/test.txt", b"wired");
    let _ = fs::append("/tmp/test.txt", b"!");
    let mut fbuf = [0u8; 32];
    let n = fs::read("/tmp/test.txt", &mut fbuf)?;
    let _ = fs::stat("/tmp/test.txt")?;
    let _ = fs::readdir("/tmp", 0)?;
    println!("fs_read={} bytes", n);
    let _ = fs::remove("/tmp/test.txt");

    let ns = net::stats()?;
    println!("link={} rx={} tx={}", ns.link_up, ns.rx_packets, ns.tx_packets);

    let listener = net::TcpListener::bind(8080)?;
    let mut line_buf = [0u8; 64];
    match select2(listener.accept(), stdin::read_line(&mut line_buf)).await {
        Either::First(Ok(stream)) => {
            let mut rx = [0u8; 128];
            let got = stream.read(&mut rx).await?;
            stream.write_all(&rx[..got]).await?;
            stream.close()?;
        }
        Either::First(Err(e)) => return Err(e),
        Either::Second(Ok(len)) => {
            println!("stdin_line={} bytes", len);
        }
        Either::Second(Err(_)) => {}
    }

    let child = process::spawn("/bin/echo.elf", "hi", false)?;
    let _ = process::wait(child).await?;
    process::yield_now().await;
    time::sleep_ms(10).await;
    Ok(0)
}
