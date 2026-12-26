#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use navi_apps::calc_parser;
use navi_sdk::abi::ERR_EOF;
use navi_sdk::{print, println, process, stdin};

const LINE_BUF_LEN: usize = 128;

#[navi_sdk::main(future_bytes = 2048, stack = 8192)]
async fn main() -> i32 {
    let raw_args = process::args().trim();
    if !raw_args.is_empty() {
        return match calc_parser::eval(raw_args) {
            Ok(v) => {
                println!("{}", v);
                0
            }
            Err(e) => {
                println!("error: {}", e.as_str());
                1
            }
        };
    }

    println!("NAVI calc (int32, type 'quit' to exit)");
    let mut buf = [0u8; LINE_BUF_LEN];
    loop {
        print!("calc> ");
        let n = match stdin::read_line(&mut buf).await {
            Ok(n) => n,
            Err(ERR_EOF) => {
                println!();
                return 0;
            }
            Err(e) => {
                println!("\nstdin error: {}", e);
                return 1;
            }
        };
        let line = match core::str::from_utf8(&buf[..n]) {
            Ok(s) => s.trim(),
            Err(_) => {
                println!("error: invalid utf-8");
                continue;
            }
        };
        if line.is_empty() {
            continue;
        }
        if line == "quit" || line == "exit" || line == "q" {
            return 0;
        }
        match calc_parser::eval(line) {
            Ok(v) => println!("{}", v),
            Err(e) => println!("error: {}", e.as_str()),
        }
    }
}
