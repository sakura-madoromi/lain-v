#![no_std]
#![no_main]

use navi_sdk::{println, process};

#[navi_sdk::main]
fn main() -> i32 {
    println!("Hello from sync app! pid={} cwd={}", process::id(), process::cwd());
    0
}
