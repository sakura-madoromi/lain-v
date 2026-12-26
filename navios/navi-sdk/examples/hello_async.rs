#![no_std]
#![no_main]

use navi_sdk::{println, time};

#[navi_sdk::main]
async fn main() -> i32 {
    println!("Hello, Wired!");
    time::sleep_ms(10).await;
    0
}
