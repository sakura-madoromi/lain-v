#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use navi_sdk::{print, println, process, time};

const DEFAULT_N: usize = 8;
const MIN_N: usize = 4;
const MAX_N: usize = 12;

fn parse_n() -> Result<usize, ()> {
    let mut iter = process::args_iter();
    let Some(tok) = iter.next() else {
        return Ok(DEFAULT_N);
    };
    if iter.next().is_some() || tok.is_empty() {
        return Err(());
    }
    let mut val: usize = 0;
    for &b in tok.as_bytes() {
        if !b.is_ascii_digit() {
            return Err(());
        }
        val = val * 10 + (b - b'0') as usize;
        if val > MAX_N {
            return Err(());
        }
    }
    if val < MIN_N {
        Err(())
    } else {
        Ok(val)
    }
}

fn print_board(n: usize, cols: &[u8]) {
    let mut r = 0usize;
    while r < n {
        let q = cols[r] as usize;
        let mut c = 0usize;
        while c < n {
            if c == q {
                print!("Q");
            } else {
                print!(".");
            }
            if c + 1 < n {
                print!(" ");
            }
            c += 1;
        }
        println!();
        r += 1;
    }
}

#[navi_sdk::main(future_bytes = 2048, stack = 4096)]
async fn main() -> i32 {
    let n = match parse_n() {
        Ok(v) => v,
        Err(()) => {
            println!("usage: queens.elf [N in {}..={}]", MIN_N, MAX_N);
            return 1;
        }
    };

    let t0 = time::now_ms();
    let mask = (1u32 << n) - 1;
    let mut cols = [0u32; MAX_N + 1];
    let mut diag_l = [0u32; MAX_N + 1];
    let mut diag_r = [0u32; MAX_N + 1];
    let mut avail = [0u32; MAX_N + 1];
    let mut cur_col = [0u8; MAX_N + 1];
    let mut first = [0u8; MAX_N + 1];

    avail[0] = mask;
    let mut row: usize = 0;
    let mut solutions: u32 = 0;
    let mut nodes: u32 = 0;

    loop {
        let bits = avail[row];
        if bits == 0 {
            if row == 0 {
                break;
            }
            row -= 1;
            continue;
        }
        let bit = bits & bits.wrapping_neg();
        avail[row] = bits ^ bit;
        let c = bit.trailing_zeros() as u8;
        cur_col[row] = c;
        nodes = nodes.wrapping_add(1);

        if row + 1 == n {
            if solutions == 0 {
                first[..n].copy_from_slice(&cur_col[..n]);
            }
            solutions += 1;
        } else {
            let next = row + 1;
            cols[next] = cols[row] | bit;
            diag_l[next] = (diag_l[row] | bit) << 1;
            diag_r[next] = (diag_r[row] | bit) >> 1;
            avail[next] = mask & !(cols[next] | diag_l[next] | diag_r[next]);
            row = next;
        }

        if (nodes & 0x0FFF) == 0 {
            process::yield_now().await;
        }
    }

    let elapsed = time::now_ms().saturating_sub(t0);
    println!(
        "queens n={} solutions={} nodes={} elapsed={}ms",
        n, solutions, nodes, elapsed
    );
    if solutions > 0 {
        print_board(n, &first);
    }
    0
}
