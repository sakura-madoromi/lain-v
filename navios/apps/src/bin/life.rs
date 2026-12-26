#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use navi_sdk::{print, println, process, time};

const W: usize = 24;
const H: usize = 12;
const DEFAULT_GENS: u32 = 8;
const MAX_GENS: u32 = 200;
const FRAME_DELAY_MS: u64 = 120;

#[derive(Copy, Clone)]
enum Preset {
    Glider,
    Blinker,
    Toad,
    Beacon,
}

impl Preset {
    fn name(self) -> &'static str {
        match self {
            Self::Glider => "glider",
            Self::Blinker => "blinker",
            Self::Toad => "toad",
            Self::Beacon => "beacon",
        }
    }
}

fn parse_u32_strict(s: &str) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let mut val: u32 = 0;
    for &b in s.as_bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u32)?;
    }
    Some(val)
}

fn parse_args() -> Result<(u32, Preset), ()> {
    let mut gens = DEFAULT_GENS;
    let mut preset = Preset::Glider;
    let mut saw_gens = false;
    let mut saw_preset = false;
    for tok in process::args_iter() {
        if let Some(n) = parse_u32_strict(tok) {
            if saw_gens || n == 0 || n > MAX_GENS {
                return Err(());
            }
            gens = n;
            saw_gens = true;
        } else if !saw_preset {
            preset = match tok {
                "glider" => Preset::Glider,
                "blinker" => Preset::Blinker,
                "toad" => Preset::Toad,
                "beacon" => Preset::Beacon,
                _ => return Err(()),
            };
            saw_preset = true;
        } else {
            return Err(());
        }
    }
    Ok((gens, preset))
}

#[inline]
fn set_cell(grid: &mut [u32; H], x: usize, y: usize) {
    grid[y] |= 1u32 << x;
}

#[inline]
fn get_cell(grid: &[u32; H], x: usize, y: usize) -> u8 {
    ((grid[y] >> x) & 1) as u8
}

fn seed(grid: &mut [u32; H], preset: Preset) {
    match preset {
        Preset::Glider => {
            set_cell(grid, 2, 1);
            set_cell(grid, 3, 2);
            set_cell(grid, 1, 3);
            set_cell(grid, 2, 3);
            set_cell(grid, 3, 3);
        }
        Preset::Blinker => {
            set_cell(grid, 11, 5);
            set_cell(grid, 12, 5);
            set_cell(grid, 13, 5);
        }
        Preset::Toad => {
            set_cell(grid, 11, 5);
            set_cell(grid, 12, 5);
            set_cell(grid, 13, 5);
            set_cell(grid, 10, 6);
            set_cell(grid, 11, 6);
            set_cell(grid, 12, 6);
        }
        Preset::Beacon => {
            set_cell(grid, 10, 4);
            set_cell(grid, 11, 4);
            set_cell(grid, 10, 5);
            set_cell(grid, 13, 6);
            set_cell(grid, 12, 7);
            set_cell(grid, 13, 7);
        }
    }
}

fn step_grid(cur: &[u32; H], next: &mut [u32; H]) -> u32 {
    let mut alive = 0u32;
    let mut y = 0usize;
    while y < H {
        let ym = if y == 0 { H - 1 } else { y - 1 };
        let yp = if y + 1 == H { 0 } else { y + 1 };
        let mut out_row = 0u32;
        let mut x = 0usize;
        while x < W {
            let xm = if x == 0 { W - 1 } else { x - 1 };
            let xp = if x + 1 == W { 0 } else { x + 1 };
            let n = get_cell(cur, xm, ym)
                + get_cell(cur, x, ym)
                + get_cell(cur, xp, ym)
                + get_cell(cur, xm, y)
                + get_cell(cur, xp, y)
                + get_cell(cur, xm, yp)
                + get_cell(cur, x, yp)
                + get_cell(cur, xp, yp);
            let live = get_cell(cur, x, y);
            if n == 3 || (live == 1 && n == 2) {
                out_row |= 1u32 << x;
                alive += 1;
            }
            x += 1;
        }
        next[y] = out_row;
        y += 1;
    }
    alive
}

fn count_alive(grid: &[u32; H]) -> u32 {
    let mut alive = 0u32;
    let mut y = 0usize;
    while y < H {
        alive += grid[y].count_ones();
        y += 1;
    }
    alive
}

fn print_frame(grid: &[u32; H], gen: u32, total: u32, alive: u32) {
    println!("gen {}/{} alive={}", gen, total, alive);
    let mut y = 0usize;
    while y < H {
        let mut line = [b'.'; W];
        let row = grid[y];
        let mut x = 0usize;
        while x < W {
            if ((row >> x) & 1) != 0 {
                line[x] = b'#';
            }
            x += 1;
        }
        if let Ok(s) = core::str::from_utf8(&line) {
            print!("{}\n", s);
        }
        y += 1;
    }
}

#[navi_sdk::main(future_bytes = 2048, stack = 4096)]
async fn main() -> i32 {
    let (gens, preset) = match parse_args() {
        Ok(cfg) => cfg,
        Err(()) => {
            println!("usage: life.elf [gens 1..={}] [glider|blinker|toad|beacon]", MAX_GENS);
            return 1;
        }
    };

    let mut cur = [0u32; H];
    let mut next = [0u32; H];
    seed(&mut cur, preset);
    println!("life {}x{} preset={} gens={}", W, H, preset.name(), gens);

    let mut alive = count_alive(&cur);
    let mut g = 0u32;
    loop {
        print_frame(&cur, g, gens, alive);
        if g >= gens {
            break;
        }
        time::sleep_ms(FRAME_DELAY_MS).await;
        alive = step_grid(&cur, &mut next);
        core::mem::swap(&mut cur, &mut next);
        g += 1;
    }
    0
}
