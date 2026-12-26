//! Ergonomic `no_std` cooperative async SDK for NAVI OS applications (`riscv32im-unknown-none-elf`).
//!
//! Apps only need:
//! ```ignore
//! #![no_std]
//! #![no_main]
//! use navi_sdk::{println, time};
//!
//! #[navi_sdk::main]
//! async fn main() -> i32 {
//!     println!("Hello, Wired!");
//!     time::sleep_ms(10).await;
//!     0
//! }
//! ```

#![no_std]

pub use navi_abi as abi;
pub use navi_macros::main;

pub mod console;
pub mod fs;
pub mod future;
pub mod net;
pub mod process;
pub mod runtime;
pub mod stdin;
pub mod sys;
pub mod time;

/// Private helpers invoked by the `#[navi_sdk::main]` proc-macro expansion.
#[doc(hidden)]
pub mod __private {
    pub use crate::runtime::{AsyncAppRunner, SyncAppRunner, Termination};
}

/// Print formatted text to stdout (stack-buffered, zero heap allocation).
#[macro_export]
macro_rules! print {
    ($($arg:tt)*) => {{
        $crate::console::_print(::core::format_args!($($arg)*));
    }};
}

/// Print formatted text followed by `\n` to stdout (stack-buffered, zero heap allocation).
#[macro_export]
macro_rules! println {
    () => {{
        $crate::console::write_str("\n");
    }};
    ($($arg:tt)*) => {{
        $crate::console::_println(::core::format_args!($($arg)*));
    }};
}

/// Alias for [`print!`] (NAVI console merges stdout/stderr).
#[macro_export]
macro_rules! eprint {
    ($($arg:tt)*) => {{
        $crate::print!($($arg)*);
    }};
}

/// Alias for [`println!`] (NAVI console merges stdout/stderr).
#[macro_export]
macro_rules! eprintln {
    () => {{
        $crate::println!();
    }};
    ($($arg:tt)*) => {{
        $crate::println!($($arg)*);
    }};
}

#[cfg(all(feature = "panic-handler", target_os = "none", not(test)))]
#[panic_handler]
fn navi_panic_handler(info: &core::panic::PanicInfo<'_>) -> ! {
    use core::fmt::Write as _;
    let mut w = console::StackConsoleWriter::new();
    let _ = w.write_str("\n[navi panic]");
    if let Some(loc) = info.location() {
        let _ = write!(w, " {}:{}:", loc.file(), loc.line());
    }
    let _ = write!(w, " {}\n", info.message());
    w.flush();

    runtime::signal_early_exit(-1);

    #[cfg(target_arch = "riscv32")]
    unsafe {
        core::arch::asm!("ebreak", options(noreturn));
    }

    #[cfg(not(target_arch = "riscv32"))]
    loop {
        core::hint::spin_loop();
    }
}
