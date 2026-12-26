# NAVI OS 应用开发指南

本指南说明如何在 `riscv32im-unknown-none-elf` 目标上使用 `navi-sdk` 编写、构建、审计、打包并在 Lain-V（Reference 与 CUDA W8A16 后端）上运行独立的 NAVI OS 用户态应用。

---

## 1. 环境准备与工作区结构

### 前置工具

确保已安装 Rust `riscv32im-unknown-none-elf` 目标以及 LLVM 工具链：

```bash
rustup target add riscv32im-unknown-none-elf
which cargo llvm-objdump llvm-readelf llvm-strip python3
```

### 目录结构

`navios/` 下各 crate 均为独立 `[workspace]`（零外部依赖，便于独立编译升级）：

```text
navios/
├── navi-abi/        # 跨 ELF C ABI 协议定义（v1, 24 个系统调用, #[repr(C)] 结构体）
├── navi-macros/     # #[navi_sdk::main] 过程宏（零依赖）
├── navi-sdk/        # 用户态 no_std 协作式异步 SDK + PIE 链接脚本 app.ld
├── navi-fs/         # NAVIFS01 no_std 文件系统库
├── navifs-mkfs/     # 宿主机磁盘镜像打包/检查工具
├── navi-kernel/     # 裸机内核 + kernel.ld
├── apps/            # 6 个内置示例应用与 shared mem_safe.rs
├── www/             # httpd 默认静态资源（/www/index.html, /www/about.html）
├── build_navios.sh  # 一站式构建内核、应用、指令/重定位审计与打包脚本
└── build/           # 生成产物：navi_kernel.elf, rootfs/, navios_disk.img
```

---

## 2. 最小应用与构建配置

### 2.1 `Cargo.toml`

独立应用需要启用 `lto = true`、`codegen-units = 1` 与 `panic = "abort"`，并关闭 bin target 的宿主机 `test`（因为 `#![no_std] #![no_main]` 无法直接作为宿主机测试运行）：

```toml
[workspace]

[package]
name = "my-navi-app"
version = "0.1.0"
edition = "2021"

[dependencies]
navi-sdk = { path = "../navi-sdk" }

[[bin]]
name = "my_app"
path = "src/main.rs"
test = false

[profile.release]
opt-level = "s"
lto = true
codegen-units = 1
panic = "abort"
strip = false
```

### 2.2 `mem_safe.rs` 神经 CPU 安全约束

Rust 默认的 `compiler_builtins::mem::{memcpy, memmove}` 在 RV32IM 下会生成 `srl; addi; sll; or` 非对齐字移位循环，该模式在冻结 `W=4` 神经 CPU（`soup_80_20_slim.pt`）上会触发双 RAW 数据相关失配。在应用入口文件中直接引入仓库内置的 `navios/apps/src/mem_safe.rs`（对齐 32 位 `lw`/`sw` 快路径 + 单 RAW 字节循环）：

```rust
#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;
```

编写应用时还应遵守以下 RV32IM 实践：

- **禁止堆分配与原子指令**：`navi-sdk` 不提供全局分配器，所有大缓冲区（例如 HTTP 请求/响应缓冲）应置于 `.bss` 静态变量或合理大小的栈上；不要依赖 `core::sync::atomic`（无 `A` 扩展）。
- **大状态用 `future_bytes`**：`#[navi_sdk::main]` 将根 `Future` 存放在 `.bss` 的 16 字节对齐 `FutureSlot<N>` 中，默认 `future_bytes = 4096`、`stack = 8192`。若编译期 `const` 断言提示 `Future` 超出 `FutureSlot`，请调大 `future_bytes` 或将大数组移入 `.bss`。
- **避免 `slice::contains` / 复杂 64 位进位与比较链**：在字节切片查找中优先用简单下标 `while` 循环，防止拉入 `core::slice::memchr::memchr_aligned`。
- **槽位内存上限**：内核每个应用槽位总大小为 192 KiB（`0x30000`），其中顶层 16 KiB 为固定栈，可加载镜像加 `.bss` 的总 `MemSiz` **不得超过 176 KiB**（`0x2C000`）。

### 2.3 PIE 链接参数与 `app.ld`

内核加载器只接受单 `PT_LOAD` 段、仅含 `R_RISCV_RELATIVE` 重定位的 `ET_DYN` 位置无关可执行文件。`navios/navi-sdk/app.ld` 将 `.text.entry`（`_start`）固定在偏移 `0x0`，将 `.rodata.navi_header` 保留在 `.rodata` 中，并将 `.bss` 放在 `PT_LOAD` 末尾以节省内存。

编译命令：

```bash
RUSTFLAGS="-C relocation-model=pic -C link-arg=-pie -C link-arg=-Bsymbolic -C link-arg=--no-dynamic-linker -C link-arg=-T$(pwd)/navios/navi-sdk/app.ld -C opt-level=s" \
    cargo build --manifest-path my-navi-app/Cargo.toml --target riscv32im-unknown-none-elf --release --bins
```

---

## 3. `#[navi_sdk::main]` 教程与常用 API

### 3.1 宏选项与返回类型

`#[navi_sdk::main]` 同时支持异步与同步入口：

- 签名：`async fn main()` 或 `fn main()`（不得带参数或泛型，CLI 参数通过 `process::args()` / `process::args_iter()` 读取）。
- 返回类型：`()`、`i32`、`Result<(), i32>`、`Result<i32, i32>`。
- 可选参数：
  - `future_bytes = N`：静态 `FutureSlot<N>` 字节容量（默认 `4096`，仅异步模式有效）。
  - `stack = N`：写入 `.rodata.navi_header` 的 `min_stack` 提示（默认 `8192`）。
  - `crate = path`：重命名引用路径时覆盖默认的 `::navi_sdk`。

### 3.2 同步示例

来自 [hello_sync.rs](../navios/navi-sdk/examples/hello_sync.rs)：

```rust
#![no_std]
#![no_main]

use navi_sdk::{println, process};

#[navi_sdk::main]
fn main() -> i32 {
    println!("Hello from sync app! pid={} cwd={}", process::id(), process::cwd());
    0
}
```

### 3.3 异步示例：`sys::info`、`args`、`sleep_ms`

来自 [hello.rs](../navios/apps/src/bin/hello.rs) 核心片段：

```rust
#![no_std]
#![no_main]

#[path = "../mem_safe.rs"]
mod mem_safe;

use navi_sdk::{println, process, sys, time};

#[navi_sdk::main(future_bytes = 2048, stack = 4096)]
async fn main() -> i32 {
    println!("Hello, Wired!");
    println!(
        "pid={} ppid={} bg={} cwd={}",
        process::id(),
        process::ppid(),
        u8::from(process::is_background()),
        process::cwd()
    );
    for tok in process::args_iter() {
        println!("arg={}", tok);
    }

    if let Ok(si) = sys::info() {
        println!(
            "backend={} ram={}/{} B procs={} uptime={}ms cycles={}",
            si.backend_id, si.ram_used_bytes, si.ram_total_bytes, si.active_procs, si.uptime_ms, si.cycles
        );
    }

    let t0 = time::now_ms();
    time::sleep_ms(50).await;
    println!("slept={}ms", time::now_ms().saturating_sub(t0));
    0
}
```

### 3.4 综合示例：文件系统、TCP 网络、`stdin`、`select2` 与子进程

基于 [api_smoke.rs](../navios/navi-sdk/examples/api_smoke.rs) 整理的完整接口用法：

```rust
#![no_std]
#![no_main]

use navi_sdk::abi::WRITE_CREATE;
use navi_sdk::future::{select2, Either};
use navi_sdk::{fs, net, println, process, stdin, sys, time};

#[navi_sdk::main(future_bytes = 8192, stack = 16384)]
async fn main() -> Result<i32, i32> {
    // 1. 硬件与操作系统遥测
    let info = sys::info()?;
    println!("pid={} cwd={} uptime={}ms", process::id(), process::cwd(), info.uptime_ms);

    // 2. 文件系统读写与目录遍历
    let _ = fs::mkdir("/tmp");
    fs::write("/tmp/demo.txt", b"wired")?;
    fs::append("/tmp/demo.txt", b"!")?;
    fs::write_at("/tmp/demo.txt", 0, b"W", WRITE_CREATE)?; // 保留原内容并覆盖 offset 0
    let st = fs::stat("/tmp/demo.txt")?;
    let mut fbuf = [0u8; 32];
    let n = fs::read_at("/tmp/demo.txt", 0, &mut fbuf)?;
    let mut idx = 0u32;
    while let Some(entry) = fs::readdir("/tmp", idx)? {
        println!("entry[{}]={} ({} B)", idx, entry.name_str(), entry.size);
        idx += 1;
    }
    println!("size={} read={}", st.size, n);
    let _ = fs::remove("/tmp/demo.txt");

    // 3. TCP 监听与 stdin 并发等待（select2 自动合并 wait_mask 与最短非零超时）
    let ns = net::stats()?;
    println!("link={} rx={} tx={}", ns.link_up, ns.rx_packets, ns.tx_packets);

    let listener = net::TcpListener::bind(8080)?;
    let mut line_buf = [0u8; 64];
    match select2(listener.accept(), stdin::read_line(&mut line_buf)).await {
        Either::First(Ok(stream)) => {
            let mut rx = [0u8; 128];
            let got = stream.read(&mut rx).await?;
            stream.write_all(&rx[..got]).await?;
            // stream / listener 在 Drop 时会自动调用 net_tcp_close
            stream.close()?;
        }
        Either::First(Err(e)) => return Err(e),
        Either::Second(Ok(len)) => println!("stdin_line={} bytes", len),
        Either::Second(Err(_)) => {}
    }

    // 4. 启动子进程、等待退出与协作让出
    let child = process::spawn("/bin/hello.elf", "from-parent", false)?;
    let _code = process::wait(child).await?;
    process::yield_now().await;
    time::sleep_ms(10).await;
    Ok(0)
}
```

### 3.5 `navi-sdk` 模块速查

| 模块 | 主要接口 |
| --- | --- |
| `console` / 根宏 | `print!`、`println!`、`eprint!`、`eprintln!`（栈缓冲 256 B，零堆分配） |
| `stdin` | `try_read`、`read_byte`、`read`、`read_line`（非前台或已关闭返回 `ERR_EOF`） |
| `time` | `now_ms`、`sleep_ms`、`wait_events(event_mask, timeout_ms)` |
| `fs` | `read`、`read_at`、`write`、`write_at`、`append`、`stat`、`mkdir`、`remove`、`readdir` |
| `net` | `TcpListener::{bind, try_accept, accept, accept_timeout, close}`、`TcpStream::{try_read, read, read_timeout, try_write, write, write_all, close}`、`recv_raw`、`recv_raw_async`、`send_raw`、`stats` |
| `process` | `id`、`ppid`、`is_background`、`args`、`args_iter`、`cwd`、`spawn`、`kill`、`exit`、`exit_now`、`yield_now`、`try_wait`、`wait`、`info` |
| `sys` | `info() -> Result<AbiSysInfo, i32>` |
| `future` | `select2(a, b) -> Either<A, B>`（`EVT_*` 掩码取并集，超时取最短非零值） |

---

## 4. `NaviApiTable` v1 ABI 稳定性规则

所有跨 ELF 接口定义于 [navios/navi-abi/src/lib.rs](../navios/navi-abi/src/lib.rs)。

### 4.1 为什么禁止跨 ELF 传递 Rust 胖指针与 trait 对象

- 内核与应用各自独立编译与链接，不共享编译器版本、泛化单态化或类型布局保证。
- 因此跨边界**严禁**出现 `&str`、切片、`Future`、`Waker` 或 `dyn Trait`；所有结构必须为 `#[repr(C)]` 或 `#[repr(u32)]`，字符串以 `(ptr: *const u8, len: usize)` 传递，所有回调均为 `extern "C"`。
- `AppArgs` 与 `NaviApiTable` 仅需在 `APP_CMD_INIT` 调用期间保持有效；`navi-sdk` 会将函数表、`args`（最多 256 B，按 UTF-8 字符边界截断）和 `cwd`（最多 128 B，空时默认 `"/"`）复制到应用自己的 `.bss`。

### 4.2 `_start` 命令协议与数据结构尺寸

每个应用 ELF 偏移 `0x0` 处的 `_start` 必须符合签名：

```rust
extern "C" fn(cmd: u32, arg0: usize, arg1: usize, out: *mut PollOutcome) -> i32
```

| 命令 | `arg0` | `arg1` | `out` | 行为 |
| --- | --- | --- | --- | --- |
| `APP_CMD_INIT (0)` | `*const NaviApiTable` | `*const AppArgs`（可空） | 未使用 | 先读取并校验 `abi_version == 1`、`NaviApiTable.struct_size >= 104`（RV32）、`AppArgs.struct_size >= 40`（RV32），再复制表与参数并构造根 `Future` |
| `APP_CMD_POLL (1)` | `fired_events: u32` | `now_ms: u32`（低 32 位） | `*mut PollOutcome`（非空） | 轮询一次根 `Future`（使用 `Waker::noop()`），写入 `PollOutcome` |
| `APP_CMD_DROP (2)` | `0` | `0` | 未使用 | 析构运行中的 `Future` 并清空运行时状态 |

核心 `#[repr(C)]` 结构尺寸：

- `PollOutcome`（12 B）：`status`（`0=Ready`, `1=Yield`, `2=Wait`, `3=Exit`）、`value`（`Wait` 时为 `EVT_*` 掩码，`Exit` 时为退出码）、`timeout_ms`。
- `NaviAppHeader`（16 B，位于 `.rodata.navi_header`）：`magic = 0x4E41_5649 ("NAVI")`、`abi_version = 1`、`flags = 0`、`min_stack`。
- `AbiStat`（20 B）、`AbiDirEntry`（44 B，文件名上限 32 B，兼容 `navi-fs` 24 B）、`AbiProcInfo`（60 B，进程名上限 24 B）、`AbiNetStats`（48 B）、`AbiSysInfo`（88 B，8 字节对齐）。
- `AppArgs`（RV32 上 40 B）、`NaviApiTable`（RV32 上 104 B，含 24 个函数指针）。

### 4.3 24 个系统调用清单

| 类别 | 函数指针 |
| --- | --- |
| 控制台（2） | `write_stdout`、`read_stdin` |
| 进程（6） | `get_pid`、`spawn`、`kill`、`exit_hint`、`try_wait`、`proc_info` |
| 时间（1） | `now_ms` |
| 文件系统（6） | `fs_read`、`fs_write`、`fs_stat`、`fs_mkdir`、`fs_remove`、`fs_readdir` |
| 网络（8） | `net_rx_frame`、`net_tx_frame`、`net_tcp_listen`、`net_tcp_accept`、`net_tcp_recv`、`net_tcp_send`、`net_tcp_close`、`net_stats` |
| 遥测（1） | `sys_info` |

事件掩码：`EVT_UART_RX (1<<0)`、`EVT_NET_RX (1<<1)`、`EVT_TIMER (1<<2)`、`EVT_DISK (1<<3)`、`EVT_WAKE (1<<4)`、`EVT_CHILD_EXIT (1<<5)`、`EVT_ALL (0x3F)`。

常见负错误码：`ERR_OK (0)`、`ERR_PERM (-1)`、`ERR_NOENT (-2)`、`ERR_SRCH (-3)`、`ERR_IO (-5)`、`ERR_BADF (-9)`、`ERR_AGAIN (-11)`、`ERR_NOMEM (-12)`、`ERR_EXIST (-17)`、`ERR_NOTDIR (-20)`、`ERR_ISDIR (-21)`、`ERR_INVAL (-22)`、`ERR_NOSPC (-28)`、`ERR_ROFS (-30)`、`ERR_NOSYS (-38)`、`ERR_NOTEMPTY (-39)`、`ERR_ADDRINUSE (-98)`、`ERR_CONNRESET (-104)`、`ERR_NOTCONN (-107)`、`ERR_EOF (-1000)`、`ERR_ABI_MISMATCH (-1001)`、`ERR_NO_SLOTS (-1002)`。

---

## 5. 编译、审计与打包

### 5.1 使用 `build_navios.sh` 一站式构建

将新应用加入 `navios/apps/Cargo.toml` 的 `[[bin]]` 与 `navios/build_navios.sh` 的 `APPS=(...)` 数组后执行：

```bash
./navios/build_navios.sh
# 可选：自定义镜像大小（默认 2048 KiB）
NAVIOS_DISK_SIZE_KB=4096 ./navios/build_navios.sh
```

脚本会依次完成：构建 `navifs-mkfs` → 构建与审计 `navi_kernel.elf`（保留未 strip 副本）→ 编译所有应用并 `llvm-strip --strip-all` 至 `navios/build/rootfs/bin/*.elf` → 复制 `navios/www/` 至 `rootfs/www/` → 严格指令/ELF/重定位审计 → 调用 `navifs-mkfs pack` 生成 `navios/build/navios_disk.img` → 运行 `ls` 与 `fsck` 校验。

### 5.2 手动审计单应用 ELF

在将自定义应用装入镜像前，务必核对以下 4 项条件：

```bash
APP=navios/build/rootfs/bin/httpd.elf

# 1. ELF32 LE, ET_DYN (DYN), EM_RISCV, e_entry == 0x0
llvm-readelf -h "$APP"

# 2. 仅 1 个 PT_LOAD 段，且 MemSiz <= 0x2c000 (176 KiB)
llvm-readelf -l "$APP"

# 3. 100% 为 R_RISCV_RELATIVE，且数量与 DT_RELACOUNT 一致
llvm-readelf -r "$APP"
llvm-readelf -d "$APP" | grep RELACOUNT

# 4. 0 条 16 位压缩指令 (C)、0 条原子指令 (A)、0 条 <unknown>
llvm-objdump -d --mattr=+m "$APP" | python3 -c '
import re, sys
insn_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]+)\s+([a-z0-9_.]+|(<unknown>))")
atomic_re = re.compile(r"^(lr\.w|sc\.w|amo[a-z]+\.w)(\.[a-z]+)?$")
n = c = a = unk = 0
for line in sys.stdin:
    m = insn_re.match(line)
    if not m: continue
    n += 1
    hw, mn = m.group(1), m.group(2)
    if len(hw) == 4: c += 1
    elif len(hw) != 8: unk += 1
    if mn == "<unknown>": unk += 1
    if atomic_re.match(mn): a += 1
print(f"insns={n} C={c} A={a} unk={unk}")
sys.exit(0 if (c == 0 and a == 0 and unk == 0) else 1)
'
```

> panic handler 会输出 `[navi panic] ...`、调用 `exit_hint(-1)` 并执行 `ebreak`，因此正常应用反汇编中应仅有 `1` 条 `ebreak`。

### 5.3 使用 `navifs-mkfs` 独立管理镜像

```bash
MKFS=./navios/navifs-mkfs/target/release/navifs-mkfs

# 创建空白 2 MiB 镜像
$MKFS format disk.img --size-kb 2048

# 递归打包宿主机目录并自动运行 fsck
$MKFS pack navios/build/navios_disk.img --size-kb 2048 --root navios/build/rootfs

# 查看目录、文件内容与一致性
$MKFS ls navios/build/navios_disk.img /bin
$MKFS cat navios/build/navios_disk.img /www/index.html
$MKFS fsck navios/build/navios_disk.img
```

---

## 6. 在 `lainv-cli` 上运行与测试

先构建宿主机 CLI（`cargo build --release --bin lainv-cli`）。传入 `--disk` 时默认自动分配 2 MiB RAM 并开启 `--uart-live`（如需抑制终端回显同时保留日志，使用 `--quiet-uart --uart-log out.log`）。

### 6.1 Reference 后端：交互 Shell + HTTP 服务

```bash
./target/release/lainv-cli navios/build/navi_kernel.elf \
    --backend ref \
    --disk navios/build/navios_disk.img \
    --net-http 127.0.0.1:18080 \
    --uart-stdin \
    --max-cycles 0
```

在 Shell 中后台启动 HTTP 服务器（`UserNetConfig` 默认将宿主机 `--net-http` 端口转发到客体端口 **`80`**）：

```text
navi:/$ run /bin/httpd.elf &
```

在另一终端用 `curl --noproxy '*'` 验证（避免本机代理拦截回环地址）：

```bash
curl --noproxy '*' -i http://127.0.0.1:18080/
curl --noproxy '*' -i http://127.0.0.1:18080/status
curl --noproxy '*' -i http://127.0.0.1:18080/about.html
curl --noproxy '*' -i http://127.0.0.1:18080/quit   # 优雅退出 httpd.elf
```

### 6.2 Reference 后端：脚本化、虚拟时钟与检查点

```bash
# 保存检查点（使用 --virtual-clock 跳过真实墙钟等待）
./target/release/lainv-cli navios/build/navi_kernel.elf \
    --backend ref \
    --disk /tmp/navios_test.img \
    --uart-cmd "uname\nneural\nrun /bin/hello.elf hi\nshutdown\n" \
    --virtual-clock 1000 \
    --uart-log /tmp/navios.log \
    --checkpoint-save /tmp/navios.lvcp \
    --max-cycles 0

# 不传 ELF 直接从检查点恢复
./target/release/lainv-cli \
    --checkpoint-load /tmp/navios.lvcp \
    --disk /tmp/navios_test.img \
    --max-cycles 0
```

> 提示：测试写盘时建议先复制 `navios/build/navios_disk.img` 到临时副本，或附加 `--disk-readonly` 防止污染源镜像。`--uart-cmd` 支持 `\n`、`\r`、`\t`、`\\`、`\0`、`\e` 转义；如希望脚本注入后不触发 EOF，附加 `--uart-keep-open`。

### 6.3 CUDA W8A16 神经后端

```bash
./target/release/lainv-cli navios/build/navi_kernel.elf \
    --backend cuda-w8a16 \
    --cuda-w4 <w4_w8a16.lainv> \
    --cuda-mdu <mdu_w8a16.lainv> \
    --disk /tmp/navios_test.img \
    --net-http 127.0.0.1:18080 \
    --stop-on-mismatch \
    --uart-stdin \
    --max-cycles 0
```

`--backend` 当前支持 `ref`（别名 `reference`/`rust`）、`cuda-fp16`（别名 `cuda`/`cuda-w16a16`）、`cuda-w8a16`、`cuda-fp16-v2`、`cuda-w8a16-v2`、`cuda-gpuvm-fp16` 与 `cuda-gpuvm-w8a16`。若省略 `--backend` 且传入 `--cuda-w4`，CLI 会按权重包中的 `quant_mode` 自动识别后端 ID 并写入 `SYS_BACKEND_ID_ADDR`；`--stop-on-mismatch` 会在首个 Shadow 失配窗口立即中止，不会向 MMIO 提交错误副作用。搭配 `--net-http` 时可通过 `--net-tcp-timeout-s <secs>` 调整桥接超时（`ref` 默认 `30 s`，CUDA 后端默认 `240 s`）。

也可直接使用启动脚本 `navios/run_navios.sh`（自动复制基线镜像到临时文件或 `--disk` 目标路径）：

```bash
./navios/run_navios.sh --backend ref --demo
./navios/run_navios.sh --backend cuda-w8a16-v2 --port 18080 --interactive
```

---

## 7. 内置示例应用一览

| 应用 | 大小 (B) | 默认端口 / 参数 | 功能说明 |
| --- | ---: | --- | --- |
| `/bin/httpd.elf` | 35,860 | 端口 `80`（`[port] [-q\|--quiet]`） | 异步 HTTP 服务器，支持 `/` → `/www/index.html`、`/www/<p>` 实时分块 512 B 读取（无缓存，热改即时生效）、`/status`（系统与网络统计）、`/quit`（优雅退出）；拒绝 `..`/`\`/控制字符与 `%2e`/`%5c`/`%00` |
| `/bin/chat.elf` | 30,664 | 端口 `2323`（`[port] [-q\|--quiet]`） | 最多 4 客户端并发聊天广播，支持 `/status`、`/quit`（断开当前客户端）、`/shutdown`（关闭服务端） |
| `/bin/hello.elf` | 17,036 | `[args...]` | 打印 `Hello, Wired!`、PID/PPID/后台标记/cwd/args、`sys::info()` 摘要，并演示 `sleep_ms(50).await` |
| `/bin/queens.elf` | 25,556 | `[N]`（`4..=12`，默认 `8`） | 迭代位掩码 N 皇后（每 4096 节点 `yield_now`） |
| `/bin/calc.elf` | 18,308 | `[expr]` 或交互 REPL | `i32` 检查算术表达式求值（支持 `i32::MIN`，嵌套深度 ≤ 32） |
| `/bin/life.elf` | 24,556 | `[gens 1..=200] [glider\|blinker\|toad\|beacon]` | 24×12 环形康威生命游戏（默认 `8 glider`，帧间隔 120 ms） |
