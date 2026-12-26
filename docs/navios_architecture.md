# NAVI OS 系统架构设计

NAVI OS 是运行在冻结权重 Lain-V 神经 CPU（`W=4` RV32IM 超标量推理模型，零重训练、无解释器回退）上的 Rust `no_std` 微型操作系统。整个系统采用单核平坦地址空间、协作式异步多任务和零堆分配设计，将宿主机虚拟主板（SoC 外设、事件枢纽、阴影校验与检查点）与客体 RV32IM 机器码严格分离。

---

## 1. 设计原则与软硬件边界

| 维度 | 设计选择 | 原因与约束 |
| --- | --- | --- |
| 执行目标 | `riscv32im-unknown-none-elf`，禁用 `C`/`A` 扩展 | 冻结神经 CPU 仅覆盖 32 位定长 RV32I 指令，RV32M 乘除法由独立神经 MDU 流水线执行；单核协作执行无需原子指令 |
| 模型零修改 | 不重训练权重、不插入软件解释器回退 | 遇到冻结神经 CPU 存在偏差的特定指令窗口模式时，通过调整客体代码生成与汇编例程规避（详见第 7 节） |
| 宿主机 / 客体隔离 | 宿主机仅模拟主板硬件（RAM、MMIO、虚拟磁盘、虚拟网卡、时钟、事件控制器） | TCP/IP 协议栈、`NAVIFS01` 文件系统、PIE 加载器、进程调度器与 UART Shell 全部编译为客体 RV32IM 机器码运行 |
| 内存模型 | 2 MiB 平坦线性物理 RAM，无 MMU | 控制神经执行总指令数与内存足迹，避免 4 KiB 页对齐空洞；进程隔离依赖槽位边界检查而非硬件保护 |
| 并发模型 | 单核协作式事件驱动（`PollOutcome` + `EVT_WAIT`） | 无需上下文寄存器全量抢占与内核态锁，空闲时通过 `EVT_WAIT` 直接挂起宿主机神经推理循环 |
| 副作用语义 | 严格已提交副作用（Committed-only） | Shadow 校验与推理窗口评估均为纯组合逻辑无副作用；所有 MMIO 读写副作用仅在 `commit_window` 阶段对已提交指令执行一次 |

```mermaid
flowchart TD
    subgraph Host["宿主机进程 (lainv-cli / lainv-soc / lainv-cuda)"]
        FE["取指与预译码 (W=4 窗口 / RV32M 路由)"]
        CPU["神经 CPU 后端 (CUDA FP16 / W8A16) 或参考后端"]
        MDU["神经 MDU 后端 或参考 MDU"]
        SHD["Shadow 参考比对 (无副作用 peek)"]
        CMT["commit_window (唯一允许产生 MMIO 副作用)"]
        BUS["虚拟主板总线: 2 MiB RAM + MMIO (UART/NIC/Telemetry/Timer/Event/Block)"]
        DEV["外部接口: Host stdin/stdout · UserNetBridge/TAP/PCAP · 磁盘镜像 · LVCP0001 检查点"]
    end

    subgraph Guest["客体 RV32IM 机器码 (navi_kernel.elf + PIE 应用)"]
        K["navi-kernel (0x0000_0000..0x0007_FFFF): boot / mmio / block / net / loader / proc / executor / shell"]
        FS["navi-fs (NAVIFS01, no_std 零堆)"]
        APPS["8 个独立应用槽 (0x0008_0000..0x001F_FFFF): httpd / chat / hello / queens / calc / life ..."]
    end

    FE --> CPU
    FE --> MDU
    FE --> SHD
    CPU --> CMT
    MDU --> CMT
    SHD -.-> CMT
    CMT --> BUS
    BUS <--> DEV
    K --> FS
    K <-->|"NaviApiTable v1 + navios_app_call 切栈"| APPS
    K <-->|"volatile 读写 0x1000_0000..0x1000_31FF"| BUS
```

---

## 2. 内存布局（2 MiB RAM）

`Soc::new()` 保持兼容旧版 64 KiB RAM（`RAM_SIZE = 65536`）；NAVI OS 默认使用 `DEFAULT_NAVI_RAM_SIZE = 2 * 1024 * 1024`（`0x0000_0000..0x001F_FFFF`），当 `lainv-cli` 传入 `--disk` 且未显式指定 `--ram-mb`/`--ram-kb` 时自动升级到 2 MiB。

地址空间由 `navios/navi-kernel/kernel.ld` 与 `navios/navi-kernel/src/mmio.rs` 共同定义：

| 地址区间 | 大小 | 用途 | 约束 / 说明 |
| --- | ---: | --- | --- |
| `0x0000_0000..0x0006_FFFF` | 448 KiB | `navi-kernel` 静态镜像（`.text` / `.rodata` / `.data` / `.bss`） | `kernel.ld` 通过 `ASSERT(__kernel_end <= 0x00070000)` 强制校验；当前已用至 `0x0002_0f10`（`134,928 B`） |
| `0x0007_0000..0x0007_FFFF` | 64 KiB | 内核栈（`__stack_top = 0x0008_0000` 向下生长） | `_start` 启动时执行 `lui sp, 0x80` 并清零 `.bss` 后调用 `kmain` |
| `0x0008_0000..0x000A_FFFF` | 192 KiB | 应用槽位 0（`0x30000`） | 低 176 KiB 存放可加载镜像与 `.bss`，高 16 KiB 为该槽专用栈 |
| `0x000B_0000..0x000D_FFFF` | 192 KiB | 应用槽位 1 | 同上 |
| `0x000E_0000..0x0010_FFFF` | 192 KiB | 应用槽位 2 | 同上 |
| `0x0011_0000..0x0013_FFFF` | 192 KiB | 应用槽位 3 | 同上 |
| `0x0014_0000..0x0016_FFFF` | 192 KiB | 应用槽位 4 | 同上 |
| `0x0017_0000..0x0019_FFFF` | 192 KiB | 应用槽位 5 | 同上 |
| `0x001A_0000..0x001C_FFFF` | 192 KiB | 应用槽位 6 | 同上 |
| `0x001D_0000..0x001F_FFFF` | 192 KiB | 应用槽位 7 | 同上 |

单个应用槽位内部布局（`SLOT_SIZE = 0x0003_0000`，`APP_STACK_SIZE = 16 KiB`，`APP_MEM_LIMIT = 176 KiB`）：

- `slot_base .. slot_base + mem_size`：单个连续 `PT_LOAD` 段（包含 `.text`、`.rodata`、`.rela.dyn`、`.dynamic`、`.data.rel.ro`、`.got`、`.data` 与零填充 `.bss`），要求 `mem_size <= 176 KiB`。
- `slot_base + 0x2C000 .. slot_base + 0x30000`：应用专用 16 KiB 栈（`app_sp = slot_base + 0x30000` 向下生长）。

---

## 3. MMIO 寄存器映射（`0x1000_0000..0x1000_31FF`）

所有外设寄存器位于 `0x1000_0000` 起的独立地址空间，仅在 `crates/lainv-soc/src/{soc.rs,net.rs,block.rs}` 中实现，客体通过 `navios/navi-kernel/src/mmio.rs` 中的 `volatile` 读写访问。

### 3.1 UART 控制台（`0x1000_0000..0x1000_000C`）

| 地址 | 名称 | 读写 | 说明 |
| --- | --- | --- | --- |
| `0x1000_0000` | `UART_TX_ADDR` | W（`u8`/`u16`/`u32`） | 写入字节追加到 `uart_buf`，若安装 `set_uart_tx_hook` 则实时刷新输出 |
| `0x1000_0004` | `UART_RX_DATA_ADDR` | R | 提交读弹出 FIFO 队首字节（`0..=255`），空时返回 `UART_RX_EMPTY = 0xFFFF_FFFF`；peek 读不弹出 |
| `0x1000_0008` | `UART_STATUS_ADDR` | R | 位 0：`RX_READY`；位 1：`TX_READY`（恒为 1）；位 2：`RX_EOF`（仅在已置 EOF 且 FIFO 为空时置位） |
| `0x1000_000C` | `UART_RX_LEN_ADDR` | R | RX FIFO 当前未读字节数 |

### 3.2 虚拟以太网帧网卡（`0x1000_0100..0x1000_0120` + 帧缓冲）

| 地址 | 名称 | 读写 | 说明 |
| --- | --- | --- | --- |
| `0x1000_0100` | `NIC_STATUS_ADDR` | R | 位 0：`RX_READY`；位 1：`TX_READY`；位 2：`LINK_UP` |
| `0x1000_0104` | `NIC_RX_LEN_ADDR` | R | 当前待读以太网帧字节数 |
| `0x1000_0108` | `NIC_TX_LEN_ADDR` | R/W | 待发送以太网帧长度 |
| `0x1000_010C` | `NIC_CMD_ADDR` | W | `1`：`TX_SEND`；`2`：`RX_POP` |
| `0x1000_0110` | `NIC_MAC_LO_ADDR` | R | 默认 Guest MAC 低 32 位（`02:4C:41:49:4E:01`） |
| `0x1000_0114` | `NIC_MAC_HI_ADDR` | R | 默认 Guest MAC 高 16 位 |
| `0x1000_0118` | `NIC_WAIT_RX_ADDR` | R | 旧版单设备等待 RX 寄存器（NAVI OS 改用统一 `EVT_WAIT`） |
| `0x1000_011C` | `NIC_RX_PKTS_ADDR` | R | 接收帧计数 |
| `0x1000_0120` | `NIC_TX_PKTS_ADDR` | R | 发送帧计数 |
| `0x1000_1000..0x1000_15FF` | `NIC_RX_BUF_BASE` | R/W | 接收帧缓冲区（1536 B，最大以太网帧 `MAX_ETH_FRAME_LEN = 1514`） |
| `0x1000_2000..0x1000_25FF` | `NIC_TX_BUF_BASE` | R/W | 发送帧缓冲区（1536 B） |

### 3.3 扩展系统遥测与关机（`0x1000_0200..0x1000_0234`）

| 地址 | 名称 | 读写 | 说明 |
| --- | --- | --- | --- |
| `0x1000_0200` | `SYS_UPTIME_MS_ADDR` | R | 系统运行时间（ms，低 32 位，遵循当前 `ClockMode`） |
| `0x1000_0204` | `SYS_CYCLES_LO_ADDR` | R | 累计退休指令数低 32 位 |
| `0x1000_0208` | `SYS_WINDOWS_LO_ADDR` | R | 累计执行窗口数低 32 位 |
| `0x1000_020C` | `SYS_MDU_OPS_LO_ADDR` | R | 累计 RV32M 指令数低 32 位 |
| `0x1000_0210` | `SYS_RAM_BYTES_ADDR` | R | 当前 SoC 线性 RAM 总字节数 |
| `0x1000_0214` | `SYS_BACKEND_ID_ADDR` | R | 后端 ID：`0=Ref`, `1=CUDA-FP16`, `2=CUDA-W8A16`, `3=CUDA-GPUVM-FP16`, `4=CUDA-GPUVM-W8A16`, `5=PyTorch` |
| `0x1000_0218` | `SYS_SHADOW_MISMATCHES_ADDR` | R | 累计 Shadow 比对失配数（窗口循环自动递增） |
| `0x1000_021C` | `SYS_MIN_MARGIN_Q16_ADDR` | R | 最小神经 logit 间隔（有符号 Q16.16，未设置时为 `0x7FFF_FFFF`） |
| `0x1000_0220` | `SYS_CYCLES_HI_ADDR` | R | 累计退休指令数高 32 位 |
| `0x1000_0224` | `SYS_WINDOWS_HI_ADDR` | R | 累计执行窗口数高 32 位 |
| `0x1000_0228` | `SYS_WALL_MS_ADDR` | R | 宿主机墙钟经过毫秒数 |
| `0x1000_022C` | `SYS_IDLE_PAUSES_ADDR` | R | `EVT_WAIT` 触发的空闲暂停次数 |
| `0x1000_0230` | `SYS_IDLE_MS_ADDR` | R | 累计空闲暂停（或虚拟时钟快进）毫秒数 |
| `0x1000_0234` | `SYS_SHUTDOWN_ADDR` | W | 写入非零值立即置 `halted = true`，将退出码设为 `val.saturating_sub(1)` 存入 `a0`（`regs[10]`）并中止窗口 |

### 3.4 虚拟定时器（`0x1000_0300..0x1000_0310`）

| 地址 | 名称 | 读写 | 说明 |
| --- | --- | --- | --- |
| `0x1000_0300` | `TIMER_NOW_MS_LO_ADDR` | R | 当前 64 位毫秒时钟低 32 位 |
| `0x1000_0304` | `TIMER_NOW_MS_HI_ADDR` | R | 当前 64 位毫秒时钟高 32 位（内核用 `hi1/lo/hi2` 读法防回卷） |
| `0x1000_0308` | `TIMER_CMP_MS_LO_ADDR` | R/W | 定时器比较值低 32 位 |
| `0x1000_030C` | `TIMER_CMP_MS_HI_ADDR` | R/W | 定时器比较值高 32 位 |
| `0x1000_0310` | `TIMER_CTRL_ADDR` | R/W | 位 0：`ARMED`；位 1：`FIRED`（黏性标志，写 1 清除或解除武装时清除） |

### 3.5 统一事件控制器（`0x1000_0400..0x1000_0414`）

事件位定义：`EVT_UART_RX = 1<<0`、`EVT_NET_RX = 1<<1`、`EVT_TIMER = 1<<2`、`EVT_DISK = 1<<3`、`EVT_WAKE = 1<<4`、`EVT_ALL_MASK = 0x1F`。

| 地址 | 名称 | 读写 | 说明 |
| --- | --- | --- | --- |
| `0x1000_0400` | `EVT_PENDING_ADDR` | R | 返回当前挂起的硬件事件位掩码（`UART_RX`/`NET_RX` 为电平态，`DISK`/`WAKE`/`TIMER` 为锁存态） |
| `0x1000_0404` | `EVT_ACK_ADDR` | W | 清除指定位的锁存（`EVT_DISK`、`EVT_WAKE`，及 `EVT_TIMER` 触发锁存） |
| `0x1000_0408` | `EVT_SW_WAKE_ADDR` | W | 写入非零值锁存 `EVT_WAKE` 并唤醒 `EventNotifier` |
| `0x1000_040C` | `EVT_WAIT_MASK_ADDR` | R/W | 休眠唤醒掩码，默认 `0x1F` |
| `0x1000_0410` | `EVT_WAIT_TIMEOUT_MS_ADDR` | R/W | 休眠超时毫秒数；`0` 表示等待至 `TIMER_CMP_MS` 或上限 `DEFAULT_EVT_WAIT_CAP_MS = 50 ms` |
| `0x1000_0414` | `EVT_WAIT_ADDR` | R | 提交读阻塞宿主机线程（或快进虚拟时钟），直至掩码命中事件或超时，返回最新 `pending` |

### 3.6 虚拟块设备（`0x1000_0500..0x1000_0510` + 扇区缓冲）

| 地址 | 名称 | 读写 | 说明 |
| --- | --- | --- | --- |
| `0x1000_0500` | `BLK_STATUS_ADDR` | R | 位 0：`PRESENT`；位 1：`READY`；位 2：`ERROR`；位 3：`READONLY` |
| `0x1000_0504` | `BLK_NUM_SECTORS_ADDR` | R | 磁盘总扇区数（固定 512 B/扇区） |
| `0x1000_0508` | `BLK_SECTOR_IDX_ADDR` | R/W | 目标逻辑扇区号（LBA） |
| `0x1000_050C` | `BLK_CMD_ADDR` | W | `1`：`READ_SECTOR`；`2`：`WRITE_SECTOR`；`3`：`FLUSH`。完成时锁存 `EVT_DISK` |
| `0x1000_0510` | `BLK_ERR_CODE_ADDR` | R | `0=OK`, `1=NO_DISK`, `2=OUT_OF_RANGE`, `3=IO_ERROR`, `4=READONLY` |
| `0x1000_3000..0x1000_31FF` | `BLK_DATA_BUF_BASE` | R/W | 512 B 扇区传输缓冲区（支持 `u8`/`u16`/`u32` 对齐读写） |

---

## 4. 事件驱动、零丢唤醒与单副作用保证

### 4.1 `EVT_WAIT` 零丢唤醒与空闲暂停

在神经 CPU 上持续忙等轮询 UART/NIC 会耗费大量无意义的 Transformer 前向推理。`crates/lainv-soc/src/soc.rs` 中的 `EventNotifier` 使用 **代际计数 + 条件变量**（`Arc<(Mutex<u64>, Condvar)>`）统一托管所有异步事件源（`UartRxHandle::push`/`set_eof`、`UserNetBridge` 及 `PcapTapWrapper` 转发的 RX 到达、块设备完成、软件唤醒）：

```mermaid
sequenceDiagram
    participant G as 客体 executor::run_forever
    participant S as SoC::evt_wait_commit
    participant N as EventNotifier (gen, Condvar)
    participant P as 后台线程 (stdin / UserNetBridge)

    G->>S: 写入 EVT_WAIT_MASK, EVT_WAIT_TIMEOUT_MS
    G->>S: 读取 EVT_WAIT_ADDR (仅在 commit_window 执行)
    S->>N: 1. 采样 gen = generation()
    S->>S: 2. 检查 compute_evt_pending_commit() & mask
    alt 已有待处理事件
        S-->>G: 立即返回 pending (不休眠)
    else 无待处理事件
        opt 此时 P 推送新数据
            P->>N: push/latch 后 gen = gen + 1, notify_all()
        end
        S->>N: 3. wait_since(gen, slice_ms)
        Note over N: 若 gen 已变则立即返回 true，绝不丢失唤醒
        N-->>S: 唤醒或超时 (未通知型网卡每 5 ms 切片轮询一次)
        S->>S: 累加 SYS_IDLE_PAUSES 与 SYS_IDLE_MS
        S-->>G: 返回最新 pending 掩码
    end
```

两种时钟模式：

- **`ClockMode::WallClock`（默认）**：按上述流程阻塞宿主机线程。若网卡后端不支持 `EventNotifier`（`notifies_event_hub() == false`），以 `NIC_POLL_SLICE_MS = 5 ms` 切片轮询；无超时且未武装定时器时单次等待上限 `DEFAULT_EVT_WAIT_CAP_MS = 50 ms`。
- **`ClockMode::Virtual { insts_per_ms }`（`--virtual-clock`）**：不消耗宿主机墙钟时间，直接将 `virtual_now_ms` 快进到 `TIMER_CMP_MS` 或超时目标，并同样递增 `SYS_IDLE_PAUSES` 与 `SYS_IDLE_MS`，便于确定性复现与检查点测试。

客体 `executor::run_forever` 在所有应用均处于等待态且无待处理网络事件时调用 `evt_wait`；当 Shell 已遇 EOF 且仅剩后台服务进程（如 `httpd.elf &`）时，会将 `EVT_HW_UART_RX` 从等待掩码中剔除，避免被持续置位的 EOF 唤醒导致空转。后台进程也全部结束后，若仍有活跃 TCP 套接字（如 `FinWait`/`LastAck`），内核最多排空 `100 ms` 后再执行 `block::flush()` 与 `sys_shutdown(0)`。

### 4.2 已提交副作用与 Shadow 一致性

`run_window_loop_with_mdu` 采用严格的组合逻辑与提交分离：

1. **取指与预译码**：若 Lane 0 是 RV32M 指令，直接路由到 `MduBackend`；若 Lanes 1..3 出现 RV32M 指令，将对应槽位及之后掩蔽为 RV32I NOP 并在提交时截断于该槽位之前。
2. **纯组合评估**：`WindowBackend`（神经 CPU）和 Shadow（`step_rv32i_window`）只允许调用无副作用的 `bus_read_u{8,16,32}_peek`（不会弹出 UART RX FIFO、不会轮询 NIC、不会在 `EVT_WAIT` 上阻塞）。
3. **失配拦截**：开启 `--stop-on-mismatch` 时，一旦出现 Shadow 失配（或 MDU 与参考值不等），立即递增 `SYS_SHADOW_MISMATCHES`、记录 `WindowMismatch` 并跳出循环，不进入 `commit_window`。
4. **单次提交**：`commit_window` 先拒绝非连续 commit 前缀、空非停机窗口与越界伪 NOP，再按 Lane 顺序逐条执行真实读写（UART 弹出/输出、NIC `TX_SEND`/`RX_POP`、块设备命令、定时器与 `EVT_WAIT`），每条已提交指令至多触发一次副作用；遇到 `SYS_SHUTDOWN` 或 `ECALL`/`EBREAK` 立即终止后续 Lane。

### 4.3 检查点格式（`LVCP0001`）

`Soc::save_checkpoint` / `Soc::load_checkpoint` 使用紧凑二进制格式，用于中断恢复与跨运行复现：

```text
[magic: 8 B = "LVCP0001"]
[header_len: u32 LE]
[header_json: header_len B]   // version=1, regs[32], pc, ram_len, uart_buf, cycles, clock_mode, timer, evt, telemetry, blk regs
[ram_bytes: ram_len B]        // 完整线性 RAM 镜像
[blk_buf_len: u32 LE]
[blk_sector_buf: blk_buf_len B]
```

检查点保存块设备控制器寄存器与 512 B 扇区缓冲，但不内嵌磁盘文件本身；恢复时（`--checkpoint-load`）需搭配对应的 `--disk` 镜像路径，且可在不传 ELF 文件的情况下直接恢复执行。

---

## 5. 持久化文件系统：`NAVI FS`（`NAVIFS01`）

`navios/navi-fs` 为零外部依赖的 `no_std` 文件系统实现（宿主机测试和工具通过默认启用的 `std` 特性获得 `FileBlockDevice`/`VecBlockDevice`），所有盘上整数均按小端序通过 `from_le_bytes`/`to_le_bytes` 序列化，避免非对齐访问。

### 5.1 盘上布局（512 B 扇区）

| 区域 | 位置 | 大小与结构 |
| --- | --- | --- |
| 超级块（Superblock） | 扇区 0 | `magic[8]="NAVIFS01"`, `version=1`, `total_sectors`, `inode_count`, `inode_bitmap_{lba,sectors}`, `data_bitmap_{lba,sectors}`, `inode_table_{lba,sectors}`, `data_start_lba`, `data_sectors`, `root_inode=0`, `block_size=512`, `[60..64]` 为覆盖扇区 0 其余字节的 FNV-1a 32 位校验和 |
| Inode 位图 | `inode_bitmap_lba` 起 | 每扇区 4096 位；默认 `inode_count` 按总扇区数自动选择（`<512` → 64，`<2048` → 128，`<16384` → 256，否则 512） |
| 数据块位图 | `data_bitmap_lba` 起 | 每扇区管理 4096 个数据扇区（且位图本身占用 1 个扇区空间） |
| Inode 表 | `inode_table_lba` 起 | 每个 Inode 64 B（8 个/扇区）：`kind`（0=Free, 1=File, 2=Dir）, `flags`, `reserved`, `size`, `direct[10]`, `indirect`, `double_indirect`, `ctime`, `mtime` |
| 数据区 | `data_start_lba` 起 | 存放文件内容、间接索引扇区与目录数据块；所有块指针存绝对 LBA，`0` 表示稀疏未分配 |

- **单文件上限**：`10` 直接 + `128` 一级间接 + `128×128` 二级间接 = **`16,522` 扇区（`8,459,264` B，约 8.07 MiB）**。
- **目录项（DirEntry）**：固定 32 B（16 个/扇区）：`inode`（未使用为 `0xFFFF_FFFF`）, `name_len`（UTF-8 最长 `24` B）, `kind`, `reserved`, `name[24]`。目录与普通文件共用 Inode 块树增长，维护 `.` 和 `..`。
- **路径限制**：`no_std` 路径缓冲 `MAX_PATH_LEN = 256` B。

### 5.2 空间管理、回滚与一致性检查

- **写入回滚**：`write_file`/`write_at_inode`/`dir_add_entry` 在分配数据块或间接块遇到 `FsError::NoSpace` 时回滚新建文件与已分配的间接指针，保持盘上元数据满足 `fsck` 一致性。
- **`fsck` 校验项**：重新读取扇区 0 并校验魔数、版本、FNV-1a 与区间边界，遍历所有可达 Inode 与块树，检查重复占用（`duplicate_blocks`）、越界块指针（`out_of_range_blocks`）、位图泄漏/未标记（`leaked`/`unmarked`）、孤儿 Inode、非法目录项、`.`/`..` 链接错误和目录环。
- **内存约束**：`no_std` 栈上 `fsck()` 与内核静态缓冲 `FSCK_SCRATCH`（`navios/navi-kernel/src/block.rs`）均限制最大 16,384 个数据扇区（8 MiB，2048 B 位图）和 512 个 Inode；更大镜像需调用 `fsck_with_scratch` 传入外部缓冲。
- **宿主机工具 `navifs-mkfs`**：位于 `navios/navifs-mkfs/`，提供 `format`、`pack`、`ls`、`cat`、`fsck` 五个子命令，`pack` 默认生成 2048 KiB 镜像并自动执行 `fsck`。

---

## 6. 内核核心子系统

### 6.1 PIE ELF32 加载器与安全性校验（`navios/navi-kernel/src/loader.rs`）

用户程序编译为单一 `PT_LOAD` 段的 RV32IM 位置无关可执行文件（`ET_DYN`），由内核按三阶段流式直接从 `navi-fs` 载入目标槽位（每块 512 B，无需整文件缓存）：

1. **头部与段表校验**：验证 ELF 魔数、`ELFCLASS32`、`ELFDATA2LSB`、`ET_DYN (3)`、`EM_RISCV (243)`、`e_phnum` ∈ `[1, 16]`、`e_phentsize >= 32` 与表偏移边界；检查每个 `PT_LOAD` 满足 `p_memsz >= p_filesz`、无整数溢出、且 `p_vaddr + p_memsz <= 176 KiB`（`APP_MEM_LIMIT`）；检查 `PT_DYNAMIC` 四字节对齐且位于槽位内。
2. **清零与分段拷贝**：先清零 `[slot_base, slot_base + mem_size)`（覆盖 `.bss` 与段间空洞），再分 512 B 块拷贝各 `PT_LOAD` 文件内容。
3. **重定位与入口校验**：解析 `PT_DYNAMIC` 中的 `DT_RELA`/`DT_RELASZ`/`DT_RELAENT`（拒绝 `DT_REL`），要求 `rela_ent >= 12`、`rela_sz % rela_ent == 0` 且仅允许 **`R_RISCV_RELATIVE (3)`**。因 `app.ld` 输出占位字为 `0`，加载器执行**覆盖写入**（`*(u32*)(slot_base + r_offset) = slot_base.wrapping_add(r_addend)`），严禁 `+=`。最后校验 `e_entry < mem_size` 且 4 字节对齐。

### 6.2 进程管理与切栈跳板（`proc.rs` / `boot.rs`）

内核维护 8 个固定 `ProcSlot`（`MAX_PROCS = 8`），通过 `navios/navi-kernel/src/boot.rs` 中的 `navios_app_call` 汇编跳板在内核栈与槽位 16 KiB 应用栈之间切换：保存内核 `ra`/`s0`，将 `sp` 切换为 `app_sp`，`jalr ra, t0, 0` 调用应用 `_start(cmd, arg0, arg1, out)`，返回后恢复内核 `sp` 与寄存器。

- `API_TABLE` 导出 24 个 `extern "C"` 系统调用函数指针，经 `APP_CMD_INIT` 传给应用。
- `fg_pid` 管理前台进程独占的 `stdin` 读取；后台进程或非前台进程调用 `read_stdin` 直接返回 `ERR_EOF`。
- 支持 `>`（截断创建）与 `>>`（追加创建）输出重定向，`sys_write_stdout` 将字节直接写入目标 Inode 末尾并在进程退出时调用 `block::flush()`。
- 进程结束或被 `kill` 时：调用 `APP_CMD_DROP` 释放 Rust `Future`、调用 `net::tcp_close_by_owner(pid)` 回收套接字与监听端口、清理其僵尸子进程、恢复 `prev_fg_pid`。

### 6.3 内核 TCP/IP 协议栈（`navios/navi-kernel/src/net.rs`）

面向 Lain-V RV32IM 的全严格对齐 `no_std` 协议栈，零堆分配，所有大缓冲区为静态成员：

- **默认地址**：Guest IP `10.0.2.15`，Gateway IP `10.0.2.2`，Guest MAC `02:4C:41:49:4E:01`。
- **协议覆盖**：Ethernet II、ARP 应答/缓存、IPv4、ICMP Echo 应答、UDP 计数统计、多套接字 TCP（无完整 UDP 套接字 API）。
- **TCP 资源上限**：`MAX_LISTENERS = 4`，`MAX_CONNS = 8`，单连接 `TCP_RX_BUF = 2048 B`、`TCP_TX_BUF = 2048 B`，`TCP_MSS = 1460 B`，单次 `poll` 最多处理 `16` 帧。
- **定时器参数**：重传 `TCP_RTX_MS = 500 ms`（最多 `4` 次）、关闭超时 `TCP_CLOSE_TIMEOUT_MS = 2000 ms`、`TIME_WAIT` `500 ms`。
- **优雅关闭细节**：`tcp_close_by_owner` 对应用已主动调用关闭且处于 `FinWait1`/`FinWait2`/`LastAck`/`TimeWait` 的连接仅将 `owner_pid` 清零而不发 `RST`，确保如 `httpd.elf` 的 `/quit` 响应与 FIN 握手完整发往宿主机。
- **神经 CPU 安全校验和**：`csum_fold16` 与 `csum_pseudo_le` 在 RV32 上使用手写单 RAW 依赖汇编（含 `addi x0, x0, 0` 隔离间隙）避免多跳数据相关窗口。

### 6.4 交互式异步 Shell（`navios/navi-kernel/src/shell.rs`）

支持行缓冲编辑（`LINE_BUF_CAP = 256` B、`MAX_TOKENS = 24`、单/双引号与转义）、`#` 注释、输出重定向（`>`/`>>`）和后台运行（`&`）。共内置 **24** 条命令：

- **核心 / 文件系统 / 进程（19 条）**：`help`、`uname`、`ls [path]`、`cd [path]`、`pwd`、`cat <path>`、`echo [text...]`、`mkdir <path>`、`touch <path>`、`rm <path>`、`ps`、`kill <pid>`、`run <elf> [args...] [&]`、`free`、`uptime`、`fsck`、`netstat`、`clear`、`shutdown [code]`。
- **Lain-V 硬件诊断（5 条）**：`neural`（后端 ID、MDU/窗口/周期、空闲暂停）、`ipc`（每窗口退休指令数与吞吐）、`margin`（Q16.16 最小 logit 间隔）、`shadow`（失配计数与 `PASS`/`MISMATCH`）、`bench [n]`（客体微基准）。

---

## 7. 冻结神经 CPU 的代码生成约束与规避

在冻结 `W=4` 神经 CPU 模型（`soup_80_20_slim.pt`）的本地轨迹扫描与 `rin`（RTX 2060 SUPER）真实 CUDA 端到端验证过程中，共定位并修复 **10 处**确定性窗口失配（未重训练模型权重、未引入软件解释器回退）。全部修复落地后，`rin` 上 `6` 项神经运行（`cuda-fp16` / `cuda-w8a16` / `cuda-w8a16-v2`）累计执行 **`905,425` 个窗口、`2,857,531` 条退休指令，`0` 次失配**。

| # | 位置 | 触发指令窗口模式 | 失配表现 / 发现阶段 | 客体代码规避措施 |
| ---: | --- | --- | --- | --- |
| 1 | `navi-fs` (`Superblock::decode_and_validate`) | 内联的 `or; or; bgeu` / `or; li; bne/bltu` | 字节拼接与比较同窗错误（本地扫描） | `navios/navi-fs/src/lib.rs` 中对 `read_u32_le` 标记 `#[inline(never)]` |
| 2 | `navi-fs` (`NaviFs::count_inode_blocks`) | `snez; addi +4; add; bne` 回边 | 计数与步进同窗（本地扫描） | `navios/navi-fs/src/fs.rs` 拆分为 `#[inline(never)] count_nonzero_ptrs` + `step_count_if_used` + `next_ptr_off` |
| 3 | `navi-fs` (`NaviFs::lookup_normalized`) | `beq; li 1; bne; bne` | 选项解包与 `/` 检查同窗（本地扫描） | `navios/navi-fs/src/fs.rs` 提取 `#[inline(never)] dir_find_inode` |
| 4 | `navi-kernel` (`executor::run_forever`) | 3 跳 `u64` 进位链 `add; sltu; add; sltu` | `L3.alu: 0x1 != 0x0`（本地扫描） | `src/mmio.rs` 增加 `#[inline(never)] u64_sat_add` + `u32_carry` 与 `black_box` 分支早退 |
| 5 | `navi-kernel` (`executor::run_forever`) | 双 RAW 状态范围分支 `addi -1; addi 2; bltu; lbu` | `L3.commit/we/mop` 错误（本地扫描） | `src/proc.rs` 增加 `#[inline(never)] is_live_state`，分离比较后再访存 |
| 6 | `navi-kernel` (`executor::run_forever`) | `u64 < u64` 比较 `beq; sltu; jal; sltu` | `npc: 0xeda0 != 0xeda4`（本地扫描） | `src/mmio.rs` 增加 `#[inline(never)] u64_lt` / `u64_min`，拆分为独立 `hi`/`lo` 返回 |
| 7 | `navi-kernel` (`proc::sys_net_tcp_accept`) | 双 RAW 句柄范围分支 `addi -1; addi 3; addi -9; bltu` | `npc: 0x7d64 != 0x7cb4`（本地扫描） | `src/net.rs` 增加 `#[inline(never)] checked_handle_offset` 分离下界与上界检查 |
| 8 | `core::slice::memchr::memchr_aligned` | 分支+分支+跳转 `bne; addi; bgeu; jal` | `npc: 0x11d30 != 0x11d34`（本地扫描） | `navi-fs` 移除 `slice::contains`，改用 `#[inline(never)] bytes_contain` 下标循环（内核已无 `memchr` 符号） |
| 9 | `compiler_builtins::mem::memcpy`（`navi_kernel.elf` 与全部 6 个应用） | 双 RAW 移位拼接 `srl; addi; sll; or` | `httpd.elf` `0x5f8c`（本地扫描）；`navi_kernel.elf` `0x013744` `lane[3].alu_out: 0x2d656e68 != 0x2d656e69`（`rin` Run C） | `navios/apps/src/mem_safe.rs` 强符号覆盖 `memcpy`/`memmove`（对齐 `lw`/`sw` 快路径 + 单 RAW 字节循环），在全部 6 个应用与 `navi-kernel/src/main.rs` 统一引入 |
| 10 | `httpd.elf` (`<str::iter::Split<char>>::next`) | `Split` 迭代器多分支窗口（`0x082844`） | 本地扫描 | `navios/apps/src/bin/httpd.rs` 用单 RAW 汇编循环 `find_byte` 替换 `str::split` 与 `Split` 迭代器 |

> [!WARNING]
> 静态反汇编扫描曾提示 `compiler_builtins::int::specialized_div_rem::u64_div_rem` 中仍存在尚未在当前追踪中触发的 `srl; sll; or` 指令序列（见 `httpd`/`hello`/`queens`/`chat`）。此外，`memset`（`0x0135c0`）在早期扫描中存在一处裕度偏紧的通过窗口（FP32 `margin=0.784`）。若后续新工作负载命中上述窗口，应按同样方式提供无双 RAW 的软件实现。

---

## 8. 当前构建产物与验收基线

以下数据直接来自 `./navios/build_navios.sh` 最终构建产物审计（`llvm-readelf` / `llvm-objdump -d --mattr=+m`）、[ref_metrics.json](../navios/results/ref_metrics.json)（参考后端 14/14，墙钟 `12.216 s`）与 [neural_metrics.json](../navios/results/neural_metrics.json)（RTX 2060 SUPER 5/5 + `cuda-w8a16-v2` 启动验证，`905,425` 窗口 `0` 失配）：

| 产物 | 文件大小 (B) | `PT_LOAD` `FileSiz` | `PT_LOAD` `MemSiz` | 指令数 | MDU | `ebreak` | 重定位 | `C`/`A`/`unk` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `navios/build/navi_kernel.elf` | 216,156 | `0x16e6c`（三段合计） | 终止地址 `0x20f10` | 19,874 | 68 | 5 | 静态 `ET_EXEC` | 0 / 0 / 0 |
| `rootfs/bin/httpd.elf` | 35,860 | `0x079dc` | `0x08e84` | 5,985 | 41 | 1 | 43/43 `R_RISCV_RELATIVE` | 0 / 0 / 0 |
| `rootfs/bin/hello.elf` | 17,036 | `0x03054` | `0x03a84` | 2,667 | 34 | 1 | 21/21 `R_RISCV_RELATIVE` | 0 / 0 / 0 |
| `rootfs/bin/queens.elf` | 25,556 | `0x0519c` | `0x05bb8` | 3,847 | 28 | 1 | 24/24 `R_RISCV_RELATIVE` | 0 / 0 / 0 |
| `rootfs/bin/calc.elf` | 18,308 | `0x0354c` | `0x03f74` | 2,850 | 18 | 1 | 29/29 `R_RISCV_RELATIVE` | 0 / 0 / 0 |
| `rootfs/bin/life.elf` | 24,556 | `0x04db4` | `0x057e4` | 3,634 | 10 | 1 | 18/18 `R_RISCV_RELATIVE` | 0 / 0 / 0 |
| `rootfs/bin/chat.elf` | 30,664 | `0x06590` | `0x079b4` | 4,957 | 39 | 1 | 37/37 `R_RISCV_RELATIVE` | 0 / 0 / 0 |

磁盘镜像 `navios/build/navios_disk.img`：2,097,152 B（2048 KiB），`navifs-mkfs fsck` 状态 `CLEAN`（`live=11 files=8 dirs=3 claimed_blocks=311`，无泄漏/重复/孤儿）。

详细 Reference 与神经 CUDA 性能对比见 [navios_acceptance_report.md](./navios_acceptance_report.md)。

---

## 9. 关键设计取舍与已知限制（技术债）

### 待审阅的关键设计决策

1. **单地址空间与无硬件隔离**：为避免 RV32IM 中引入 MMU 与页表推理开销，内核与 8 个应用共享 2 MiB 平坦 RAM。边界保护目前仅停留在 ELF 加载时检查 `PT_LOAD`/`PT_DYNAMIC`/重定位偏移与 `ABI` 入口参数校验，运行期越界写指针可破坏内核或其他槽位。
2. **协作式无抢占调度**：单个应用若陷入死循环且不调用 `.await` 或 `process::yield_now()`，将阻塞整个系统与 Shell。当前靠应用自律与 `kill`（仅在控制权回到 Shell 后可输入）约束。
3. **跨 ELF 不传递 Rust 胖指针或 trait 对象**：严格限定 `#[repr(C)]` 与 `extern "C"` 函数指针表（`NaviApiTable`），允许内核与应用各自独立编译升级而不受 Rust ABI 漂移影响。

### 已知限制与未完成项

- **`sys_mdu_ops()` 高 32 位未读**：`navios/navi-kernel/src/mmio.rs` 的 `sys_mdu_ops()` 仅读取 `SYS_MDU_OPS_LO_ADDR`（32 位），超 `2^32` 次 RV32M 操作会回绕。
- **UDP 仅计数无套接字接口**：内核 `net.rs` 当前仅统计 UDP 包数，未在 `NaviApiTable` v1 中暴露 UDP 收发接口。
- **CLI 后端选项与神经 HTTP 超时**：`crates/lainv-cli/src/main.rs` 当前支持 `ref`、`cuda-fp16`、`cuda-w8a16`、`cuda-fp16-v2`、`cuda-w8a16-v2`、`cuda-gpuvm-fp16`、`cuda-gpuvm-w8a16`（`pytorch` 经 `lainv-py` 提供），并新增 `--net-tcp-timeout-s`（`ref` 默认 `30 s`，CUDA 后端默认 `240 s`）。
- **`fsck` 静态容量上限**：`no_std` 默认路径与内核 `FSCK_SCRATCH` 支持最大 8 MiB（16,384 扇区）/ 512 Inode；扩容镜像前需同步调整缓冲。
- **`margin` 命令暂未导出实值**：`cpu_engine.rs` 尚未填充 `WindowBackend::last_min_margin`，因此 `cuda-w8a16`/`cuda-fp16` 上显示 `N/A (raw=0x7fffffff)`。
- **检查点恢复后的累计 `ipc` 显示口径**：`lainv-cli` 在 `--checkpoint-load` 结束时打印累计 `cycles` 除以增量 `windows`（详见 [navios_acceptance_report.md](./navios_acceptance_report.md)）。
- **潜在的 `u64_div_rem` 窗口模式**：`compiler_builtins::int::specialized_div_rem::u64_div_rem` 中的 `srl; sll; or` 暂未触发失配，属于需持续观察的代码生成风险。
