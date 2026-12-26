# NAVI OS 验收报告（Reference 与 RTX 2060 SUPER 神经后端）

**结论**：NAVI OS 在宿主机参考后端（`ref`，**14/14** 场景通过，总墙钟 `12.216 s`）与远程主机 `rin`（`NVIDIA GeForce RTX 2060 SUPER`）真实神经 CUDA 后端（**5/5 必选验收 + `cuda-w8a16-v2` 启动验证，共 6/6 通过**，累计 **`905,425` 个窗口、`2,857,531` 条退休指令、`4,410` 次 RV32M 运算、`0` 次 Shadow 失配、`0` 次网络校验和错误**）上完成端到端验收。全部神经运行强制启用 `--stop-on-mismatch`，未重训练模型权重，未引入软件解释器回退。

原始日志与结构化指标：

- [ref_metrics.json](../navios/results/ref_metrics.json) 与 [ref_acceptance_log.txt](../navios/results/ref_acceptance_log.txt)
- [neural_metrics.json](../navios/results/neural_metrics.json) 与 [neural_acceptance_log.txt](../navios/results/neural_acceptance_log.txt)

---

## 1. 被测产物与内存占用

| 产物 | 文件大小 (B) | 关键审计与运行时占用 |
| --- | ---: | --- |
| `navios/build/navi_kernel.elf` | 216,156 | 静态 `ET_EXEC` RV32IM，`load_fsz=0x16e6c`，`mem_end=0x20f10`（静态镜像 `134,928 B`），`19,874` 指令，`68` MDU，`5` `ebreak`，`0` C/A/unknown |
| `navios/build/rootfs/bin/httpd.elf` | 35,860 | `PT_LOAD` `0x079dc / 0x08e84`（运行期 `36,484 B`），`5,985` 指令，`41` MDU，`43/43 R_RISCV_RELATIVE`，`0` C/A |
| `navios/build/rootfs/bin/chat.elf` | 30,664 | `PT_LOAD` `0x06590 / 0x079b4`，`4,957` 指令，`39` MDU，`37/37 R_RISCV_RELATIVE`，`0` C/A |
| `navios/build/rootfs/bin/queens.elf` | 25,556 | `PT_LOAD` `0x0519c / 0x05bb8`，`3,847` 指令，`28` MDU，`24/24 R_RISCV_RELATIVE`，`0` C/A |
| `navios/build/rootfs/bin/life.elf` | 24,556 | `PT_LOAD` `0x04db4 / 0x057e4`，`3,634` 指令，`10` MDU，`18/18 R_RISCV_RELATIVE`，`0` C/A |
| `navios/build/rootfs/bin/calc.elf` | 18,308 | `PT_LOAD` `0x0354c / 0x03f74`，`2,850` 指令，`18` MDU，`29/29 R_RISCV_RELATIVE`，`0` C/A |
| `navios/build/rootfs/bin/hello.elf` | 17,036 | `PT_LOAD` `0x03054 / 0x03a84`，`2,667` 指令，`34` MDU，`21/21 R_RISCV_RELATIVE`，`0` C/A |
| `navios/build/navios_disk.img` | 2,097,152 | 2048 KiB `NAVIFS01`（4096 扇区），`fsck: CLEAN`（`live=11 files=8 dirs=3 claimed_blocks=311`） |
| `target/release/lainv-cli` | 1,665,816 | 支持 `ref` / `cuda-fp16` / `cuda-w8a16` / `cuda-fp16-v2` / `cuda-w8a16-v2` / `cuda-gpuvm-*` 与 `--net-tcp-timeout-s` |

运行期 RAM 布局（总计 `2,097,152 B` = 2048 KiB）：内核预留 `524,288 B`（512 KiB，含静态镜像 `134,928 B` 与 64 KiB 内核栈）；应用区 `1,572,864 B`（8 × 192 KiB 固定槽位），单进程活跃时报告 `ram=720896/2097152 B`（`524,288 + 196,608`），`kill` 后回到 `app_slots_used=0 B`、`Slots: 0/8`。

---

## 2. 完整指标对比表

### 2.1 Reference 后端（`ref`，14/14 通过，`2026-12-25T10:57:59Z`，墙钟 `12.216 s`）

| 编号 | 场景 | 结果 | 窗口数（CPU / MDU） | 退休指令（IPC） | 墙钟（IPS） | Shadow 失配 | 最低有符号裕度 | 空闲暂停 / 备注 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 1–3 | 启动 + 8 项诊断 + `mkdir`/`echo >`/`>>`/`cat`/`fsck` | PASS | `572,730`（`570,170` / `2,560`） | `1,889,945`（`3.30`） | `0.039 s`（`48.73M`） | `0` | `N/A`（Ref） | `idle=9 / 0 ms`，`fsck: CLEAN`，`shutdown_code=0` |
| 4 | 重启持久化（客体 + 宿主机 `navifs-mkfs`） | PASS | `395,882`（`394,158` / `1,724`） | `1,343,097`（`3.39`） | `0.027 s`（`50.44M`） | `0` | `N/A`（Ref） | `hello-wired\nline2` 逐字节一致 |
| 5 | `hello` / `queens 8` / `calc 2+3*4` / `life 2 blinker` | PASS | `764,678`（`760,726` / `3,952`） | `2,386,394`（`3.12`） | `0.342 s`（`6.97M`） | `0` | `N/A`（Ref） | `idle=5 / 289 ms`，`queens=92`、`calc=14` |
| 6–10 | 后台 `httpd.elf &` + `curl` 三路由 + 热改二次 `curl` + `kill 1` 回收 | PASS | `576,649`（`574,727` / `1,922`） | `1,792,102`（`3.11`） | `0.883 s`（`2.03M`） | `0` | `N/A`（Ref） | `idle=29 / 838 ms`；RTT `32.63/24.92/25.70/19.23 ms`；`listeners=0`、`Slots: 0/8` |
| 101 | 附加：`chat.elf 80 &`（批处理回显 + `/status` + `/quit` + `kill`） | PASS | `275,309`（`274,324` / `985`） | `870,949`（`3.16`） | `0.128 s`（`6.82M`） | `0` | `N/A`（Ref） | `idle=5 / 108 ms` |
| 102 | 附加：`--virtual-clock 1000` + 检查点保存与无 ELF 恢复 | PASS | 恢复段 `3,952`（`3,902` / `50`） | 累计 `205,046 → 214,743`（打印口径 `54.34`） | `0.000 s`（`27.97M`） | `0` | `N/A`（Ref） | `ckpt=2,099,332 B`，`idle=202 / 10100 ms`，`shutdown_code=0` |
| 11 | 既有 OI ELF：`p7075_julian` / `p1219_nqueens` | PASS | `2,035`（`55` MDU）/ `58,225`（`0` MDU） | `5,834`（`2.87`）/ `143,245`（`2.46`） | `0.000 s`（`42.40M`）/ `0.004 s`（`37.80M`） | `0` | `N/A`（Ref） | `a0=1970154844` / `a0=92` |
| 12 | 仓库回归（`cargo test` `soc`/`cli`/`cuda`、`pytest`、`lain_netd`） | PASS | `lain_netd`: `4,535`（`32` MDU） | `10,644`（`2.35`） | `0.000 s`（`28.66M`） | `0` | `N/A`（Ref） | `cargo`/`pytest`/`lain_netd` 退出码均为 `0` |

### 2.2 远程 `rin`（RTX 2060 SUPER）真实神经后端（6/6 通过，`2026-12-25T11:28:44Z`，全程 `--stop-on-mismatch`）

| 运行项 | 后端 | 结果 | 窗口数（CPU / MDU） | 退休指令（IPC） | 墙钟（ms/win, win/s, IPS） | MDU 平均步数 | Shadow 失配 | 最低有符号裕度 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `D_oi_p7075_julian` | `cuda-w8a16` (`grid=136`) | PASS | `2,035`（`1,980` / `55`） | `5,834`（`2.87`） | `3.989 s`（`1.960`, `510`, `1,463`） | `11.80 / 18` | `0` | `N/A`（见说明 5） |
| `FP16_boot_smoke` | `cuda-fp16` (`grid=102`) | PASS | `21,335`（`20,769` / `566`） | `67,816`（`3.18`） | `44.763 s`（`2.098`, `477`, `1,515`） | `17.35 / 18` | `0` | `N/A`（见说明 5） |
| `A_boot_diag_fs_apps` | `cuda-w8a16` (`grid=136`) | PASS | `383,465`（`382,158` / `1,307`） | `1,212,937`（`3.16`） | `728.490 s`（`1.900`, `526`, `1,665`） | `11.68 / 18` | `0` | `N/A`（见说明 5） |
| `B_reboot_persistence` | `cuda-w8a16` (`grid=136`) | PASS | `29,997`（`29,425` / `572`） | `98,688`（`3.29`） | `58.773 s`（`1.959`, `510`, `1,679`） | `16.80 / 18` | `0` | `N/A`（见说明 5） |
| `C_httpd_live_reload_kill` | `cuda-w8a16` (`grid=136`) | PASS | `447,252`（`445,908` / `1,344`） | `1,404,425`（`3.14`） | `849.229 s`（`1.899`, `527`, `1,654`） | `11.08 / 18` | `0` | `N/A`（见说明 5） |
| `V2_boot_smoke`（附加） | `cuda-w8a16-v2` (`grid=136`) | PASS | `21,341`（`20,775` / `566`） | `67,831`（`3.18`） | `33.908 s`（`1.589`, `629`, **`2,000`**） | `17.36 / 18` | `0` | `N/A`（见说明 5） |
| **合计（6 项）** | **FP16 / W8A16 / W8A16-v2** | **6/6 PASS** | **`905,425`**（`901,015` / `4,410`） | **`2,857,531`** | **`1,719.152 s`** | — | **`0`** | — |

说明：

- `cuda-w8a16-v2` 启动验证（`33.908 s`，`629 win/s`，`2,000 IPS`）相对同工作负载 `cuda-fp16`（`44.763 s`，`477 win/s`，`1,515 IPS`）提速 `1.32x`。
- 全部 6 项神经运行 `idle_pauses=0, idle_ms=0`（神经推理处于算力饱和态），而 Reference 运行 `httpd.elf` 时记录 `idle_pauses=29, idle_ms=838`。
- `cpu_engine.rs` 当前未向 `WindowBackend::last_min_margin` 导出实时最小值，因此内核 `margin` 命令报告 `N/A (raw=0x7fffffff)`；先前的离线 FP32 轨迹扫描（`soup_80_20_slim.pt`，`5,501` 个唯一非 NOP 窗口）中 `0` 处候选失配（仅在 `mem_safe.rs` 覆盖内核前记录过一处通过但裕度偏紧的 `memset` 窗口 `0x0135c0`，FP32 `margin=0.784`）。

---

## 3. 真实终端运行实录摘录

### 3.1 Reference 后端：开机、诊断、写盘与 `fsck`（摘自 `ref_acceptance_log.txt`）

```text
[Lain-V RAM] size_kib=2048 bytes=2097152
NAVI OS 0.1.0 (riscv32im, 2048 KiB RAM, backend=Ref)
kernel image end: 0x00020f10 (app slots: 8 x 192 KiB @ 0x00080000)
fs: mounted NAVIFS01 (4096 sectors, rw)
net: down mac=02:4c:41:49:4e:01 ip=10.0.2.15
navi:/$ uname
NAVI OS 0.1.0 Lain-V riscv32im RAM=2048KiB FS=NAVIFS01 backend=Ref
navi:/$ free
RAM: total=2097152 B (2048 KiB), kernel_reserved=524288 B (image=134928 B), app_slots_used=0 B, free=1572864 B (1536 KiB)
Slots: 0/8 active (192 KiB each)
FS (NAVIFS01): blocks=311/4061 (3750 free), inodes=11/256 (245 free), bytes=159232/2079232
navi:/$ neural
backend=Ref (id=0) mdu_ops=659 cycles=124909 windows=38688 ram_bytes=2097152 idle_pauses=1 idle_ms=0
navi:/$ ipc
ipc=3.17 cycles=131941 windows=41601 uptime_ms=3 wall_ms=3 inst_per_s=43980333
navi:/$ margin
min_margin: N/A (Ref backend, raw=0x7fffffff)
navi:/$ shadow
shadow: backend=Ref mismatches=0 status=PASS
navi:/$ bench 50
bench: iters=50 checksum=0x067d0b05 cycles=1672 windows=662 mdu_ops=250 ipc=2.52 elapsed_ms=1 inst_per_s=1672000
navi:/$ mkdir /work
navi:/$ echo hello-wired > /work/note.txt
navi:/$ echo line2 >> /work/note.txt
navi:/$ cat /work/note.txt
hello-wired
line2
navi:/$ fsck
fsck: CLEAN (files=9 dirs=4 live_inodes=13 claimed_blocks=313 dup=0 oor=0 leaked_blk=0 unmarked_blk=0 orphan=0)
navi:/$ shutdown
NAVI OS shutting down (code=0)
```

### 3.2 Reference 后端：后台 `httpd.elf &`、热改与 `kill 1` 资源回收（摘自 `ref_acceptance_log.txt`）

```text
navi:/$ run /bin/httpd.elf &
[bg] pid=1
navi:/$ [httpd] listening on port 80 (pid=1)
ps
PID  PPID  STATE    MODE  POLLS    MEM_B  WAIT    NAME
0    0     Running  kern  0       134928  0x0000  navi-shell
1    0     Waiting  bg    1        36484  0x0002  httpd.elf
navi:/$ netstat
link=UP mac=02:4c:41:49:4e:01 ip=10.0.2.15 gw=10.0.2.2
rx_pkts=0 rx_bytes=0 tx_pkts=0 tx_bytes=0 drops=0 listeners=1 conns=0
navi:/$ [httpd] GET /www/index.html -> 200 (504 B)
[net-http] completed 603 bytes in 2.58 ms
[httpd] GET /status -> 200 (369 B)
[net-http] completed 469 bytes in 1.87 ms
[httpd] GET /www/about.html -> 200 (595 B)
[net-http] completed 694 bytes in 3.20 ms
echo "<h2>Wired Updated Live</h2>" > /www/index.html
navi:/$ [httpd] GET /www/index.html -> 200 (28 B)
[net-http] completed 126 bytes in 2.30 ms
kill 1
killed pid=1
navi:/$ ps
PID  PPID  STATE    MODE  POLLS    MEM_B  WAIT    NAME
0    0     Running  kern  0       134928  0x0000  navi-shell
navi:/$ netstat
link=UP mac=02:4c:41:49:4e:01 ip=10.0.2.15 gw=10.0.2.2
rx_pkts=25 rx_bytes=1682 tx_pkts=21 tx_bytes=3026 drops=0 listeners=0 conns=4
navi:/$ free
RAM: total=2097152 B (2048 KiB), kernel_reserved=524288 B (image=134928 B), app_slots_used=0 B, free=1572864 B (1536 KiB)
Slots: 0/8 active (192 KiB each)
[Lain-V Rust Reference SoC W=4] ... windows=576649 (cpu=574727 mdu_ops=1922) cycles=1792102 ipc=3.11 | wall_s=0.883 ips=2028883 | halted=true final_pc=0x0000f2f8 a0=0 shadow_mismatches=0 idle_pauses=29 idle_ms=838 shutdown_code=0
UserNetBridge stats: rx_frames=25 tx_frames=25 arp=0 icmp=0 udp=0 tcp=4 checksum_errors=0
```

### 3.3 `rin` RTX 2060 SUPER 神经后端：Run A / B / C 与 `cuda-w8a16-v2`（摘自 `neural_acceptance_log.txt`）

```text
=== Run A (cuda-w8a16): 诊断 + 写盘 + hello.elf + calc.elf ===
navi:/$ neural
backend=CUDA-W8A16 (id=2) mdu_ops=535 cycles=62042 windows=18900 ram_bytes=2097152 idle_pauses=0 idle_ms=0
navi:/$ margin
min_margin: N/A (CUDA-W8A16 backend, raw=0x7fffffff)
navi:/$ shadow
shadow: backend=CUDA-W8A16 mismatches=0 status=PASS
navi:/$ echo neural-persist-ok > /persist.txt
navi:/$ cat /persist.txt
neural-persist-ok
navi:/$ run /bin/hello.elf
Hello, Wired!
pid=1 ppid=0 bg=0 cwd=/
args=<none>
backend=cuda-w8a16 (2) ram=720896/2097152 B procs=1
uptime=468351ms cycles=782762
slept=906ms
navi:/$ run /bin/calc.elf 6*7
42
[Lain-V Rust+CUDA W8A16] ... grid=136 | windows=383465 (cpu=382158 mdu_ops=1307) cycles=1212937 ipc=3.16 | wall_s=728.490 (1.900 ms/win, 526 win/s, ips=1665) | shadow_mismatches=0 shutdown_code=0 mdu=W8A16(ops=1307, avg_cyc=11.68/18)

=== Run B (cuda-w8a16): 重启持久化读取 ===
NAVI OS 0.1.0 (riscv32im, 2048 KiB RAM, backend=CUDA-W8A16)
navi:/$ cat /persist.txt
neural-persist-ok
[Lain-V Rust+CUDA W8A16] ... grid=136 | windows=29997 (cpu=29425 mdu_ops=572) cycles=98688 ipc=3.29 | wall_s=58.773 (1.959 ms/win, 510 win/s, ips=1679) | shadow_mismatches=0 shutdown_code=0 mdu=W8A16(ops=572, avg_cyc=16.80/18)

=== Run C (cuda-w8a16): 后台 httpd.elf & + 实时 curl + 热改 + kill 1 ===
[Lain-V Net] listening http=127.0.0.1:18088 udp=disabled tcp_timeout_s=240
navi:/$ run /bin/httpd.elf &
[bg] pid=1
navi:/$ [httpd] listening on port 80 (pid=1)
navi:/$ [httpd] GET /www/index.html -> 200 (504 B)
[net-http] completed 603 bytes in 62552.96 ms
echo "<h2>Neural Live Reload OK</h2>" > /www/index.html
navi:/$ [httpd] GET /www/index.html -> 200 (31 B)
[net-http] completed 129 bytes in 57996.68 ms
kill 1
killed pid=1
navi:/$ netstat
link=UP mac=02:4c:41:49:4e:01 ip=10.0.2.15 gw=10.0.2.2
rx_pkts=12 rx_bytes=806 tx_pkts=12 tx_bytes=1380 drops=0 listeners=0 conns=1
navi:/$ free
RAM: total=2097152 B (2048 KiB), kernel_reserved=524288 B (image=134928 B), app_slots_used=0 B, free=1572864 B (1536 KiB)
Slots: 0/8 active (192 KiB each)
[Lain-V Rust+CUDA W8A16] ... grid=136 | windows=447252 (cpu=445908 mdu_ops=1344) cycles=1404425 ipc=3.14 | wall_s=849.229 (1.899 ms/win, 527 win/s, ips=1654) | shadow_mismatches=0 shutdown_code=0 mdu=W8A16(ops=1344, avg_cyc=11.08/18)
UserNetBridge stats: rx_frames=12 tx_frames=12 arp=0 icmp=0 udp=0 tcp=2 checksum_errors=0

=== Bonus Smoke (cuda-w8a16-v2) ===
[Lain-V Rust+CUDA-v2 W8A16] ... grid=136 | windows=21341 (cpu=20775 mdu_ops=566) cycles=67831 ipc=3.18 | wall_s=33.908 (1.589 ms/win, 629 win/s, ips=2000) | shadow_mismatches=0 shutdown_code=0 mdu=W8A16(ops=566, avg_cyc=17.36/18)
```

---

## 4. 构建、启动与自动化验收命令

```bash
# 构建内核、6 个 PIE 应用与 NAVIFS01 镜像，以及宿主机 CLI
./navios/build_navios.sh
cargo build --release --bin lainv-cli

# 启动脚本（默认 ref，自动复制磁盘镜像到临时文件）
./navios/run_navios.sh --backend ref --demo
./navios/run_navios.sh --backend cuda-w8a16-v2 --port 18080 --interactive

# 完整自动化验收
python3 navios/tests/run_acceptance.py
python3 navios/tests/run_neural_acceptance.py
```

---

## 5. 神经验证驱动的 10 处客体代码修复

零模型重训练、零软件解释器回退，全部 10 处冻结 `W=4` 模型（`soup_80_20_slim.pt`）失配均在客体代码层定位并修复，外加 1 项宿主机 CLI HTTP 桥接超时参数调整：

| 模块 | 修复内容 |
| --- | --- |
| `navi-fs`（4 处） | ① `read_u32_le` 标记 `#[inline(never)]`（打断 `or; or; bgeu`）；② `bytes_contain` 替代 `slice::contains` 移除 `core::slice::memchr`；③ `count_nonzero_ptrs` + `step_count_if_used` + `next_ptr_off` 拆解 `count_inode_blocks` 的 `snez; addi +4; add; bne` 回边；④ `dir_find_inode` 标记 `#[inline(never)]` 拆解 `lookup_normalized` 的 `beq; li 1; bne; bne` |
| `navi-kernel`（5 处） | ⑤ `mmio::u64_sat_add` / `u32_carry` 消除 3 跳 `u64` 进位链；⑥ `proc::is_live_state` 拆解状态范围双 RAW 分支；⑦ `mmio::u64_lt` / `u64_min` 拆解 `u64 < u64` 比较；⑧ `net::checked_handle_offset` 拆解句柄范围双 RAW 分支；⑨ `navi-kernel/src/main.rs` 引入 `navios/apps/src/mem_safe.rs` 强符号覆盖 `compiler_builtins::mem::memcpy`（修复 Run C 首轮 `0x00013744` 的 `srl; addi; sll; or` 失配：`0x2d656e68 != 0x2d656e69`） |
| `navi-apps`（1 类/多处） | ⑩ 全部 6 个应用引入 `mem_safe.rs` 覆盖 `memcpy`/`memmove`；`httpd.rs` 用单 RAW 汇编循环 `find_byte` 替换 `str::split` 与 `Split` 迭代器 |
| `lainv-cli` | 新增 `--net-tcp-timeout-s <secs>` 设置 `UserNetConfig::tcp_timeout`（`ref` 默认 `30 s`，CUDA 后端默认 `240 s`），避免约 `58–63 s` 的神经 HTTP 响应触发 `504 Gateway Timeout` |

---

## 6. 边界条件、技术债务与待审阅设计决策

1. **HTTP 协议版本**：`httpd.elf` 返回 `HTTP/1.1 200 OK`（带 `Content-Length` 与 `Connection: close`），并非 `HTTP/1.0`。
2. **`kill 1` 后的连接计数**：`kill 1` 立即释放 PID、槽位内存（`app_slots_used=0 B`）与监听端口（`listeners=0`）；`netstat` 短暂显示 `conns=4`（`ref`）或 `conns=1`（`cuda-w8a16`），原因在于 `tcp_close_by_owner` 保留已由应用关闭的 `FinWait`/`LastAck`/`TimeWait` 优雅挥手槽位（超时或槽位满时自动回收）。
3. **`chat.elf` 交互方式**：`UserNetBridge --net-http` 会缓冲客户端字节直到 `\r\n\r\n` 或 `200 ms` 空闲，因此逐行交互式聊天应使用 `--net-tap` 而非 `--net-http`。
4. **检查点恢复后的累计 `ipc` 显示**：`lainv-cli` 在 `--checkpoint-load` 结束时打印累计 `cycles` 除以本段增量 `windows`（导致 `ref` 场景 102 打印 `ipc=54.34`）；实际增量计数为 `214,743 - 205,046 = 9,697` cycles / `3,952` windows ≈ `2.45`。
5. **`margin` 命令显示 `N/A`**：`cuda-w8a16`/`cuda-fp16` 运行下 `navi-kernel` 的 `margin` 显示 `N/A (raw=0x7fffffff)`，因当前 `cpu_engine.rs` 未向 `WindowBackend::last_min_margin` 导出实时最小值。
6. **历史紧裕度窗口记录**：`mem_safe.rs` 覆盖内核前，本地扫描曾在 `memset` `0x0135c0` 记录到一个通过但裕度偏紧的窗口（FP32 `margin=0.784`）；最终 `cuda-w8a16` 在 Run C 上完整跑通 `447,252` 窗口且 `0` 失配。
7. **架构层面长期取舍**（详见 [navios_architecture.md](./navios_architecture.md)）：平坦单地址空间无 MMU 硬件隔离、协作式无抢占调度、`sys_mdu_ops()` 仅读低 32 位、UDP 仅计数无套接字接口、`fsck` 静态 8 MiB / 512 Inode 容量上限，以及 `compiler_builtins::int::specialized_div_rem::u64_div_rem` 中未触发的 `srl; sll; or` 潜在模式。
