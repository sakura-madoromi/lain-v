# Lain-V

**Lain-V** is an experimental neural computer built around a **4-wide superscalar RV32I bit-sliced looped Transformer** (`1.96M` params) paired with a **Radix-4 neural RV32M multiply/divide unit** (`414K` params). Executed inside a Rust virtual SoC with custom native CUDA kernels, the frozen neural processor boots a custom `no_std` Rust operating system (**NAVI OS**), runs dynamically loaded RV32IM PIE applications (including a live-reloading HTTP server over virtual Ethernet/TCP), and ships with **Lain-V Observatory** — a Tauri + React + Three.js debugger and mechanistic interpretability lab.

> **Research Status, Scope & Authorship Note**: Lain-V is an experimental research platform for learned CPU execution, systems integration, and neural microarchitecture interpretability — not a replacement for silicon or conventional emulators. Every neural execution path can be checked window-by-window against a deterministic Rust RV32IM shadow reference core (`--stop-on-mismatch`). Trained `.pt` / `.bin` checkpoints are excluded from Git (see [Model Weights & Training](#model-weights--training)).
>
> **AI-Generated Codebase**: The vast majority of code in this repository was written by AI agents. Because this is an experimental research project, we have not performed dedicated manual intervention or refactoring for long-term code maintainability.

## Highlights (Verified Measurements)

| Area | Verified Result | Source |
| :--- | :--- | :--- |
| **Neural Cores** | `W=4` RV32I Looped Transformer (`1,962,671` params; `d=256, h=8, d_ff=688, L_body=2, T=12`) + Radix-4 RV32M MDU (`414,351` params; `d=128, h=4, d_ff=352, L_body=2, T=8`, 18 outer cycles) | [`python/lainv/model/`](python/lainv/model/) |
| **Inference Engine** | RTX 2060 SUPER (`sm_75`): PyTorch Eager FP32 `20.75 ms/win` (`136.4 IPS`) → Native CUDA v2 W8A16 `1.465 ms/win` (`1,930.8 IPS` on `quicksort.elf`, `2,249.2 IPS` on `isa_torture.elf`, **`14.16×` speedup**, `0` shadow mismatches) | [`docs/lain_v_infer_opt_report.md`](docs/lain_v_infer_opt_report.md) |
| **NAVI OS on Neural CPU** | `6/6` real CUDA neural acceptance runs (`905,425` windows, `2,857,531` retired instructions, `4,410` MDU ops, `0` shadow mismatches) + `14/14` reference runs: persistent `NAVIFS01` FS, dynamic PIE ELF loader, background `httpd.elf` with live HTML reload | [`docs/navios_acceptance_report.md`](docs/navios_acceptance_report.md) |
| **Mechanistic Interpretability** | 12 causal experiments + Residual SAE / FFN Transcoder / CLT + Tuned Lens / DLA / EAP-IG / Path Patching / Boundless DAS / Jacobian spectrum / CPU microarchitecture emergence (`24` raw JSONs, `10` SVG/PDF figure pairs) | [`docs/lain_v_mech_interp_report.md`](docs/lain_v_mech_interp_report.md) |
| **Lain-V Observatory** | Tauri 2 + React 19 + Three.js (WebGPU / WebGL2) VM runner, window time-travel debugger, 2.5D neural slot & attention inspector, and interactive head-ablation / loop-override intervention lab | [`apps/observatory/`](apps/observatory/), [`crates/lainv-observatory/`](crates/lainv-observatory/) |

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
|  Guest Software (Compiled to RV32I / RV32IM ELF32)                          |
|  - NAVI OS Kernel (Rust no_std, cooperative async, NAVIFS01, ELF PIE loader)|
|  - NAVI Apps: httpd.elf, chat.elf, queens.elf, life.elf, calc.elf, hello.elf|
|  - Bare-metal C demos & OI benchmarks (examples/, examples/net/, examples/oi)|
+--------------------------------------+--------------------------------------+
                                       | MMIO & Architectural State (x0..x31, RAM)
+--------------------------------------v--------------------------------------+
|  Rust Virtual SoC (crates/lainv-soc, crates/lainv-cli, crates/lainv-cuda)   |
|  - Configurable RAM (default 2 MiB), UART, Timer, Event Controller (idle    |
|    pause), VirtBlockDevice, Virtual Ethernet NIC + UserNetBridge / PCAP     |
|  - Execution Backends:                                                      |
|      1. Deterministic Reference RV32IM Core (ref)                           |
|      2. Native CUDA C++ Engines (cuda-fp16, cuda-w8a16, *-v2, cuda-gpuvm-*) |
|      3. PyTorch Reference / Observatory Probe Backend (python/lainv/)       |
+--------------------------------------+--------------------------------------+
                                       | HTTP / WebSocket + On-Demand Probe
+--------------------------------------v--------------------------------------+
|  Lain-V Observatory (crates/lainv-observatory + apps/observatory)           |
|  - Run Console, 4-Lane & 2.5D Neural Core Inspector, Causal Intervention    |
|    Lab, and Execution Timeline Replay                                       |
+-----------------------------------------------------------------------------+
```

## Quickstart

### Prerequisites

- **Rust** toolchain (`cargo`, `rustc`) + `riscv32im-unknown-none-elf` target (`rustup target add riscv32im-unknown-none-elf`) for building NAVI OS
- **LLVM / Clang** (`clang`, `ld.lld`, `llvm-objdump`, `llvm-readelf`, `llvm-strip`) for bare-metal C examples and NAVI OS ELF auditing
- **Python >= 3.11** (plus PyTorch for neural training/probing; `matplotlib` for regenerating research figures)
- **Node.js + `pnpm`** for building/running Lain-V Observatory
- **NVIDIA CUDA 12 (`libnvrtc.so.12`)** (optional, required only for native CUDA neural backends)

### 1. Build & Run Bare-Metal C Examples (Reference Backend)

No trained weights or GPU are required to verify the SoC, CLI, and bare-metal RV32I/RV32IM toolchain:

```bash
# Build bare-metal RV32I examples (hello, fib, quicksort, sieve, isa_torture)
./examples/build.sh

# Build the Rust CLI runner
cargo build --release --bin lainv-cli

# Execute on the deterministic Rust reference SoC
./target/release/lainv-cli examples/build/quicksort.elf
./target/release/lainv-cli examples/build/isa_torture.elf
```

### 2. Build & Boot NAVI OS

```bash
# Build navi_kernel.elf, 6 RV32IM PIE apps, and pack navios/build/navios_disk.img
./navios/build_navios.sh

# Run non-interactive showcase on the Reference backend
./navios/run_navios.sh --backend ref --demo

# Or launch an interactive UART shell (forwards guest HTTP port 80 -> 127.0.0.1:18080)
./navios/run_navios.sh --backend ref --interactive --port 18080
```

Inside the NAVI Shell, you can run `help`, `uname`, `ls /bin`, `run /bin/queens.elf 8`, or launch the background web server with `run /bin/httpd.elf &` and fetch it from the host via `curl --noproxy '*' http://127.0.0.1:18080/`.

### 3. Launch Lain-V Observatory

```bash
pnpm --dir apps/observatory install
pnpm --dir apps/observatory build

# Web mode (Chromium / WebGPU or WebGL2)
./apps/observatory/run_observatory.sh --mode web

# Or Tauri 2 desktop app
./apps/observatory/run_observatory.sh --mode tauri
```

### 4. Run on Real Neural Backends (PyTorch / Native CUDA)

Once trained checkpoints are placed under `runs/` (see [Model Weights & Training](#model-weights--training)):

```bash
# PyTorch W=4 neural CPU (+ optional Radix-4 MDU) with Shadow verification
PYTHONPATH=python .venv/bin/python -m lainv.run_elf_w4 \
  --ckpt runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt \
  --mdu-ckpt runs/rv32m_mdu_rad4_d128_h4_l2_t8_polish4k/best_slim.pt \
  --elf examples/build/quicksort.elf \
  --stop-on-mismatch

# Export FP16 / W8A16 binary packs for the native Rust+CUDA engine
PYTHONPATH=python .venv/bin/python -m lainv.export_fast \
  --cpu-ckpt runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt \
  --mdu-ckpt runs/rv32m_mdu_rad4_d128_h4_l2_t8_polish4k/best_slim.pt \
  --out-dir runs/exported_fast \
  --quant fp16 w8a16

# Boot NAVI OS on the native CUDA W8A16 v2 engine with strict shadow checking
./navios/run_navios.sh --backend cuda-w8a16-v2 --demo
```

## Running Tests

```bash
# Rust workspace (SoC, CUDA FFI/pack tests, CLI, Observatory server)
cargo test --workspace

# NAVI OS host-side unit tests (filesystem, ABI, SDK, apps)
cargo test --manifest-path navios/navi-fs/Cargo.toml
cargo test --manifest-path navios/navi-abi/Cargo.toml
cargo test --manifest-path navios/navi-sdk/Cargo.toml --lib --tests
cargo test --manifest-path navios/apps/Cargo.toml --lib

# Python model, MDU, SoC, and Observatory probe tests
PYTHONPATH=python .venv/bin/pytest -v

# Observatory frontend typecheck and production build
pnpm --dir apps/observatory typecheck
pnpm --dir apps/observatory build

# NAVI OS end-to-end Reference acceptance suite (14 scenarios)
python3 navios/tests/run_acceptance.py
```

## Repository Layout

| Path | Description |
| :--- | :--- |
| [`crates/lainv-soc/`](crates/lainv-soc/) | Rust RV32IM reference core, 2 MiB SoC, UART/Timer/Event/Disk/NIC devices, `LVCP0001` checkpoints, training data generator |
| [`crates/lainv-cuda/`](crates/lainv-cuda/) | Native CUDA C++ kernels (`cpu_w4.cu`, `cpu_w4_gpuvm.cu`, `mdu_radix4.cu`), NVRTC loader, and Rust GPU-VM driver |
| [`crates/lainv-cli/`](crates/lainv-cli/) | Standalone VM runner supporting `ref`, `cuda-{fp16,w8a16}[-v2]`, and `cuda-gpuvm-*` backends |
| [`crates/lainv-py/`](crates/lainv-py/) | PyO3 bindings exposing the Rust SoC and datagen to Python (`lainv._soc`) |
| [`crates/lainv-observatory/`](crates/lainv-observatory/) | Observatory HTTP/WebSocket session engine and PyTorch probe bridge |
| [`python/lainv/`](python/lainv/) | PyTorch `W=1`/`W=4` neural CPU and Radix-4 MDU architectures, trainers, ELF runners, weight exporter, Observatory probe |
| [`navios/`](navios/) | Custom `no_std` RV32IM OS (`navi-kernel`, `navi-fs`, `navifs-mkfs`, `navi-abi`, `navi-macros`, `navi-sdk`, 6 PIE `apps`, tests) |
| [`apps/observatory/`](apps/observatory/) | Tauri 2 + React 19 + Three.js desktop/web Observatory frontend |
| [`examples/`](examples/) | Bare-metal RV32I/RV32IM C demos, OI benchmarks (`examples/oi/`), and standalone network daemon (`examples/net/`) |
| [`research/mech_interp/`](research/mech_interp/) | Mechanistic interpretability scripts, 24 raw JSON datasets, and 10 SVG/PDF vector figure pairs |
| [`research/infer_opt/`](research/infer_opt/) | Inference optimization benchmark scripts, raw JSON measurements, and 4 SVG/PDF vector figure pairs |
| [`scripts/`](scripts/) | Reproducible training scripts (`run_train_*.sh`) and OI evaluation / X-ray probing utilities |
| [`docs/`](docs/) | Detailed technical reports and developer guides (written in Chinese) |

## Documentation & Research Reports

All reports under `docs/` are written in Chinese and linked directly to raw JSON measurements and vector figures in the repository:

- **NAVI OS Architecture**: [`docs/navios_architecture.md`](docs/navios_architecture.md)
- **NAVI OS Application Development Guide**: [`docs/navios_app_dev_guide.md`](docs/navios_app_dev_guide.md)
- **NAVI OS Acceptance Report (Reference & Neural CUDA)**: [`docs/navios_acceptance_report.md`](docs/navios_acceptance_report.md)
- **Mechanistic Interpretability Report**: [`docs/lain_v_mech_interp_report.md`](docs/lain_v_mech_interp_report.md)
- **Inference Optimization & Benchmark Report**: [`docs/lain_v_infer_opt_report.md`](docs/lain_v_infer_opt_report.md)

## Model Weights & Training

Trained model weights (`.pt`) and exported binary packs (`.bin`) are excluded via `.gitignore` to keep the Git repository lightweight. Expected checkpoint locations for the default scripts:

- `runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt` — Frozen 4-wide RV32I neural core
- `runs/rv32m_mdu_rad4_d128_h4_l2_t8_polish4k/best_slim.pt` — Frozen Radix-4 RV32M neural MDU
- `runs/exported_fast/lainv_{w4,mdu}_{fp16,w8a16}.bin` — Exported packs for `lainv-cli` CUDA backends

To train from scratch on an NVIDIA GPU, see the training pipeline scripts in [`scripts/`](scripts/) (`run_train_w4.sh` → `run_train_w4_ft.sh` → `run_train_w4_polish.sh` → `run_train_w4_hamming.sh` → `run_train_w4_brnofwd.sh`, and `run_train_mdu.sh` for the MDU).

## License

MIT — see [`LICENSE`](LICENSE).
