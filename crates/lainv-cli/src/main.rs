use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::process;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use lainv_cuda::{
    CudaContext, GpuResidentVmEngine, LainVMduCudaEngine, LainVW4CudaEngine, QuantMode,
};
#[cfg(target_os = "linux")]
use lainv_soc::LinuxTapBackend;
use lainv_soc::{
    ClockMode, NetBackend, PcapTapWrapper, ReferenceMduBackend, ScriptedNetBackend, Soc,
    UartRxHandle, UserNetBridge, UserNetConfig, VirtBlockDevice, BACKEND_ID_CUDA_FP16,
    BACKEND_ID_CUDA_GPUVM_FP16, BACKEND_ID_CUDA_GPUVM_W8A16, BACKEND_ID_CUDA_W8A16,
    BACKEND_ID_REF, BLK_CMD_ADDR, BLK_CMD_FLUSH, BLK_SECTOR_SIZE, DEFAULT_NAVI_RAM_SIZE, RAM_SIZE,
};

const HELP_TEXT: &str = "\
Usage: lainv-cli [<elf-path>] [OPTIONS]

Backends / Modes:
  (default)                      Run exact Rust RV32I/M reference SoC
  --backend <name>               Select backend: ref (reference/rust), cuda-fp16 (cuda/cuda-w16a16),
                                 cuda-w8a16, cuda-fp16-v2, cuda-w8a16-v2, cuda-gpuvm-fp16,
                                 cuda-gpuvm-w8a16
  --cuda-w4 <w4.bin>             Run pure-Rust Native CUDA W=4 Neural CPU (zero Python!)
  --cuda-mdu <mdu.bin>           Attach pure-Rust Native CUDA Radix-4 Neural MDU (RV32IM)
  --burst-k <K>                  Max GPU-resident windows per launch for cuda-gpuvm-* (default: 64)

Memory & Storage:
  --ram-mb <MB>                  Guest linear RAM size in MiB (default: 64 KiB, or 2 MiB with --disk)
  --ram-kb <KB>                  Guest linear RAM size in KiB
  --disk <path>                  Attach persistent virtual block device image (512 B sectors)
  --disk-readonly                Open --disk in read-only mode

UART Console:
  --uart-script <path>           Feed script bytes from file into UART RX (sets EOF unless kept open)
  --uart-cmd <cmds>              Feed command string into UART RX (supports \\n, \\r, \\t, \\\\, \\0, \\e)
  --uart-stdin                   Forward raw host stdin bytes to UART RX on a background thread
  --uart-live                    Stream guest UART TX bytes directly to stdout as emitted
                                 (auto-enabled with --uart-stdin/--uart-script/--uart-cmd/--disk)
  --uart-keep-open               Do not signal UART RX EOF after --uart-script/--uart-cmd
  --uart-log <path>              Save exact raw guest UART TX byte stream to file

Clock & Checkpoints:
  --virtual-clock <insts_per_ms> Use deterministic Virtual clock instead of host WallClock
  --checkpoint-save <path>       Save binary SocCheckpoint snapshot when run finishes
  --checkpoint-load <path>       Load binary SocCheckpoint snapshot (may be used without an ELF)

Network:
  --net-selftest                 Attach deterministic ScriptedNetBackend (ARP/ICMP/UDP/TCP+HTTP)
  --net-http <addr:port>         Attach UserNetBridge HTTP TCP listener (no sudo required)
  --net-udp <addr:port>          Attach UserNetBridge UDP listener (no sudo required)
  --net-ping <N>                 Send N initial ARP+ICMP ping probes via UserNetBridge
  --net-tcp-timeout-s <secs>     UserNetBridge TCP/HTTP timeout in seconds (default: 30 ref, 240 cuda)
  --net-tap <ifname>             Attach Linux raw TAP backend (Linux only, requires permissions)
  --pcap-out <file.pcap>         Capture bidirectional raw Ethernet frames to libpcap file

Options:
  --elf <path>                   Explicit ELF32 RISC-V executable path (same as positional arg)
  --max-cycles N                 Max cycles / windows; 0 = unlimited/daemon mode (default: 200000)
  --no-skip-zero                 Disable lossless MDU leading/trailing zero skip
  --no-shadow                    Disable Rust shadow verification
  --stop-on-mismatch             Halt immediately on first shadow mismatch
  --trace-out <path.jsonl>       Write cycle/window trace JSONL
  --quiet-uart                   Suppress UART output on stdout (still writes --uart-log if set)
  -h, --help                     Show this help message";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendChoice {
    Ref,
    CudaAuto,
    CudaFp16,
    CudaW8A16,
    CudaFp16V2,
    CudaW8A16V2,
    CudaGpuVmFp16,
    CudaGpuVmW8A16,
}

impl BackendChoice {
    fn is_v2_single(self) -> bool {
        matches!(self, Self::CudaFp16V2 | Self::CudaW8A16V2)
    }

    fn is_gpuvm(self) -> bool {
        matches!(self, Self::CudaGpuVmFp16 | Self::CudaGpuVmW8A16)
    }
}

#[derive(Debug, Clone)]
struct CliConfig {
    elf_path: Option<String>,
    backend: BackendChoice,
    backend_explicit: bool,
    cuda_w4: Option<String>,
    cuda_mdu: Option<String>,
    burst_k: usize,
    ram_bytes: usize,
    ram_explicit: bool,
    disk_path: Option<String>,
    disk_readonly: bool,
    uart_script: Option<String>,
    uart_cmd: Option<String>,
    uart_stdin: bool,
    uart_live_explicit: bool,
    uart_keep_open: bool,
    uart_log: Option<String>,
    quiet_uart: bool,
    virtual_clock_ipm: Option<u64>,
    checkpoint_save: Option<String>,
    checkpoint_load: Option<String>,
    net_selftest: bool,
    net_http: Option<String>,
    net_udp: Option<String>,
    net_ping: Option<usize>,
    net_tcp_timeout_s: Option<u64>,
    net_tap: Option<String>,
    pcap_out: Option<String>,
    max_cycles: usize,
    enable_skip_zero: bool,
    shadow_check: bool,
    stop_on_mismatch: bool,
    trace_out: Option<String>,
}

impl CliConfig {
    fn net_enabled(&self) -> bool {
        self.net_selftest
            || self.net_http.is_some()
            || self.net_udp.is_some()
            || self.net_ping.is_some()
            || self.net_tap.is_some()
    }

    fn use_user_net(&self) -> bool {
        self.net_http.is_some() || self.net_udp.is_some() || self.net_ping.is_some()
    }

    fn resolve_tcp_timeout(&self) -> Duration {
        match self.net_tcp_timeout_s {
            Some(secs) => Duration::from_secs(secs),
            None if self.backend != BackendChoice::Ref => Duration::from_secs(240),
            None => Duration::from_secs(30),
        }
    }

    fn live_uart(&self) -> bool {
        if self.quiet_uart {
            return false;
        }
        self.uart_live_explicit
            || self.uart_stdin
            || self.uart_script.is_some()
            || self.uart_cmd.is_some()
            || self.disk_path.is_some()
    }

    fn use_window_ref(&self) -> bool {
        self.net_enabled()
            || self.max_cycles == 0
            || self.backend_explicit
            || self.ram_explicit
            || self.disk_path.is_some()
            || self.uart_script.is_some()
            || self.uart_cmd.is_some()
            || self.uart_stdin
            || self.uart_live_explicit
            || self.uart_log.is_some()
            || self.virtual_clock_ipm.is_some()
            || self.checkpoint_save.is_some()
            || self.checkpoint_load.is_some()
    }
}

fn usage() {
    eprintln!("{HELP_TEXT}");
}

fn take_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String, (i32, String)> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| (2, format!("Missing value for {flag}")))
}

fn parse_backend_name(raw: &str) -> Result<BackendChoice, (i32, String)> {
    match raw.to_ascii_lowercase().as_str() {
        "ref" | "reference" | "rust" => Ok(BackendChoice::Ref),
        "cuda" | "cuda-fp16" | "cuda-w16a16" => Ok(BackendChoice::CudaFp16),
        "cuda-w8a16" => Ok(BackendChoice::CudaW8A16),
        "cuda-fp16-v2" | "cuda-w16a16-v2" => Ok(BackendChoice::CudaFp16V2),
        "cuda-w8a16-v2" => Ok(BackendChoice::CudaW8A16V2),
        "cuda-gpuvm-fp16" | "cuda-gpuvm-w16a16" => Ok(BackendChoice::CudaGpuVmFp16),
        "cuda-gpuvm-w8a16" => Ok(BackendChoice::CudaGpuVmW8A16),
        "pytorch" => Err((
            2,
            "Backend 'pytorch' is served via the lainv-py / Python CLI, not lainv-cli.".into(),
        )),
        _ => Err((
            2,
            format!(
                "Unknown --backend '{raw}'. Supported: ref, cuda-fp16, cuda-w8a16, cuda-fp16-v2, cuda-w8a16-v2, cuda-gpuvm-fp16, cuda-gpuvm-w8a16."
            ),
        )),
    }
}

fn decode_uart_cmd_escapes(raw: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push(b'\n'),
                Some('r') => out.push(b'\r'),
                Some('t') => out.push(b'\t'),
                Some('\\') => out.push(b'\\'),
                Some('0') => out.push(0),
                Some('e') => out.push(0x1b),
                Some(other) => {
                    out.push(b'\\');
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(other.encode_utf8(&mut buf).as_bytes());
                }
                None => out.push(b'\\'),
            }
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

fn resolve_ram_size(
    ram_mb: Option<usize>,
    ram_kb: Option<usize>,
    has_disk: bool,
) -> Result<(usize, bool), (i32, String)> {
    match (ram_mb, ram_kb) {
        (Some(_), Some(_)) => Err((2, "Options --ram-mb and --ram-kb are mutually exclusive.".into())),
        (Some(mb), None) => {
            if mb == 0 {
                return Err((2, "Invalid --ram-mb '0': must be >= 1.".into()));
            }
            let bytes = mb
                .checked_mul(1024 * 1024)
                .ok_or_else(|| (2, format!("Invalid --ram-mb '{mb}': size overflow.")))?;
            Ok((bytes, true))
        }
        (None, Some(kb)) => {
            if kb == 0 {
                return Err((2, "Invalid --ram-kb '0': must be >= 1.".into()));
            }
            let bytes = kb
                .checked_mul(1024)
                .ok_or_else(|| (2, format!("Invalid --ram-kb '{kb}': size overflow.")))?;
            Ok((bytes, true))
        }
        (None, None) => {
            let default_bytes = if has_disk {
                DEFAULT_NAVI_RAM_SIZE
            } else {
                RAM_SIZE
            };
            Ok((default_bytes, false))
        }
    }
}

fn parse_cli_args(args: &[String]) -> Result<Option<CliConfig>, (i32, String)> {
    if args.len() < 2 {
        return Err((2, String::new()));
    }
    if args[1] == "-h" || args[1] == "--help" {
        return Ok(None);
    }

    let mut elf_path: Option<String> = None;
    let mut backend_opt: Option<BackendChoice> = None;
    let mut cuda_w4: Option<String> = None;
    let mut cuda_mdu: Option<String> = None;
    let mut burst_k_opt: Option<usize> = None;
    let mut ram_mb: Option<usize> = None;
    let mut ram_kb: Option<usize> = None;
    let mut disk_path: Option<String> = None;
    let mut disk_readonly = false;
    let mut uart_script: Option<String> = None;
    let mut uart_cmd: Option<String> = None;
    let mut uart_stdin = false;
    let mut uart_live_explicit = false;
    let mut uart_keep_open = false;
    let mut uart_log: Option<String> = None;
    let mut quiet_uart = false;
    let mut virtual_clock_ipm: Option<u64> = None;
    let mut checkpoint_save: Option<String> = None;
    let mut checkpoint_load: Option<String> = None;
    let mut net_selftest = false;
    let mut net_http: Option<String> = None;
    let mut net_udp: Option<String> = None;
    let mut net_ping: Option<usize> = None;
    let mut net_tcp_timeout_s: Option<u64> = None;
    let mut net_tap: Option<String> = None;
    let mut pcap_out: Option<String> = None;
    let mut max_cycles: usize = 200_000;
    let mut enable_skip_zero = true;
    let mut shadow_check = true;
    let mut stop_on_mismatch = false;
    let mut trace_out: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => return Ok(None),
            "--elf" => {
                let p = take_arg(args, &mut i, "--elf")?;
                if elf_path.is_some() {
                    return Err((2, "Multiple ELF paths specified.".into()));
                }
                elf_path = Some(p);
            }
            "--backend" => {
                let raw = take_arg(args, &mut i, "--backend")?;
                backend_opt = Some(parse_backend_name(&raw)?);
            }
            "--cuda-w4" => {
                cuda_w4 = Some(take_arg(args, &mut i, "--cuda-w4")?);
            }
            "--cuda-mdu" => {
                cuda_mdu = Some(take_arg(args, &mut i, "--cuda-mdu")?);
            }
            "--burst-k" => {
                let raw = take_arg(args, &mut i, "--burst-k")?;
                let k = raw
                    .parse::<usize>()
                    .map_err(|e| (2, format!("Invalid --burst-k '{raw}': {e}")))?;
                if k == 0 {
                    return Err((2, "Invalid --burst-k '0': must be >= 1.".into()));
                }
                burst_k_opt = Some(k);
            }
            "--ram-mb" => {
                let raw = take_arg(args, &mut i, "--ram-mb")?;
                ram_mb = Some(
                    raw.parse::<usize>()
                        .map_err(|e| (2, format!("Invalid --ram-mb '{raw}': {e}")))?,
                );
            }
            "--ram-kb" => {
                let raw = take_arg(args, &mut i, "--ram-kb")?;
                ram_kb = Some(
                    raw.parse::<usize>()
                        .map_err(|e| (2, format!("Invalid --ram-kb '{raw}': {e}")))?,
                );
            }
            "--disk" => {
                disk_path = Some(take_arg(args, &mut i, "--disk")?);
            }
            "--disk-readonly" => {
                disk_readonly = true;
            }
            "--uart-script" => {
                uart_script = Some(take_arg(args, &mut i, "--uart-script")?);
            }
            "--uart-cmd" => {
                uart_cmd = Some(take_arg(args, &mut i, "--uart-cmd")?);
            }
            "--uart-stdin" => {
                uart_stdin = true;
            }
            "--uart-live" => {
                uart_live_explicit = true;
            }
            "--uart-keep-open" => {
                uart_keep_open = true;
            }
            "--uart-log" => {
                uart_log = Some(take_arg(args, &mut i, "--uart-log")?);
            }
            "--virtual-clock" => {
                let raw = take_arg(args, &mut i, "--virtual-clock")?;
                let ipm = raw
                    .parse::<u64>()
                    .map_err(|e| (2, format!("Invalid --virtual-clock '{raw}': {e}")))?;
                if ipm == 0 {
                    return Err((2, "Invalid --virtual-clock '0': insts_per_ms must be >= 1.".into()));
                }
                virtual_clock_ipm = Some(ipm);
            }
            "--checkpoint-save" => {
                checkpoint_save = Some(take_arg(args, &mut i, "--checkpoint-save")?);
            }
            "--checkpoint-load" => {
                checkpoint_load = Some(take_arg(args, &mut i, "--checkpoint-load")?);
            }
            "--max-cycles" => {
                let raw = take_arg(args, &mut i, "--max-cycles")?;
                max_cycles = raw
                    .parse::<usize>()
                    .map_err(|e| (2, format!("Invalid --max-cycles '{raw}': {e}")))?;
            }
            "--trace-out" => {
                trace_out = Some(take_arg(args, &mut i, "--trace-out")?);
            }
            "--net-selftest" => {
                net_selftest = true;
            }
            "--net-http" => {
                net_http = Some(take_arg(args, &mut i, "--net-http")?);
            }
            "--net-udp" => {
                net_udp = Some(take_arg(args, &mut i, "--net-udp")?);
            }
            "--net-ping" => {
                let raw = take_arg(args, &mut i, "--net-ping")?;
                net_ping = Some(
                    raw.parse::<usize>()
                        .map_err(|e| (2, format!("Invalid --net-ping '{raw}': {e}")))?,
                );
            }
            "--net-tcp-timeout-s" => {
                let raw = take_arg(args, &mut i, "--net-tcp-timeout-s")?;
                let secs = raw
                    .parse::<u64>()
                    .map_err(|e| (2, format!("Invalid --net-tcp-timeout-s '{raw}': {e}")))?;
                if secs == 0 {
                    return Err((2, "Invalid --net-tcp-timeout-s '0': must be >= 1.".into()));
                }
                net_tcp_timeout_s = Some(secs);
            }
            "--net-tap" => {
                net_tap = Some(take_arg(args, &mut i, "--net-tap")?);
            }
            "--pcap-out" => {
                pcap_out = Some(take_arg(args, &mut i, "--pcap-out")?);
            }
            "--no-skip-zero" => {
                enable_skip_zero = false;
            }
            "--no-shadow" => {
                shadow_check = false;
            }
            "--stop-on-mismatch" => {
                stop_on_mismatch = true;
            }
            "--quiet-uart" => {
                quiet_uart = true;
            }
            other if other.starts_with('-') => {
                return Err((2, format!("Unknown argument: {other}")));
            }
            positional => {
                if elf_path.is_some() {
                    return Err((2, format!("Unexpected extra positional argument: {positional}")));
                }
                elf_path = Some(positional.to_string());
            }
        }
        i += 1;
    }

    if elf_path.is_none() && checkpoint_load.is_none() {
        return Err((2, "Missing <elf-path> (or --checkpoint-load <path>).".into()));
    }
    if disk_readonly && disk_path.is_none() {
        return Err((2, "Error: --disk-readonly requires --disk <path>.".into()));
    }
    if uart_live_explicit && quiet_uart {
        return Err((2, "Error: --uart-live and --quiet-uart are mutually exclusive.".into()));
    }

    let backend_explicit = backend_opt.is_some();
    let backend = match backend_opt {
        Some(BackendChoice::Ref) => {
            if cuda_w4.is_some() {
                return Err((
                    2,
                    "Error: --backend ref cannot be combined with --cuda-w4.".into(),
                ));
            }
            BackendChoice::Ref
        }
        Some(
            choice @ (BackendChoice::CudaFp16
            | BackendChoice::CudaW8A16
            | BackendChoice::CudaFp16V2
            | BackendChoice::CudaW8A16V2
            | BackendChoice::CudaGpuVmFp16
            | BackendChoice::CudaGpuVmW8A16),
        ) => {
            if cuda_w4.is_none() {
                return Err((
                    2,
                    "Error: CUDA backend requires --cuda-w4 <w4.bin>.".into(),
                ));
            }
            choice
        }
        Some(BackendChoice::CudaAuto) => BackendChoice::CudaAuto,
        None => {
            if cuda_w4.is_some() {
                BackendChoice::CudaAuto
            } else {
                BackendChoice::Ref
            }
        }
    };

    if burst_k_opt.is_some() && !backend.is_gpuvm() {
        return Err((
            2,
            "Error: --burst-k is only valid with --backend cuda-gpuvm-fp16 or cuda-gpuvm-w8a16."
                .into(),
        ));
    }
    if trace_out.is_some() && backend.is_gpuvm() {
        return Err((
            2,
            "Error: --trace-out is not supported with --backend cuda-gpuvm-* (use cuda-fp16-v2 or cuda-w8a16-v2 for trace JSONL)."
                .into(),
        ));
    }
    let burst_k = burst_k_opt.unwrap_or(64);

    let use_user_net = net_http.is_some() || net_udp.is_some() || net_ping.is_some();
    if net_tcp_timeout_s.is_some() && !use_user_net {
        return Err((
            2,
            "Error: --net-tcp-timeout-s requires UserNetBridge (--net-http, --net-udp, or --net-ping)."
                .into(),
        ));
    }
    let net_backend_count =
        usize::from(net_selftest) + usize::from(use_user_net) + usize::from(net_tap.is_some());
    if net_backend_count > 1 {
        return Err((
            2,
            "Error: network backends are mutually exclusive (--net-selftest, --net-http/--net-udp/--net-ping, --net-tap).".into(),
        ));
    }
    if net_backend_count == 0 && pcap_out.is_some() {
        return Err((
            2,
            "Error: --pcap-out requires a network backend (--net-selftest, --net-http, --net-udp, --net-ping, or --net-tap).".into(),
        ));
    }

    let (ram_bytes, ram_explicit) = resolve_ram_size(ram_mb, ram_kb, disk_path.is_some())?;

    Ok(Some(CliConfig {
        elf_path,
        backend,
        backend_explicit,
        cuda_w4,
        cuda_mdu,
        burst_k,
        ram_bytes,
        ram_explicit,
        disk_path,
        disk_readonly,
        uart_script,
        uart_cmd,
        uart_stdin,
        uart_live_explicit,
        uart_keep_open,
        uart_log,
        quiet_uart,
        virtual_clock_ipm,
        checkpoint_save,
        checkpoint_load,
        net_selftest,
        net_http,
        net_udp,
        net_ping,
        net_tcp_timeout_s,
        net_tap,
        pcap_out,
        max_cycles,
        enable_skip_zero,
        shadow_check,
        stop_on_mismatch,
        trace_out,
    }))
}

fn wrap_pcap_if_requested<B: NetBackend + 'static>(
    backend: B,
    pcap_out: Option<&str>,
) -> Box<dyn NetBackend> {
    match pcap_out {
        Some(path) => {
            let wrapped = PcapTapWrapper::new(backend, path).unwrap_or_else(|e| {
                eprintln!("Failed to open PCAP output {path}: {e}");
                process::exit(1);
            });
            Box::new(wrapped)
        }
        None => Box::new(backend),
    }
}

fn print_net_summary(soc: &Soc, pcap_out: Option<&str>) {
    let pcap_info = pcap_out
        .map(|p| format!(" pcap={p}"))
        .unwrap_or_default();
    println!(
        "[Lain-V Net] backend={} rx_pkts={} tx_pkts={}{}",
        soc.nic.backend().name(),
        soc.nic.rx_pkts,
        soc.nic.tx_pkts,
        pcap_info
    );
    if let Some(summary) = soc.nic.backend_summary() {
        for line in summary.lines() {
            println!("{line}");
        }
    }
    if let Some(err) = soc.nic.last_tx_error() {
        eprintln!("[Lain-V Net] TX error: {err}");
    }
}

fn write_trace_jsonl<T>(path: &str, trace: &[T], encode: impl Fn(&T) -> String) {
    let mut buf = String::new();
    for snap in trace {
        buf.push_str(&encode(snap));
        buf.push('\n');
    }
    fs::write(path, buf).unwrap_or_else(|e| {
        eprintln!("Failed to write trace jsonl {path}: {e}");
        process::exit(1);
    });
}

fn resolve_cuda_backend_id(choice: BackendChoice, actual: QuantMode) -> Result<u32, String> {
    match (choice, actual) {
        (BackendChoice::CudaAuto, QuantMode::Fp16) => Ok(BACKEND_ID_CUDA_FP16),
        (BackendChoice::CudaAuto, QuantMode::W8A16) => Ok(BACKEND_ID_CUDA_W8A16),
        (BackendChoice::CudaFp16 | BackendChoice::CudaFp16V2, QuantMode::Fp16) => {
            Ok(BACKEND_ID_CUDA_FP16)
        }
        (BackendChoice::CudaW8A16 | BackendChoice::CudaW8A16V2, QuantMode::W8A16) => {
            Ok(BACKEND_ID_CUDA_W8A16)
        }
        (BackendChoice::CudaGpuVmFp16, QuantMode::Fp16) => Ok(BACKEND_ID_CUDA_GPUVM_FP16),
        (BackendChoice::CudaGpuVmW8A16, QuantMode::W8A16) => Ok(BACKEND_ID_CUDA_GPUVM_W8A16),
        (BackendChoice::CudaFp16 | BackendChoice::CudaFp16V2 | BackendChoice::CudaGpuVmFp16, QuantMode::W8A16) => Err(format!(
            "Requested {:?} FP16 backend, but loaded weight pack quant_mode is W8A16.",
            choice
        )),
        (BackendChoice::CudaW8A16 | BackendChoice::CudaW8A16V2 | BackendChoice::CudaGpuVmW8A16, QuantMode::Fp16) => Err(format!(
            "Requested {:?} W8A16 backend, but loaded weight pack quant_mode is Fp16.",
            choice
        )),
        (BackendChoice::Ref, _) => Err("Internal error: Ref backend passed to CUDA resolver.".into()),
    }
}

fn format_kib(bytes: u64) -> String {
    if bytes % 1024 == 0 {
        format!("{}", bytes / 1024)
    } else {
        format!("{:.1}", (bytes as f64) / 1024.0)
    }
}

fn format_margin_suffix_labeled(soc: &Soc, unmasked: bool) -> String {
    let q16 = soc.min_margin_q16();
    if q16 == i32::MAX {
        String::new()
    } else if unmasked {
        format!(" min_margin_unmasked={:.4}", (q16 as f64) / 65536.0)
    } else {
        format!(" min_margin={:.4}", (q16 as f64) / 65536.0)
    }
}

fn format_margin_suffix(soc: &Soc) -> String {
    format_margin_suffix_labeled(soc, false)
}

fn format_shutdown_suffix(soc: &Soc) -> String {
    soc.shutdown_code()
        .map(|c| format!(" shutdown_code={c}"))
        .unwrap_or_default()
}

fn spawn_uart_stdin_thread(rx: UartRxHandle) {
    thread::Builder::new()
        .name("lainv-uart-stdin".into())
        .spawn(move || {
            let stdin = io::stdin();
            let mut handle = stdin.lock();
            let mut buf = [0u8; 256];
            loop {
                match handle.read(&mut buf) {
                    Ok(0) => {
                        rx.set_eof();
                        break;
                    }
                    Ok(n) => {
                        rx.push(&buf[..n]);
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        rx.set_eof();
                        break;
                    }
                }
            }
        })
        .unwrap_or_else(|e| {
            eprintln!("Failed to spawn UART stdin thread: {e}");
            process::exit(1);
        });
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let cfg = match parse_cli_args(&args) {
        Ok(Some(c)) => c,
        Ok(None) => {
            usage();
            process::exit(0);
        }
        Err((code, msg)) => {
            if !msg.is_empty() {
                eprintln!("{msg}");
            }
            usage();
            process::exit(code);
        }
    };

    let mut soc = Soc::with_ram_size(cfg.ram_bytes);

    if let Some(ref disk_path) = cfg.disk_path {
        let dev = VirtBlockDevice::open_file(disk_path, cfg.disk_readonly).unwrap_or_else(|e| {
            eprintln!("Failed to open disk image '{disk_path}': {e}");
            process::exit(1);
        });
        let sectors = dev.num_sectors();
        let size_bytes = (sectors as u64) * (BLK_SECTOR_SIZE as u64);
        let mode = if dev.is_readonly() { "ro" } else { "rw" };
        soc.attach_block_device(dev);
        println!(
            "[Lain-V Disk] path={disk_path} sectors={sectors} size_kib={} mode={mode}",
            format_kib(size_bytes)
        );
        let _ = io::stdout().flush();
    }

    let mut entry: u32 = 0;
    if let Some(ref elf_path) = cfg.elf_path {
        let bytes = fs::read(elf_path).unwrap_or_else(|e| {
            eprintln!("Failed to read {elf_path}: {e}");
            process::exit(1);
        });
        entry = soc.load_elf(&bytes).unwrap_or_else(|e| {
            eprintln!("Failed to load ELF: {e}");
            process::exit(1);
        });
    }

    if let Some(ref cp_path) = cfg.checkpoint_load {
        soc.load_checkpoint(cp_path).unwrap_or_else(|e| {
            eprintln!("Failed to load checkpoint '{cp_path}': {e}");
            process::exit(1);
        });
        entry = soc.pc;
        println!(
            "[Lain-V Checkpoint] loaded={cp_path} pc=0x{:08x} ram_kib={} cycles={} windows={} mdu_ops={}",
            soc.pc,
            format_kib(soc.ram_len() as u64),
            soc.cycles,
            soc.windows_executed,
            soc.mdu_ops_executed
        );
        let _ = io::stdout().flush();
    }

    if let Some(insts_per_ms) = cfg.virtual_clock_ipm {
        soc.set_clock_mode(ClockMode::Virtual { insts_per_ms });
        println!("[Lain-V Clock] mode=virtual insts_per_ms={insts_per_ms}");
        let _ = io::stdout().flush();
    }

    if cfg.ram_explicit || cfg.disk_path.is_some() {
        println!(
            "[Lain-V RAM] size_kib={} bytes={}",
            format_kib(soc.ram_len() as u64),
            soc.ram_len()
        );
        let _ = io::stdout().flush();
    }

    if cfg.net_selftest {
        let backend = wrap_pcap_if_requested(ScriptedNetBackend::new(), cfg.pcap_out.as_deref());
        soc.attach_net_backend(backend);
    } else if cfg.use_user_net() {
        let initial_pings = cfg.net_ping.unwrap_or(0);
        let tcp_timeout = cfg.resolve_tcp_timeout();
        let net_cfg = UserNetConfig {
            http_bind: cfg.net_http.clone(),
            udp_bind: cfg.net_udp.clone(),
            initial_pings,
            tcp_timeout,
            ..Default::default()
        };
        let bridge = UserNetBridge::new(net_cfg).unwrap_or_else(|e| {
            eprintln!("Failed to start UserNetBridge: {e}");
            process::exit(1);
        });
        let http_str = bridge
            .http_local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|| "disabled".into());
        let udp_str = bridge
            .udp_local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|| "disabled".into());
        let backend = wrap_pcap_if_requested(bridge, cfg.pcap_out.as_deref());
        soc.attach_net_backend(backend);
        if initial_pings > 0 {
            println!(
                "[Lain-V Net] listening http={http_str} udp={udp_str} ping={initial_pings} tcp_timeout_s={}",
                tcp_timeout.as_secs()
            );
        } else {
            println!(
                "[Lain-V Net] listening http={http_str} udp={udp_str} tcp_timeout_s={}",
                tcp_timeout.as_secs()
            );
        }
        let _ = io::stdout().flush();
    } else if let Some(ref ifname) = cfg.net_tap {
        #[cfg(target_os = "linux")]
        {
            let tap = LinuxTapBackend::open(ifname).unwrap_or_else(|e| {
                eprintln!("Failed to open Linux TAP interface '{ifname}': {e}");
                process::exit(1);
            });
            let actual_if = tap.ifname().to_string();
            let backend = wrap_pcap_if_requested(tap, cfg.pcap_out.as_deref());
            soc.attach_net_backend(backend);
            println!("[Lain-V Net] listening tap={actual_if}");
            let _ = io::stdout().flush();
        }
        #[cfg(not(target_os = "linux"))]
        {
            eprintln!("Error: --net-tap is only supported on Linux (got '{ifname}').");
            process::exit(1);
        }
    }

    let mut pushed_static_uart = false;
    if let Some(ref script_path) = cfg.uart_script {
        let bytes = fs::read(script_path).unwrap_or_else(|e| {
            eprintln!("Failed to read --uart-script '{script_path}': {e}");
            process::exit(1);
        });
        soc.push_uart_rx(&bytes);
        pushed_static_uart = true;
    }
    if let Some(ref cmd_raw) = cfg.uart_cmd {
        let bytes = decode_uart_cmd_escapes(cmd_raw);
        soc.push_uart_rx(&bytes);
        pushed_static_uart = true;
    }
    if cfg.uart_stdin {
        spawn_uart_stdin_thread(soc.uart_rx_handle());
    } else if pushed_static_uart && !cfg.uart_keep_open {
        soc.set_uart_eof();
    }

    let live_uart = cfg.live_uart();
    let uart_last_was_nl = Arc::new(AtomicBool::new(true));
    let uart_emitted_any = Arc::new(AtomicBool::new(false));
    if live_uart {
        let last_nl = Arc::clone(&uart_last_was_nl);
        let emitted = Arc::clone(&uart_emitted_any);
        soc.set_uart_tx_hook(move |b| {
            let mut out = io::stdout().lock();
            let _ = out.write_all(&[b]);
            let _ = out.flush();
            emitted.store(true, Ordering::Relaxed);
            last_nl.store(b == b'\n', Ordering::Relaxed);
        });
    }

    let elf_label = cfg
        .elf_path
        .as_deref()
        .or(cfg.checkpoint_load.as_deref())
        .unwrap_or("<none>");
    let start_cycles = soc.cycles;
    let net_enabled = cfg.net_enabled();

    let exit_code = if let Some(ref w4_path) = cfg.cuda_w4 {
        let t_init = Instant::now();
        let ctx = Arc::new(CudaContext::new(0).unwrap_or_else(|e| {
            eprintln!("CUDA init failed: {e}");
            process::exit(1);
        }));
        let mut mdu_eng = cfg.cuda_mdu.as_ref().map(|p| {
            LainVMduCudaEngine::load(ctx.clone(), p, cfg.enable_skip_zero).unwrap_or_else(|e| {
                eprintln!("Failed to load MDU CUDA engine from {p}: {e}");
                process::exit(1);
            })
        });

        let (label, quant_mode, grid_blocks, init_ms, outcome, elapsed, launch_info) =
            if cfg.backend.is_gpuvm() || cfg.backend.is_v2_single() {
                let burst_cap = if cfg.backend.is_gpuvm() {
                    cfg.burst_k
                } else {
                    1
                };
                let mut gpu_eng =
                    GpuResidentVmEngine::load_recommended(ctx.clone(), w4_path, soc.ram_len(), burst_cap)
                        .unwrap_or_else(|e| {
                            eprintln!("Failed to load GpuResidentVmEngine from {w4_path}: {e}");
                            process::exit(1);
                        });
                let backend_id = resolve_cuda_backend_id(cfg.backend, gpu_eng.quant_mode)
                    .unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        process::exit(2);
                    });
                soc.set_backend_id(backend_id);
                let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
                let qm = gpu_eng.quant_mode;
                let gb = gpu_eng.grid_blocks();

                let t_run = Instant::now();
                let (outcome, extra) = if cfg.backend.is_gpuvm() {
                    let mut ref_mdu = ReferenceMduBackend;
                    let (out, launches) = if let Some(ref mut mdu) = mdu_eng {
                        gpu_eng.run_soc(
                            &mut soc,
                            mdu,
                            cfg.max_cycles,
                            cfg.burst_k,
                            cfg.shadow_check,
                            cfg.stop_on_mismatch,
                            true,
                            false,
                        )
                    } else {
                        gpu_eng.run_soc(
                            &mut soc,
                            &mut ref_mdu,
                            cfg.max_cycles,
                            cfg.burst_k,
                            cfg.shadow_check,
                            cfg.stop_on_mismatch,
                            true,
                            false,
                        )
                    }
                    .unwrap_or_else(|e| {
                        eprintln!("GPU-resident VM execution failed: {e}");
                        process::exit(1);
                    });
                    for _ in 0..out.shadow_mismatches {
                        soc.record_shadow_mismatch();
                    }
                    if let Some(margin) = gpu_eng.last_min_margin() {
                        soc.update_min_margin(margin);
                    }
                    (
                        out,
                        format!(" launches={launches} burst_k={}", cfg.burst_k),
                    )
                } else {
                    let (out, trace) = if let Some(ref mut mdu) = mdu_eng {
                        soc.run_window_loop_with_mdu(
                            &mut gpu_eng,
                            mdu,
                            cfg.max_cycles,
                            cfg.shadow_check,
                            cfg.stop_on_mismatch,
                            cfg.trace_out.is_some(),
                        )
                    } else {
                        soc.run_window_loop(
                            &mut gpu_eng,
                            cfg.max_cycles,
                            cfg.shadow_check,
                            cfg.stop_on_mismatch,
                            cfg.trace_out.is_some(),
                        )
                    };
                    if let Some(ref path) = cfg.trace_out {
                        write_trace_jsonl(path, &trace, |s| serde_json::to_string(s).unwrap());
                    }
                    (out, String::new())
                };
                let elapsed = t_run.elapsed().as_secs_f64();
                let lbl = if cfg.backend.is_gpuvm() {
                    "Rust+CUDA-GPUVM"
                } else {
                    "Rust+CUDA-v2"
                };
                (lbl, qm, gb, init_ms, outcome, elapsed, extra)
            } else {
                let mut cpu_eng =
                    LainVW4CudaEngine::load(ctx.clone(), w4_path).unwrap_or_else(|e| {
                        eprintln!("Failed to load W=4 CUDA engine from {w4_path}: {e}");
                        process::exit(1);
                    });
                let backend_id = resolve_cuda_backend_id(cfg.backend, cpu_eng.quant_mode)
                    .unwrap_or_else(|e| {
                        eprintln!("Error: {e}");
                        process::exit(2);
                    });
                soc.set_backend_id(backend_id);
                let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
                let qm = cpu_eng.quant_mode;
                let gb = cpu_eng.grid_blocks();

                let t_run = Instant::now();
                let (outcome, trace) = if let Some(ref mut mdu) = mdu_eng {
                    soc.run_window_loop_with_mdu(
                        &mut cpu_eng,
                        mdu,
                        cfg.max_cycles,
                        cfg.shadow_check,
                        cfg.stop_on_mismatch,
                        cfg.trace_out.is_some(),
                    )
                } else {
                    soc.run_window_loop(
                        &mut cpu_eng,
                        cfg.max_cycles,
                        cfg.shadow_check,
                        cfg.stop_on_mismatch,
                        cfg.trace_out.is_some(),
                    )
                };
                let elapsed = t_run.elapsed().as_secs_f64();
                if let Some(ref path) = cfg.trace_out {
                    write_trace_jsonl(path, &trace, |s| serde_json::to_string(s).unwrap());
                }
                ("Rust+CUDA", qm, gb, init_ms, outcome, elapsed, String::new())
            };

        if live_uart
            && uart_emitted_any.load(Ordering::Relaxed)
            && !uart_last_was_nl.load(Ordering::Relaxed)
        {
            println!();
        }

        let win_s = outcome.windows as f64 / elapsed.max(1e-9);
        let run_insts = outcome.retired_insts.saturating_sub(start_cycles);
        let ips = run_insts as f64 / elapsed.max(1e-9);
        let ms_per_win = (elapsed * 1e3) / outcome.windows.max(1) as f64;
        let mdu_info = if let Some(ref mdu) = mdu_eng {
            let avg_c = mdu.total_cycles as f64 / mdu.total_ops.max(1) as f64;
            format!(
                " mdu={:?}(ops={}, avg_cyc={:.2}/18)",
                mdu.quant_mode, mdu.total_ops, avg_c
            )
        } else {
            String::new()
        };
        let margin_suffix = format_margin_suffix_labeled(&soc, cfg.backend.is_gpuvm());
        println!(
            "[Lain-V {label} {:?}] elf={} gpu='{}' grid={} init={:.1}ms backend_id={} | \
             windows={} (cpu={} mdu_ops={}) cycles={} ipc={:.2} | \
             wall_s={:.3} ({:.3} ms/win, {:.0} win/s, ips={:.0}) | \
             halted={} final_pc=0x{:08x} a0={} shadow_mismatches={} idle_pauses={} idle_ms={}{}{}{}{}",
            quant_mode,
            elf_label,
            ctx.device_name,
            grid_blocks,
            init_ms,
            soc.backend_id(),
            outcome.windows,
            outcome.cpu_windows,
            outcome.mdu_ops,
            outcome.retired_insts,
            outcome.ipc,
            elapsed,
            ms_per_win,
            win_s,
            ips,
            outcome.halted,
            outcome.final_pc,
            outcome.regs[10] as i32,
            outcome.shadow_mismatches,
            soc.idle_pauses(),
            soc.idle_ms(),
            margin_suffix,
            format_shutdown_suffix(&soc),
            launch_info,
            mdu_info
        );
        if let Some(ref mm) = outcome.first_mismatch {
            eprintln!("FIRST MISMATCH: {mm:?}");
        }
        if let Some(ref err) = outcome.runtime_error {
            eprintln!("RUNTIME ERROR: {err}");
        }
        if !live_uart && !cfg.quiet_uart && !outcome.uart_output.is_empty() {
            println!("--- UART OUTPUT ---");
            print!("{}", outcome.uart_output);
            if !outcome.uart_output.ends_with('\n') {
                println!();
            }
        }
        if net_enabled {
            print_net_summary(&soc, cfg.pcap_out.as_deref());
        }
        let net_failed =
            soc.nic.backend_passed() == Some(false) || soc.nic.last_tx_error().is_some();
        if outcome.shadow_mismatches > 0
            || outcome.runtime_error.is_some()
            || !outcome.halted
            || net_failed
        {
            1
        } else {
            0
        }
    } else if cfg.use_window_ref() {
        soc.set_backend_id(BACKEND_ID_REF);
        let t_run = Instant::now();
        let (outcome, trace) = soc.run_reference_window(cfg.max_cycles, cfg.trace_out.is_some());
        let elapsed = t_run.elapsed().as_secs_f64();

        if live_uart
            && uart_emitted_any.load(Ordering::Relaxed)
            && !uart_last_was_nl.load(Ordering::Relaxed)
        {
            println!();
        }
        if let Some(ref path) = cfg.trace_out {
            write_trace_jsonl(path, &trace, |s| serde_json::to_string(s).unwrap());
        }

        let run_insts = outcome.retired_insts.saturating_sub(start_cycles);
        let ips = run_insts as f64 / elapsed.max(1e-9);
        println!(
            "[Lain-V Rust Reference SoC W=4] entry=0x{entry:08x} backend_id={} | \
             windows={} (cpu={} mdu_ops={}) cycles={} ipc={:.2} | \
             wall_s={:.3} ips={:.0} | \
             halted={} final_pc=0x{:08x} a0={} shadow_mismatches={} idle_pauses={} idle_ms={}{}{}",
            soc.backend_id(),
            outcome.windows,
            outcome.cpu_windows,
            outcome.mdu_ops,
            outcome.retired_insts,
            outcome.ipc,
            elapsed,
            ips,
            outcome.halted,
            outcome.final_pc,
            outcome.regs[10] as i32,
            outcome.shadow_mismatches,
            soc.idle_pauses(),
            soc.idle_ms(),
            format_margin_suffix(&soc),
            format_shutdown_suffix(&soc)
        );
        if let Some(ref mm) = outcome.first_mismatch {
            eprintln!("FIRST MISMATCH: {mm:?}");
        }
        if let Some(ref err) = outcome.runtime_error {
            eprintln!("RUNTIME ERROR: {err}");
        }
        if !live_uart && !cfg.quiet_uart && !outcome.uart_output.is_empty() {
            println!("--- UART OUTPUT ---");
            print!("{}", outcome.uart_output);
            if !outcome.uart_output.ends_with('\n') {
                println!();
            }
        }
        if net_enabled {
            print_net_summary(&soc, cfg.pcap_out.as_deref());
        }
        let net_failed =
            soc.nic.backend_passed() == Some(false) || soc.nic.last_tx_error().is_some();
        if outcome.shadow_mismatches > 0
            || outcome.runtime_error.is_some()
            || !outcome.halted
            || net_failed
        {
            1
        } else {
            0
        }
    } else {
        soc.set_backend_id(BACKEND_ID_REF);
        let (outcome, trace) = soc
            .run_reference(cfg.max_cycles, cfg.trace_out.is_some())
            .unwrap_or_else(|e| {
                eprintln!("Execution failed: {e}");
                process::exit(1);
            });

        if let Some(ref path) = cfg.trace_out {
            write_trace_jsonl(path, &trace, |s| serde_json::to_string(s).unwrap());
        }

        println!(
            "[Lain-V Rust Reference SoC] entry=0x{entry:08x} cycles={} final_pc=0x{:08x} a0={}",
            outcome.cycles, outcome.final_pc, outcome.regs[10] as i32
        );
        if !cfg.quiet_uart && !outcome.uart_output.is_empty() {
            println!("--- UART OUTPUT ---");
            print!("{}", outcome.uart_output);
            if !outcome.uart_output.ends_with('\n') {
                println!();
            }
        }
        0
    };

    if let Some(ref log_path) = cfg.uart_log {
        fs::write(log_path, &soc.uart_buf).unwrap_or_else(|e| {
            eprintln!("Failed to write --uart-log '{log_path}': {e}");
            process::exit(1);
        });
    }

    if let Some(ref cp_path) = cfg.checkpoint_save {
        soc.save_checkpoint(cp_path).unwrap_or_else(|e| {
            eprintln!("Failed to save checkpoint '{cp_path}': {e}");
            process::exit(1);
        });
        println!(
            "[Lain-V Checkpoint] saved={cp_path} pc=0x{:08x} cycles={} windows={} mdu_ops={}",
            soc.pc, soc.cycles, soc.windows_executed, soc.mdu_ops_executed
        );
    }

    if soc.block.is_present() && !soc.block.is_readonly() {
        if let Some(Err(e)) = soc.block.write_reg_u32(BLK_CMD_ADDR, BLK_CMD_FLUSH) {
            eprintln!("[Lain-V Disk] flush error: {e}");
        } else if soc.block.has_error() {
            eprintln!(
                "[Lain-V Disk] flush completed with err_code={}",
                soc.block.err_code()
            );
        }
    }

    drop(soc);
    if exit_code != 0 {
        process::exit(exit_code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn svec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn legacy_invocation_keeps_64k_and_single_cycle_default() {
        let cfg = parse_cli_args(&svec(&["lainv-cli", "examples/build/hello.elf"]))
            .unwrap()
            .unwrap();
        assert_eq!(cfg.elf_path.as_deref(), Some("examples/build/hello.elf"));
        assert_eq!(cfg.ram_bytes, RAM_SIZE);
        assert!(!cfg.live_uart());
        assert!(!cfg.use_window_ref());
        assert_eq!(cfg.max_cycles, 200_000);
    }

    #[test]
    fn disk_defaults_ram_to_2mib_and_enables_live_uart() {
        let cfg = parse_cli_args(&svec(&[
            "lainv-cli",
            "kernel.elf",
            "--disk",
            "navios_disk.img",
            "--disk-readonly",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(cfg.ram_bytes, DEFAULT_NAVI_RAM_SIZE);
        assert!(cfg.disk_readonly);
        assert!(cfg.live_uart());
        assert!(cfg.use_window_ref());
    }

    #[test]
    fn explicit_ram_flags_override_default() {
        let cfg_mb = parse_cli_args(&svec(&["lainv-cli", "k.elf", "--disk", "d.img", "--ram-mb", "4"]))
            .unwrap()
            .unwrap();
        assert_eq!(cfg_mb.ram_bytes, 4 * 1024 * 1024);

        let cfg_kb = parse_cli_args(&svec(&["lainv-cli", "k.elf", "--ram-kb", "2048"]))
            .unwrap()
            .unwrap();
        assert_eq!(cfg_kb.ram_bytes, 2 * 1024 * 1024);

        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--ram-mb", "2", "--ram-kb", "2048"])).is_err());
        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--ram-mb", "0"])).is_err());
    }

    #[test]
    fn checkpoint_load_allows_omitting_elf() {
        let cfg = parse_cli_args(&svec(&[
            "lainv-cli",
            "--checkpoint-load",
            "snap.lvcp",
            "--uart-cmd",
            "help\\n",
            "--virtual-clock",
            "500",
        ]))
        .unwrap()
        .unwrap();
        assert!(cfg.elf_path.is_none());
        assert_eq!(cfg.checkpoint_load.as_deref(), Some("snap.lvcp"));
        assert_eq!(cfg.virtual_clock_ipm, Some(500));
        assert!(cfg.use_window_ref());
        assert!(cfg.live_uart());
    }

    #[test]
    fn quiet_uart_suppresses_auto_live_but_conflicts_with_explicit_live() {
        let cfg = parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--disk",
            "d.img",
            "--quiet-uart",
            "--uart-log",
            "out.log",
        ]))
        .unwrap()
        .unwrap();
        assert!(!cfg.live_uart());
        assert_eq!(cfg.uart_log.as_deref(), Some("out.log"));

        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--uart-live", "--quiet-uart"])).is_err());
    }

    #[test]
    fn decode_uart_escapes() {
        assert_eq!(
            decode_uart_cmd_escapes("ls\\nstatus\\t\\r\\0\\\\\\e\\q"),
            b"ls\nstatus\t\r\0\\\x1b\\q"
        );
        assert_eq!(decode_uart_cmd_escapes("trailing\\"), b"trailing\\");
    }

    #[test]
    fn backend_resolution_and_validation() {
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaAuto, QuantMode::Fp16).unwrap(),
            BACKEND_ID_CUDA_FP16
        );
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaAuto, QuantMode::W8A16).unwrap(),
            BACKEND_ID_CUDA_W8A16
        );
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaW8A16, QuantMode::W8A16).unwrap(),
            BACKEND_ID_CUDA_W8A16
        );
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaFp16V2, QuantMode::Fp16).unwrap(),
            BACKEND_ID_CUDA_FP16
        );
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaW8A16V2, QuantMode::W8A16).unwrap(),
            BACKEND_ID_CUDA_W8A16
        );
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaGpuVmFp16, QuantMode::Fp16).unwrap(),
            BACKEND_ID_CUDA_GPUVM_FP16
        );
        assert_eq!(
            resolve_cuda_backend_id(BackendChoice::CudaGpuVmW8A16, QuantMode::W8A16).unwrap(),
            BACKEND_ID_CUDA_GPUVM_W8A16
        );
        assert!(resolve_cuda_backend_id(BackendChoice::CudaFp16, QuantMode::W8A16).is_err());
        assert!(resolve_cuda_backend_id(BackendChoice::CudaW8A16, QuantMode::Fp16).is_err());
        assert!(resolve_cuda_backend_id(BackendChoice::CudaFp16V2, QuantMode::W8A16).is_err());
        assert!(resolve_cuda_backend_id(BackendChoice::CudaGpuVmW8A16, QuantMode::Fp16).is_err());

        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--backend", "cuda-w8a16"])).is_err());
        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--backend", "cuda-fp16-v2"])).is_err());
        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--backend", "cuda-w8a16-v2"])).is_err());
        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "ref",
            "--cuda-w4",
            "w4.bin"
        ]))
        .is_err());
        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-gpuvm-w8a16"
        ]))
        .is_err());

        let gpuvm_default = parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-gpuvm-w8a16",
            "--cuda-w4",
            "w4.bin",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(gpuvm_default.backend, BackendChoice::CudaGpuVmW8A16);
        assert_eq!(gpuvm_default.burst_k, 64);

        let gpuvm_k = parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-gpuvm-fp16",
            "--cuda-w4",
            "w4.bin",
            "--burst-k",
            "256",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(gpuvm_k.backend, BackendChoice::CudaGpuVmFp16);
        assert_eq!(gpuvm_k.burst_k, 256);

        let v2 = parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-w8a16-v2",
            "--cuda-w4",
            "w4.bin",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(v2.backend, BackendChoice::CudaW8A16V2);

        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-gpuvm-w8a16",
            "--cuda-w4",
            "w4.bin",
            "--burst-k",
            "0"
        ]))
        .is_err());
        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-w8a16-v2",
            "--cuda-w4",
            "w4.bin",
            "--burst-k",
            "32"
        ]))
        .is_err());
        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "k.elf",
            "--backend",
            "cuda-gpuvm-fp16",
            "--cuda-w4",
            "w4.bin",
            "--trace-out",
            "t.jsonl"
        ]))
        .is_err());
        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--disk-readonly"])).is_err());
        assert!(parse_cli_args(&svec(&["lainv-cli", "k.elf", "--virtual-clock", "0"])).is_err());
    }

    #[test]
    fn net_http_and_disk_and_uart_flags_compose() {
        let cfg = parse_cli_args(&svec(&[
            "lainv-cli",
            "navios.elf",
            "--disk",
            "disk.img",
            "--net-http",
            "127.0.0.1:18080",
            "--uart-script",
            "boot.sh",
            "--uart-stdin",
            "--pcap-out",
            "cap.pcap",
            "--max-cycles",
            "0",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(cfg.ram_bytes, DEFAULT_NAVI_RAM_SIZE);
        assert!(cfg.net_enabled());
        assert!(cfg.uart_stdin);
        assert_eq!(cfg.max_cycles, 0);
        assert!(cfg.live_uart());
        assert_eq!(cfg.resolve_tcp_timeout(), Duration::from_secs(30));
    }

    #[test]
    fn tcp_timeout_defaults_by_backend_and_accepts_override() {
        let cuda_default = parse_cli_args(&svec(&[
            "lainv-cli",
            "navios.elf",
            "--backend",
            "cuda-w8a16",
            "--cuda-w4",
            "w4.bin",
            "--net-http",
            "127.0.0.1:18080",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(cuda_default.resolve_tcp_timeout(), Duration::from_secs(240));

        let auto_cuda = parse_cli_args(&svec(&[
            "lainv-cli",
            "navios.elf",
            "--cuda-w4",
            "w4.bin",
            "--net-http",
            "127.0.0.1:18080",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(auto_cuda.resolve_tcp_timeout(), Duration::from_secs(240));

        let override_ref = parse_cli_args(&svec(&[
            "lainv-cli",
            "navios.elf",
            "--net-http",
            "127.0.0.1:18080",
            "--net-tcp-timeout-s",
            "120",
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(override_ref.resolve_tcp_timeout(), Duration::from_secs(120));

        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "navios.elf",
            "--net-http",
            "127.0.0.1:18080",
            "--net-tcp-timeout-s",
            "0",
        ]))
        .is_err());
        assert!(parse_cli_args(&svec(&[
            "lainv-cli",
            "navios.elf",
            "--net-tcp-timeout-s",
            "180",
        ]))
        .is_err());
    }
}
