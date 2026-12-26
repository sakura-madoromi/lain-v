//! Persistent async subprocess bridge to `python/lainv/observatory_probe.py`.
//!
//! Wire protocol:
//! - Request (stdin): 1 UTF-8 JSON line `{ "id": u64, "method": "...", "params": ... }\n`
//! - Response (stdout): 1 UTF-8 JSON header line
//!   `{ "id": u64, "ok": bool, "binary_len": usize, "result": ..., "error": ... }\n`
//!   immediately followed by exactly `binary_len` raw bytes.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use lainv_soc::{MemOp, WindowRequest, WindowResponse, WINDOW_WIDTH};

pub const DEFAULT_PROBE_SCRIPT: &str = "python/lainv/observatory_probe.py";
pub const DEFAULT_PROBE_CKPT: &str = "runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeStatus {
    pub ready: bool,
    pub running: bool,
    pub error: Option<String>,
    pub info: Option<Value>,
    pub python_path: String,
    pub script_path: String,
    pub ckpt_path: String,
    pub recent_stderr: Vec<String>,
}

struct BridgeProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

struct BridgeState {
    next_id: u64,
    ready: bool,
    error: Option<String>,
    info: Option<Value>,
    proc: Option<BridgeProcess>,
    stderr_tail: Arc<std::sync::Mutex<VecDeque<String>>>,
}

#[derive(Clone)]
pub struct ProbeBridge {
    repo_root: PathBuf,
    python_path: PathBuf,
    script_path: PathBuf,
    ckpt_path: PathBuf,
    device: String,
    inner: Arc<Mutex<BridgeState>>,
}

#[derive(Debug, Deserialize)]
struct RpcHeader {
    id: u64,
    ok: bool,
    #[serde(default)]
    binary_len: usize,
    #[serde(default)]
    result: Value,
    #[serde(default)]
    error: Option<String>,
}

impl ProbeBridge {
    pub fn new(repo_root: PathBuf) -> Self {
        let venv_python = repo_root.join(".venv/bin/python");
        let python_path = if venv_python.exists() {
            venv_python
        } else {
            PathBuf::from("python3")
        };
        let script_path = repo_root.join(DEFAULT_PROBE_SCRIPT);
        let ckpt_path = repo_root.join(DEFAULT_PROBE_CKPT);
        let device = std::env::var("LAINV_PROBE_DEVICE").unwrap_or_else(|_| "auto".to_string());

        Self {
            repo_root,
            python_path,
            script_path,
            ckpt_path,
            device,
            inner: Arc::new(Mutex::new(BridgeState {
                next_id: 1,
                ready: false,
                error: None,
                info: None,
                proc: None,
                stderr_tail: Arc::new(std::sync::Mutex::new(VecDeque::with_capacity(32))),
            })),
        }
    }

    pub fn with_paths(
        repo_root: PathBuf,
        python_path: PathBuf,
        script_path: PathBuf,
        ckpt_path: PathBuf,
        device: String,
    ) -> Self {
        Self {
            repo_root,
            python_path,
            script_path,
            ckpt_path,
            device,
            inner: Arc::new(Mutex::new(BridgeState {
                next_id: 1,
                ready: false,
                error: None,
                info: None,
                proc: None,
                stderr_tail: Arc::new(std::sync::Mutex::new(VecDeque::with_capacity(32))),
            })),
        }
    }

    pub async fn status(&self) -> ProbeStatus {
        let st = self.inner.lock().await;
        let stderr_lines = st
            .stderr_tail
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default();
        ProbeStatus {
            ready: st.ready,
            running: st.proc.is_some(),
            error: st.error.clone(),
            info: st.info.clone(),
            python_path: self.python_path.display().to_string(),
            script_path: self.script_path.display().to_string(),
            ckpt_path: self.ckpt_path.display().to_string(),
            recent_stderr: stderr_lines,
        }
    }

    fn spawn_locked(&self, st: &mut BridgeState) -> Result<(), String> {
        if !self.script_path.exists() {
            let msg = format!("probe script not found: {}", self.script_path.display());
            st.ready = false;
            st.error = Some(msg.clone());
            return Err(msg);
        }
        if !self.ckpt_path.exists() {
            let msg = format!("checkpoint not found: {}", self.ckpt_path.display());
            st.ready = false;
            st.error = Some(msg.clone());
            return Err(msg);
        }

        let pythonpath = format!(
            "{}:{}",
            self.repo_root.join("python").display(),
            self.repo_root.display()
        );
        let mut cmd = Command::new(&self.python_path);
        cmd.arg("-u")
            .arg(&self.script_path)
            .arg("--ckpt")
            .arg(&self.ckpt_path)
            .arg("--device")
            .arg(&self.device)
            .env("PYTHONPATH", pythonpath)
            .current_dir(&self.repo_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|e| {
            let msg = format!(
                "failed to spawn probe worker ({}): {e}",
                self.python_path.display()
            );
            st.ready = false;
            st.error = Some(msg.clone());
            msg
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "probe worker stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "probe worker stdout unavailable".to_string())?;

        if let Some(stderr) = child.stderr.take() {
            let tail = Arc::clone(&st.stderr_tail);
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line).await {
                    if n == 0 {
                        break;
                    }
                    let trimmed = line.trim_end().to_string();
                    if !trimmed.is_empty() {
                        if let Ok(mut q) = tail.lock() {
                            if q.len() >= 32 {
                                q.pop_front();
                            }
                            q.push_back(trimmed);
                        }
                    }
                    line.clear();
                }
            });
        }

        st.proc = Some(BridgeProcess {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        });
        st.error = None;
        Ok(())
    }

    async fn call_raw(&self, method: &str, params: Value) -> Result<(Value, Vec<u8>), String> {
        let mut st = self.inner.lock().await;

        // Restart cleanly if process wasn't started or already exited.
        let need_spawn = match st.proc.as_mut() {
            None => true,
            Some(proc) => match proc.child.try_wait() {
                Ok(Some(exit)) => {
                    let msg = format!("probe worker exited unexpectedly ({exit})");
                    st.proc = None;
                    st.ready = false;
                    st.error = Some(msg);
                    true
                }
                Ok(None) => false,
                Err(_) => {
                    st.proc = None;
                    st.ready = false;
                    true
                }
            },
        };

        if need_spawn {
            self.spawn_locked(&mut st)?;
        }

        let id = st.next_id;
        st.next_id = st.next_id.wrapping_add(1).max(1);

        let payload = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        let mut req_line = serde_json::to_vec(&payload)
            .map_err(|e| format!("failed to serialize probe RPC request: {e}"))?;
        req_line.push(b'\n');

        let res = async {
            let proc = st.proc.as_mut().expect("probe process spawned");
            proc.stdin
                .write_all(&req_line)
                .await
                .map_err(|e| format!("probe stdin write failed: {e}"))?;
            proc.stdin
                .flush()
                .await
                .map_err(|e| format!("probe stdin flush failed: {e}"))?;

            let mut header_line = String::new();
            let read_n = proc
                .stdout
                .read_line(&mut header_line)
                .await
                .map_err(|e| format!("probe stdout header read failed: {e}"))?;
            if read_n == 0 {
                let tail = st
                    .stderr_tail
                    .lock()
                    .map(|q| q.iter().cloned().collect::<Vec<_>>().join(" | "))
                    .unwrap_or_default();
                if tail.is_empty() {
                    return Err("probe worker closed stdout (EOF)".to_string());
                }
                return Err(format!("probe worker closed stdout (EOF): {tail}"));
            }

            let hdr: RpcHeader = serde_json::from_str(header_line.trim()).map_err(|e| {
                format!("invalid probe RPC header JSON ({e}): {}", header_line.trim())
            })?;

            if hdr.id != id {
                return Err(format!(
                    "probe RPC id mismatch: expected {id}, got {}",
                    hdr.id
                ));
            }

            let mut bin = Vec::with_capacity(hdr.binary_len);
            if hdr.binary_len > 0 {
                bin.resize(hdr.binary_len, 0u8);
                proc.stdout
                    .read_exact(&mut bin)
                    .await
                    .map_err(|e| format!("probe binary read ({} B) failed: {e}", hdr.binary_len))?;
            }

            if !hdr.ok {
                return Err(hdr
                    .error
                    .unwrap_or_else(|| format!("probe RPC method '{method}' failed")));
            }
            Ok((hdr.result, bin))
        }
        .await;

        match &res {
            Ok((result, _)) => {
                if method == "ping" {
                    st.ready = true;
                    st.info = Some(result.clone());
                    st.error = None;
                } else {
                    st.ready = true;
                    st.error = None;
                }
            }
            Err(err) => {
                let is_io_fatal = err.contains("EOF")
                    || err.contains("stdin")
                    || err.contains("stdout")
                    || err.contains("binary read")
                    || err.contains("id mismatch");
                if is_io_fatal {
                    st.proc = None;
                    st.ready = false;
                }
                st.error = Some(err.clone());
            }
        }

        res
    }

    pub async fn ping(&self) -> Result<Value, String> {
        let (val, _) = self.call_raw("ping", json!({})).await?;
        Ok(val)
    }

    pub async fn step_neural(
        &self,
        req: &WindowRequest,
    ) -> Result<(WindowResponse, Option<f32>, f64), String> {
        let params = json!({ "request": req });
        let (val, _) = self.call_raw("step_neural", params).await?;
        let resp_val = val
            .get("response")
            .ok_or_else(|| "step_neural result missing 'response' field".to_string())?;
        let resp = parse_window_response_flexible(resp_val)?;
        let min_margin = val
            .get("min_margin")
            .and_then(|v| v.as_f64())
            .map(|f| f as f32);
        let elapsed_ms = val
            .get("elapsed_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        Ok((resp, min_margin, elapsed_ms))
    }

    pub async fn probe_window(&self, params: Value) -> Result<Vec<u8>, String> {
        let (_, bin) = self.call_raw("probe_window", params).await?;
        if bin.is_empty() {
            return Err("probe_window returned empty binary payload".to_string());
        }
        Ok(bin)
    }

    pub async fn probe_dla(&self, params: Value) -> Result<Value, String> {
        let (val, _) = self.call_raw("probe_dla", params).await?;
        Ok(val)
    }

    pub async fn probe_attn_slice(&self, params: Value) -> Result<Vec<u8>, String> {
        let (_, bin) = self.call_raw("probe_attn_slice", params).await?;
        if bin.is_empty() {
            return Err("probe_attn_slice returned empty binary payload".to_string());
        }
        Ok(bin)
    }

    pub async fn shutdown(&self) {
        let mut st = self.inner.lock().await;
        if let Some(mut proc) = st.proc.take() {
            let _ = proc.child.kill().await;
        }
        st.ready = false;
    }
}

/// Parses a `WindowResponse` JSON object from either Rust serde style or Python integer `mem_op` style.
pub fn parse_window_response_flexible(v: &Value) -> Result<WindowResponse, String> {
    if let Ok(exact) = serde_json::from_value::<WindowResponse>(v.clone()) {
        return Ok(exact);
    }

    let obj = v
        .as_object()
        .ok_or_else(|| "WindowResponse must be a JSON object".to_string())?;

    let mut resp = WindowResponse::default();
    resp.alu_out = parse_u32_array(obj.get("alu_out"), "alu_out")?;
    resp.mem_wdata = parse_u32_array(obj.get("mem_wdata"), "mem_wdata")?;
    resp.commit = parse_bool_array(obj.get("commit"), "commit")?;
    resp.rd_we = parse_bool_array(obj.get("rd_we"), "rd_we")?;

    let mem_op_arr = obj
        .get("mem_op")
        .and_then(|x| x.as_array())
        .ok_or_else(|| "missing mem_op array".to_string())?;
    if mem_op_arr.len() != WINDOW_WIDTH {
        return Err(format!("mem_op length {} != {WINDOW_WIDTH}", mem_op_arr.len()));
    }
    for (w, item) in mem_op_arr.iter().enumerate() {
        resp.mem_op[w] = if let Some(n) = item.as_u64() {
            MemOp::from_u8(n as u8)
                .ok_or_else(|| format!("invalid mem_op integer {n} at lane {w}"))?
        } else if let Some(s) = item.as_str() {
            match s.to_ascii_lowercase().as_str() {
                "none" => MemOp::None,
                "lb" => MemOp::Lb,
                "lh" => MemOp::Lh,
                "lw" => MemOp::Lw,
                "lbu" => MemOp::Lbu,
                "lhu" => MemOp::Lhu,
                "sb" => MemOp::Sb,
                "sh" => MemOp::Sh,
                "sw" => MemOp::Sw,
                _ => return Err(format!("invalid mem_op string '{s}' at lane {w}")),
            }
        } else {
            return Err(format!("invalid mem_op value at lane {w}"));
        };
    }

    resp.next_pc = obj
        .get("next_pc")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| "missing next_pc".to_string())? as u32;
    resp.halt = obj.get("halt").and_then(|x| x.as_bool()).unwrap_or(false);

    if let Some(a) = obj.get("alu_out_valid") {
        resp.alu_out_valid = parse_bool_array(Some(a), "alu_out_valid")?;
    }
    if let Some(a) = obj.get("mem_wdata_valid") {
        resp.mem_wdata_valid = parse_bool_array(Some(a), "mem_wdata_valid")?;
    }
    if let Some(a) = obj.get("op_kinds") {
        resp.op_kinds = parse_u8_array(a, "op_kinds")?;
    }
    if let Some(a) = obj.get("has_raw_hazard") {
        resp.has_raw_hazard = parse_bool_array(Some(a), "has_raw_hazard")?;
    }
    if let Some(a) = obj.get("fwd_rs1") {
        resp.fwd_rs1 = parse_u8_array(a, "fwd_rs1")?;
    }
    if let Some(a) = obj.get("fwd_rs2") {
        resp.fwd_rs2 = parse_u8_array(a, "fwd_rs2")?;
    }
    resp.squashed_by_branch = obj
        .get("squashed_by_branch")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);

    Ok(resp)
}

fn parse_u32_array(v: Option<&Value>, name: &str) -> Result<[u32; WINDOW_WIDTH], String> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("missing {name} array"))?;
    if arr.len() != WINDOW_WIDTH {
        return Err(format!("{name} length {} != {WINDOW_WIDTH}", arr.len()));
    }
    let mut out = [0u32; WINDOW_WIDTH];
    for (w, item) in arr.iter().enumerate() {
        out[w] = item
            .as_u64()
            .ok_or_else(|| format!("invalid u32 in {name}[{w}]"))? as u32;
    }
    Ok(out)
}

fn parse_u8_array(v: &Value, name: &str) -> Result<[u8; WINDOW_WIDTH], String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("expected array for {name}"))?;
    if arr.len() != WINDOW_WIDTH {
        return Err(format!("{name} length {} != {WINDOW_WIDTH}", arr.len()));
    }
    let mut out = [0u8; WINDOW_WIDTH];
    for (w, item) in arr.iter().enumerate() {
        out[w] = item
            .as_u64()
            .ok_or_else(|| format!("invalid u8 in {name}[{w}]"))? as u8;
    }
    Ok(out)
}

fn parse_bool_array(v: Option<&Value>, name: &str) -> Result<[bool; WINDOW_WIDTH], String> {
    let arr = v
        .and_then(|x| x.as_array())
        .ok_or_else(|| format!("missing {name} array"))?;
    if arr.len() != WINDOW_WIDTH {
        return Err(format!("{name} length {} != {WINDOW_WIDTH}", arr.len()));
    }
    let mut out = [false; WINDOW_WIDTH];
    for (w, item) in arr.iter().enumerate() {
        out[w] = item
            .as_bool()
            .ok_or_else(|| format!("invalid bool in {name}[{w}]"))?;
    }
    Ok(out)
}

/// Auto-detects the Lain-V repository root directory.
pub fn detect_repo_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("LAINV_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.exists() {
            return p;
        }
    }

    // Walk up from CARGO_MANIFEST_DIR first (useful during dev & tests).
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.parent().and_then(Path::parent) {
        if root.join("python/lainv").exists() || root.join("runs").exists() {
            return root.to_path_buf();
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            if ancestor.join("python/lainv").exists() && ancestor.join("examples").exists() {
                return ancestor.to_path_buf();
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("python/lainv").exists() && ancestor.join("examples").exists() {
                return ancestor.to_path_buf();
            }
        }
    }

    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}
