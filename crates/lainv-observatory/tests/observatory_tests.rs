use std::time::Duration;

use lainv_observatory::{
    detect_repo_root, start_server, BreakpointKind, HistoryFilter, LoadRequest, ObservatorySession,
};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

#[test]
fn test_load_quicksort_breakpoints_history_and_checkpoint_parity() {
    let repo_root = detect_repo_root();
    let mut sess = ObservatorySession::new(repo_root);

    let snap = sess
        .load(LoadRequest {
            preset_id: Some("quicksort".into()),
            elf_path: None,
            disk_path: None,
            ram_mb: None,
            backend: Some("ref".into()),
            net_http_bind: None,
            auto_step_one: Some(false),
        })
        .expect("load quicksort preset");
    assert!(snap.loaded);
    assert_eq!(snap.active_preset.as_deref(), Some("quicksort"));
    assert_eq!(snap.checkpoints.len(), 1);
    assert_eq!(snap.checkpoints[0].label, "boot");

    // Fast-forward to first RAW hazard and verify history entry.
    let (found_raw, raw_step) = sess.fast_forward_raw(500).expect("ff raw");
    assert!(found_raw, "quicksort must hit a RAW hazard within 500 windows");
    let raw_entry = raw_step.unwrap().entry;
    assert!(raw_entry.raw_depth >= 1);

    // Save a mid-run checkpoint right here.
    let mid_cp = sess.save_checkpoint(Some("mid".into()), true);
    let mid_window_idx = mid_cp.window_idx;

    // Set a BranchSquash breakpoint and step until it fires.
    let bp_br = sess
        .breakpoints_mut()
        .add(BreakpointKind::BranchSquash, true);
    let mut hit_br = false;
    for _ in 0..500 {
        let res = sess.step_window_ref().expect("step");
        if let Some(hit) = res.bp_hit {
            assert_eq!(hit.id, bp_br.id);
            assert!(res.entry.response.squashed_by_branch);
            hit_br = true;
            break;
        }
        if res.halted {
            break;
        }
    }
    assert!(hit_br, "quicksort must hit BranchSquash breakpoint");

    // Remove breakpoints and run Run A to halt.
    sess.breakpoints_mut().clear();
    while !sess.is_halted() {
        sess.step_window_ref().expect("run A to halt");
    }
    let snap_a = sess.snapshot();
    assert!(snap_a.halted);
    assert!(snap_a.cycles > 0);
    assert!(!snap_a.uart_output.is_empty());

    // Restore mid-run checkpoint and verify history truncated cleanly.
    let restored = sess.restore_checkpoint(mid_cp.id).expect("restore mid");
    assert_eq!(restored.window_idx, mid_window_idx);
    assert_eq!(restored.history_len, mid_cp.history_len);
    assert!(!restored.halted);

    // Run B to halt and verify bit-exact parity with Run A!
    while !sess.is_halted() {
        sess.step_window_ref().expect("run B to halt");
    }
    let snap_b = sess.snapshot();
    assert_eq!(snap_b.cycles, snap_a.cycles);
    assert_eq!(snap_b.window_idx, snap_a.window_idx);
    assert_eq!(snap_b.pc, snap_a.pc);
    assert_eq!(snap_b.regs, snap_a.regs);
    assert_eq!(snap_b.uart_output, snap_a.uart_output);
    assert_eq!(snap_b.shadow_mismatches, 0);

    // Verify history filtering.
    let raw_page = sess.query_history(HistoryFilter::Raw, 0, 50, true);
    assert!(raw_page.total > 0);
    assert!(raw_page.entries.iter().all(|e| e.raw_depth >= 1));
    assert!(!raw_page.minimap.is_empty());

    let br_page = sess.query_history(HistoryFilter::Branch, 0, 50, true);
    assert!(br_page.total > 0);
    assert!(br_page
        .entries
        .iter()
        .all(|e| e.response.squashed_by_branch));
}

#[test]
fn test_load_navios_uses_temp_disk_and_boots_to_banner() {
    let repo_root = detect_repo_root();
    let master_disk = repo_root.join("navios/build/navios_disk.img");
    let master_meta_before = std::fs::metadata(&master_disk).expect("master disk metadata");
    let master_mtime_before = master_meta_before.modified().expect("mtime");

    let mut sess = ObservatorySession::new(repo_root);
    let snap = sess
        .load(LoadRequest {
            preset_id: Some("navios".into()),
            elf_path: None,
            disk_path: None,
            ram_mb: None,
            backend: Some("ref".into()),
            net_http_bind: None,
            auto_step_one: Some(false),
        })
        .expect("load navios preset");
    assert_eq!(snap.ram_bytes, 2 * 1024 * 1024);

    // Add a UartContains breakpoint for the NAVI OS prompt or banner.
    let _bp_uart = sess.breakpoints_mut().add(
        BreakpointKind::UartContains {
            needle: "NAVI".into(),
        },
        true,
    );
    let mut saw_navi = false;
    for _ in 0..50_000 {
        let res = sess.step_window_ref().expect("step navios");
        if res.bp_hit.is_some() {
            saw_navi = true;
            break;
        }
        if res.halted {
            break;
        }
    }
    let after = sess.snapshot();
    assert!(saw_navi, "expected NAVI OS banner on UART; got: {}", after.uart_output);
    assert!(after.mdu_ops > 0 || after.window_idx > 0);
    assert_eq!(after.shadow_mismatches, 0);

    // Master disk image must remain untouched.
    let master_meta_after = std::fs::metadata(&master_disk).expect("master disk metadata after");
    assert_eq!(master_meta_after.len(), master_meta_before.len());
    assert_eq!(
        master_meta_after.modified().expect("mtime after"),
        master_mtime_before
    );
}

#[test]
fn test_apply_intervention_saves_pre_checkpoint_and_restores_clean() {
    let repo_root = detect_repo_root();
    let mut sess = ObservatorySession::new(repo_root);
    sess.load(LoadRequest {
        preset_id: Some("quicksort".into()),
        elf_path: None,
        disk_path: None,
        ram_mb: None,
        backend: Some("ref".into()),
        net_http_bind: None,
        auto_step_one: Some(false),
    })
    .unwrap();

    // Advance 3 windows.
    for _ in 0..3 {
        sess.step_window_ref().unwrap();
    }
    let clean_before = sess.snapshot();
    let req = clean_before.current_request.unwrap();
    let mut bogus = lainv_soc::step_rv32i_window(&req).unwrap();
    // Flip a bit on lane 0 ALU output if valid, else advance next_pc.
    if bogus.alu_out_valid[0] {
        bogus.alu_out[0] ^= 0x1;
    } else {
        bogus.next_pc = bogus.next_pc.wrapping_add(4);
    }

    let (pre_cp, res) = sess.apply_intervention_response(bogus).unwrap();
    assert!(pre_cp.label.starts_with("pre-intervention"));
    assert_eq!(pre_cp.window_idx, clean_before.window_idx);
    assert!(!res.entry.shadow_diffs.is_empty());
    assert_eq!(sess.snapshot().shadow_mismatches, 1);

    let restored = sess.restore_checkpoint(pre_cp.id).unwrap();
    assert_eq!(restored.window_idx, clean_before.window_idx);
    assert_eq!(restored.pc, clean_before.pc);
    assert_eq!(restored.regs, clean_before.regs);
    assert_eq!(restored.shadow_mismatches, 0);
}

async fn http_req(port: u16, method: &str, path: &str, body: Option<Value>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port))
        .await
        .expect("connect to server");
    let body_str = body.map(|v| v.to_string()).unwrap_or_default();
    let req = if body_str.is_empty() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        )
    } else {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_str}",
            body_str.len()
        )
    };
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await.unwrap();
    let resp_str = String::from_utf8_lossy(&resp).into_owned();
    let (head, body_part) = resp_str.split_once("\r\n\r\n").unwrap_or((&resp_str, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, body_part.to_string())
}

#[tokio::test]
async fn test_http_api_smoke_endpoints() {
    let repo_root = detect_repo_root();
    let (addr, task) = start_server(repo_root, 0).await.expect("start_server");
    let port = addr.port();

    let (st, body) = http_req(port, "GET", "/api/health", None).await;
    assert_eq!(st, 200);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["ok"], true);
    assert_eq!(health["probe_ready"], false);

    let (st, body) = http_req(
        port,
        "POST",
        "/api/load",
        Some(json!({ "preset": "quicksort", "backend": "ref" })),
    )
    .await;
    assert_eq!(st, 200, "load body: {body}");
    let loaded: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(loaded["loaded"], true);
    assert_eq!(loaded["active_preset"], "quicksort");

    let (st, body) = http_req(
        port,
        "POST",
        "/api/control",
        Some(json!({ "action": "fast_raw" })),
    )
    .await;
    assert_eq!(st, 200, "fast_raw body: {body}");
    let after_raw: Value = serde_json::from_str(&body).unwrap();
    assert!(after_raw["window_idx"].as_u64().unwrap() >= 1);

    let (st, body) = http_req(
        port,
        "POST",
        "/api/breakpoints",
        Some(json!({ "action": "add", "kind": { "type": "branch_squash" } })),
    )
    .await;
    assert_eq!(st, 200, "bp body: {body}");
    let bp_val: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(bp_val["breakpoints"].as_array().unwrap().len(), 1);

    let (st, body) = http_req(
        port,
        "POST",
        "/api/control",
        Some(json!({ "action": "run", "max_windows": 1000 })),
    )
    .await;
    assert_eq!(st, 200, "run body: {body}");

    tokio::time::sleep(Duration::from_millis(80)).await;
    let (st, body) = http_req(port, "GET", "/api/state", None).await;
    assert_eq!(st, 200);
    let st_val: Value = serde_json::from_str(&body).unwrap();
    assert!(st_val["window_idx"].as_u64().unwrap() >= 1);

    let (st, body) = http_req(port, "GET", "/api/history?filter=raw&limit=5", None).await;
    assert_eq!(st, 200);
    let hist: Value = serde_json::from_str(&body).unwrap();
    assert!(hist["total"].as_u64().unwrap() >= 1);

    let (st, body) = http_req(
        port,
        "POST",
        "/api/checkpoints/save",
        Some(json!({ "label": "api_snap" })),
    )
    .await;
    assert_eq!(st, 200);
    let saved: Value = serde_json::from_str(&body).unwrap();
    let cps = saved["checkpoints"].as_array().unwrap();
    assert!(cps.len() >= 2);
    let snap_id = cps.last().unwrap()["id"].clone();

    let (st, _body) = http_req(
        port,
        "POST",
        "/api/checkpoints/restore",
        Some(json!({ "id": snap_id.to_string() })),
    )
    .await;
    assert_eq!(st, 200);

    task.abort();
}

#[tokio::test]
async fn test_live_probe_bridge_roundtrip() {
    let repo_root = detect_repo_root();
    let script = repo_root.join("python/lainv/observatory_probe.py");
    let ckpt = repo_root.join("runs/rv32i_w4_d256_h8_l2_t12_brnofwd4k/soup_80_20_slim.pt");
    let py = repo_root.join(".venv/bin/python");
    if !script.exists() || !ckpt.exists() || !py.exists() {
        return;
    }

    let bridge = lainv_observatory::ProbeBridge::new(repo_root.clone());
    let ping = bridge.ping().await.expect("probe ping");
    assert_eq!(ping["ready"], true);

    let mut sess = ObservatorySession::new(repo_root);
    sess.load(LoadRequest {
        preset_id: Some("quicksort".into()),
        elf_path: None,
        disk_path: None,
        ram_mb: None,
        backend: Some("ref".into()),
        net_http_bind: None,
        auto_step_one: Some(false),
    })
    .unwrap();
    let req = sess.fetch_next_request().unwrap();

    // step_neural roundtrip
    let (resp, _margin, elapsed_ms) = bridge.step_neural(&req).await.expect("step_neural");
    let ref_resp = lainv_soc::step_rv32i_window(&req).unwrap();
    assert_eq!(
        lainv_soc::diff_window_response(&resp, &ref_resp),
        Vec::<String>::new(),
        "step_neural must match shadow oracle"
    );
    assert!(elapsed_ms >= 0.0);

    // probe_window LVOP v1 roundtrip
    let lvop = bridge
        .probe_window(json!({
            "window_idx": 0,
            "request": req,
            "precision": "fp32",
            "top_k_attn": 4,
            "attn_threshold": 0.08
        }))
        .await
        .expect("probe_window");
    assert!(lvop.len() > 16);
    assert_eq!(&lvop[0..4], b"LVOP");
    assert_eq!(u32::from_le_bytes([lvop[4], lvop[5], lvop[6], lvop[7]]), 1);
    let hdr_len = u32::from_le_bytes([lvop[8], lvop[9], lvop[10], lvop[11]]) as usize;
    let hdr_json: Value = serde_json::from_slice(&lvop[12..12 + hdr_len]).expect("LVOP JSON header");
    assert_eq!(hdr_json["parity"]["status"], "PARITY_EXACT");

    // probe_dla roundtrip
    let dla = bridge
        .probe_dla(json!({ "request": req, "lane": 0, "bit": 0 }))
        .await
        .expect("probe_dla");
    assert!(dla["recon_err"].as_f64().unwrap() < 1e-4);

    // probe_attn_slice roundtrip
    let slice = bridge
        .probe_attn_slice(json!({ "request": req, "half_step": 2, "kind": "sa", "head": 2 }))
        .await
        .expect("probe_attn_slice");
    assert_eq!(slice.len(), 172 * 172 * 4);

    bridge.shutdown().await;
}
