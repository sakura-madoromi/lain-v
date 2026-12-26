#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::Arc;

use tauri::State;

struct BackendPortState {
    port: Arc<AtomicU16>,
}

#[tauri::command]
fn get_backend_port(state: State<'_, BackendPortState>) -> u16 {
    state.port.load(Ordering::Relaxed)
}

fn resolve_repo_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("LAINV_REPO_ROOT") {
        let p = PathBuf::from(env_root);
        if p.exists() {
            return p;
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(root) = manifest_dir.ancestors().nth(3) {
        if root.join("Cargo.toml").exists() {
            return root.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn main() {
    let repo_root = resolve_repo_root();
    let preferred_port: u16 = std::env::var("LAINV_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(18765);

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");

    let bound_port = rt.block_on(async move {
        match lainv_observatory::server::start_server(repo_root.clone(), preferred_port).await {
            Ok((addr, _handle)) => addr.port(),
            Err(_) => {
                // Fallback to ephemeral loopback port if preferred port is busy
                let (addr, _handle) =
                    lainv_observatory::server::start_server(repo_root, 0)
                        .await
                        .expect("failed to start embedded lainv-observatory backend");
                addr.port()
            }
        }
    });

    eprintln!("[lainv-observatory-desktop] embedded server listening on http://127.0.0.1:{bound_port}");

    let port_state = BackendPortState {
        port: Arc::new(AtomicU16::new(bound_port)),
    };

    tauri::Builder::default()
        .manage(port_state)
        .invoke_handler(tauri::generate_handler![get_backend_port])
        .run(tauri::generate_context!())
        .expect("error while running Lain-V Observatory");
}
