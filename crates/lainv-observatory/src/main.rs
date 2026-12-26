use std::path::PathBuf;

use lainv_observatory::{detect_repo_root, start_server};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut port: u16 = 18765;
    let mut repo_root: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --port"))?;
                port = val.parse()?;
            }
            "--repo-root" => {
                let val = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --repo-root"))?;
                repo_root = Some(PathBuf::from(val));
            }
            "-h" | "--help" => {
                println!(
                    "Usage: lainv-observatory-server [--port <PORT>] [--repo-root <PATH>]\n\
                     Default port: 18765 (binds strictly to 127.0.0.1)"
                );
                return Ok(());
            }
            other => {
                anyhow::bail!("unknown argument: {other}");
            }
        }
    }

    let root = repo_root.unwrap_or_else(detect_repo_root);
    let (addr, server_task) = start_server(root.clone(), port).await?;
    println!(
        "[lainv-observatory] listening on http://{addr} (repo_root={})",
        root.display()
    );

    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            println!("[lainv-observatory] shutting down");
        }
        _ = server_task => {}
    }
    Ok(())
}
