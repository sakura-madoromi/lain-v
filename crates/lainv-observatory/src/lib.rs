//! Lain-V Observatory: Rust VM debugger session, breakpoints, 65k history ring,
//! LRU checkpoints, Python ROCm probe bridge, and Axum loopback HTTP/WebSocket server.

pub mod breakpoints;
pub mod history;
pub mod probe_bridge;
pub mod server;
pub mod session;

pub use breakpoints::{
    compute_raw_metrics, window_has_mdu, Breakpoint, BreakpointEvalContext, BreakpointHit,
    BreakpointKind, BreakpointManager,
};
pub use history::{
    CheckpointMeta, CheckpointStore, HistoryEntry, HistoryFilter, HistoryPage, MinimapBucket,
    WindowHistoryRing, DEFAULT_HISTORY_CAPACITY, MAX_CHECKPOINTS,
};
pub use probe_bridge::{
    detect_repo_root, parse_window_response_flexible, ProbeBridge, ProbeStatus,
    DEFAULT_PROBE_CKPT, DEFAULT_PROBE_SCRIPT,
};
pub use server::{build_router, start_server};
pub use session::{
    discover_presets, BackendKind, LoadRequest, ObservatoryHandle, ObservatorySession, PresetInfo,
    SessionStateSnapshot, StepResult, WsEvent,
};
