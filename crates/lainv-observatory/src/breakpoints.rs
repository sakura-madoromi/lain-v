//! Breakpoint definitions, exact intra-window RAW DAG depth analysis, and matching engine.

use serde::{Deserialize, Serialize};

use lainv_soc::{is_rv32m_inst, WindowRequest, WindowResponse, WINDOW_WIDTH};

/// Exact intra-window RAW dependency DAG metrics for a committed window prefix.
///
/// Returns `(max_depth, is_dual_raw)`:
/// - `max_depth` is in `0..=3`:
///   - `0`: no intra-window forwarding among committed lanes
///   - `1`: a single forwarding hop (e.g. `L0 -> L1`)
///   - `2`: a 2-hop chain (e.g. `L0 -> L1 -> L2`)
///   - `3`: a full 3-hop chain (`L0 -> L1 -> L2 -> L3`)
/// - `is_dual_raw` is `true` iff any committed lane forwards *both* `rs1` and `rs2`
///   from earlier lanes in the same window.
pub fn compute_raw_metrics(resp: &WindowResponse) -> (u8, bool) {
    let mut depth = [0u8; WINDOW_WIDTH];
    let mut max_depth = 0u8;
    let mut is_dual_raw = false;

    for w in 0..WINDOW_WIDTH {
        if !resp.commit[w] {
            break;
        }
        let s1 = resp.fwd_rs1[w];
        let s2 = resp.fwd_rs2[w];
        let valid_s1 = s1 >= 1 && (s1 as usize) <= w;
        let valid_s2 = s2 >= 1 && (s2 as usize) <= w;

        if valid_s1 && valid_s2 {
            is_dual_raw = true;
        }

        let d1 = if valid_s1 {
            depth[(s1 as usize) - 1].saturating_add(1)
        } else {
            0
        };
        let d2 = if valid_s2 {
            depth[(s2 as usize) - 1].saturating_add(1)
        } else {
            0
        };
        let dw = d1.max(d2);
        depth[w] = dw;
        if dw > max_depth {
            max_depth = dw;
        }
    }

    (max_depth, is_dual_raw)
}

/// Returns true iff any fetched lane 0 is RV32M or any committed lane is RV32M.
pub fn window_has_mdu(req: &WindowRequest, resp: &WindowResponse) -> bool {
    if is_rv32m_inst(req.insts[0]) {
        return true;
    }
    for w in 0..WINDOW_WIDTH {
        if resp.commit[w] && is_rv32m_inst(req.insts[w]) {
            return true;
        }
    }
    false
}

/// Checks whether appending bytes from `prev_uart_len` to `uart_text` causes `needle`
/// to match for the first time at/across the newly emitted boundary.
fn uart_crossing_contains(prev_uart_len: usize, uart_text: &str, needle: &str) -> bool {
    if needle.is_empty() || uart_text.len() <= prev_uart_len {
        return false;
    }
    let start = prev_uart_len.saturating_sub(needle.len().saturating_sub(1));
    // Snap `start` backward to a valid UTF-8 char boundary.
    let mut safe_start = start.min(uart_text.len());
    while safe_start > 0 && !uart_text.is_char_boundary(safe_start) {
        safe_start -= 1;
    }
    uart_text[safe_start..].contains(needle)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BreakpointKind {
    Pc {
        addr: u32,
    },
    WindowIndex {
        index: usize,
    },
    RawHazard {
        #[serde(default = "default_min_depth")]
        min_depth: u8,
        #[serde(default)]
        dual_raw_only: bool,
    },
    BranchSquash,
    ShadowMismatch,
    MduOp,
    UartContains {
        needle: String,
    },
}

fn default_min_depth() -> u8 {
    1
}

impl BreakpointKind {
    pub fn describe(&self) -> String {
        match self {
            Self::Pc { addr } => format!("PC 0x{addr:08x}"),
            Self::WindowIndex { index } => format!("Window #{index}"),
            Self::RawHazard {
                min_depth,
                dual_raw_only,
            } => {
                if *dual_raw_only {
                    format!("Dual-RAW depth >= {min_depth}")
                } else {
                    format!("RAW depth >= {min_depth}")
                }
            }
            Self::BranchSquash => "Branch Squash".to_string(),
            Self::ShadowMismatch => "Shadow Mismatch".to_string(),
            Self::MduOp => "RV32M MDU Op".to_string(),
            Self::UartContains { needle } => format!("UART contains \"{needle}\""),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Breakpoint {
    pub id: u32,
    pub enabled: bool,
    pub hit_count: u64,
    pub kind: BreakpointKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BreakpointHit {
    pub id: u32,
    pub kind: BreakpointKind,
    pub window_idx: usize,
    pub pc_base: u32,
    pub reason: String,
}

pub struct BreakpointEvalContext<'a> {
    pub window_idx: usize,
    pub request: &'a WindowRequest,
    pub response: &'a WindowResponse,
    pub raw_depth: u8,
    pub is_dual_raw: bool,
    pub has_mdu: bool,
    pub shadow_diffs: &'a [String],
    pub prev_uart_len: usize,
    pub uart_text: &'a str,
}

#[derive(Debug, Default)]
pub struct BreakpointManager {
    next_id: u32,
    items: Vec<Breakpoint>,
}

impl BreakpointManager {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            items: Vec::new(),
        }
    }

    pub fn add(&mut self, kind: BreakpointKind, enabled: bool) -> Breakpoint {
        let bp = Breakpoint {
            id: self.next_id,
            enabled,
            hit_count: 0,
            kind,
        };
        self.next_id += 1;
        self.items.push(bp.clone());
        bp
    }

    pub fn remove(&mut self, id: u32) -> bool {
        let before = self.items.len();
        self.items.retain(|bp| bp.id != id);
        self.items.len() != before
    }

    pub fn set_enabled(&mut self, id: u32, enabled: bool) -> Option<Breakpoint> {
        let bp = self.items.iter_mut().find(|bp| bp.id == id)?;
        bp.enabled = enabled;
        Some(bp.clone())
    }

    pub fn toggle(&mut self, id: u32) -> Option<Breakpoint> {
        let bp = self.items.iter_mut().find(|bp| bp.id == id)?;
        bp.enabled = !bp.enabled;
        Some(bp.clone())
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn list(&self) -> Vec<Breakpoint> {
        self.items.clone()
    }

    pub fn check(&mut self, ctx: &BreakpointEvalContext<'_>) -> Option<BreakpointHit> {
        for bp in &mut self.items {
            if !bp.enabled {
                continue;
            }
            let matched = match &bp.kind {
                BreakpointKind::Pc { addr } => (0..WINDOW_WIDTH)
                    .any(|w| ctx.request.pc_base.wrapping_add((w as u32) * 4) == *addr),
                BreakpointKind::WindowIndex { index } => ctx.window_idx == *index,
                BreakpointKind::RawHazard {
                    min_depth,
                    dual_raw_only,
                } => {
                    ctx.raw_depth >= *min_depth
                        && (!*dual_raw_only || ctx.is_dual_raw)
                }
                BreakpointKind::BranchSquash => ctx.response.squashed_by_branch,
                BreakpointKind::ShadowMismatch => !ctx.shadow_diffs.is_empty(),
                BreakpointKind::MduOp => ctx.has_mdu,
                BreakpointKind::UartContains { needle } => {
                    uart_crossing_contains(ctx.prev_uart_len, ctx.uart_text, needle)
                }
            };
            if matched {
                bp.hit_count = bp.hit_count.saturating_add(1);
                return Some(BreakpointHit {
                    id: bp.id,
                    kind: bp.kind.clone(),
                    window_idx: ctx.window_idx,
                    pc_base: ctx.request.pc_base,
                    reason: format!(
                        "hit breakpoint #{} ({}) at w{} pc=0x{:08x}",
                        bp.id,
                        bp.kind.describe(),
                        ctx.window_idx,
                        ctx.request.pc_base
                    ),
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lainv_soc::step_rv32i_window;

    fn enc_r(f7: u32, rs2: u32, rs1: u32, f3: u32, rd: u32) -> u32 {
        (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | 0x33
    }

    fn enc_b(imm: i32, rs2: u32, rs1: u32, f3: u32) -> u32 {
        let u = (imm as u32) & !1;
        (((u >> 12) & 1) << 31)
            | (((u >> 5) & 0x3F) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (f3 << 12)
            | (((u >> 1) & 0xF) << 8)
            | (((u >> 11) & 1) << 7)
            | 0x63
    }

    #[test]
    fn test_raw_depth_chain_and_dual_raw() {
        // add x1,x5,x6; xor x2,x1,x7; add x3,x2,x8; sub x4,x3,x9 => depth 3, not dual-RAW
        let req = WindowRequest {
            pc_base: 0x100,
            insts: [
                enc_r(0, 6, 5, 0, 1),
                enc_r(0, 7, 1, 4, 2),
                enc_r(0, 8, 2, 0, 3),
                enc_r(0x20, 9, 3, 0, 4),
            ],
            rs1_vals: [1, 0, 0, 0],
            rs2_vals: [2, 3, 4, 5],
        };
        let resp = step_rv32i_window(&req).unwrap();
        assert_eq!(compute_raw_metrics(&resp), (3, false));

        // add x1,x5,x6; add x2,x7,x8; add x3,x1,x2; nop => depth 1, dual-RAW!
        let dual_req = WindowRequest {
            pc_base: 0x200,
            insts: [
                enc_r(0, 6, 5, 0, 1),
                enc_r(0, 8, 7, 0, 2),
                enc_r(0, 2, 1, 0, 3),
                0x0000_0013,
            ],
            rs1_vals: [1, 2, 0, 0],
            rs2_vals: [3, 4, 0, 0],
        };
        let dual_resp = step_rv32i_window(&dual_req).unwrap();
        assert_eq!(compute_raw_metrics(&dual_resp), (1, true));
    }

    #[test]
    fn test_breakpoint_matching_all_kinds() {
        let req = WindowRequest {
            pc_base: 0x1000,
            insts: [
                enc_r(0, 6, 5, 0, 1),
                enc_b(16, 1, 1, 0), // beq x1, x1, +16 => taken, squashes lanes 2 & 3
                0x0000_0013,
                0x0000_0013,
            ],
            rs1_vals: [10, 0, 0, 0],
            rs2_vals: [20, 0, 0, 0],
        };
        let resp = step_rv32i_window(&req).unwrap();
        let (raw_depth, is_dual_raw) = compute_raw_metrics(&resp);

        let mut mgr = BreakpointManager::new();
        let bp_pc = mgr.add(BreakpointKind::Pc { addr: 0x1004 }, true);
        let bp_sq = mgr.add(BreakpointKind::BranchSquash, true);
        let ctx = BreakpointEvalContext {
            window_idx: 7,
            request: &req,
            response: &resp,
            raw_depth,
            is_dual_raw,
            has_mdu: false,
            shadow_diffs: &[],
            prev_uart_len: 3,
            uart_text: "hi>OK",
        };
        let hit = mgr.check(&ctx).unwrap();
        assert_eq!(hit.id, bp_pc.id);
        mgr.toggle(bp_pc.id);
        let hit2 = mgr.check(&ctx).unwrap();
        assert_eq!(hit2.id, bp_sq.id);
        mgr.remove(bp_sq.id);

        mgr.add(
            BreakpointKind::UartContains {
                needle: ">OK".into(),
            },
            true,
        );
        assert!(mgr.check(&ctx).is_some());
    }
}
