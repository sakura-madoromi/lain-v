"""Verification tests for Lain-V Observatory neural probe worker (`observatory_probe.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from lainv.observatory_probe import (
    LVOP_MAGIC,
    LVOP_VERSION,
    ObservatoryProbeEngine,
)
from research.mech_interp.common import (
    DEFAULT_CKPT,
    enc_add,
    enc_sub,
    enc_xor,
)


def parse_lvop(raw: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    assert raw[:4] == LVOP_MAGIC, f"Bad magic: {raw[:4]!r}"
    version, header_len = struct.unpack("<II", raw[4:12])
    assert version == LVOP_VERSION
    assert header_len % 4 == 0
    header_json = raw[12 : 12 + header_len].decode("utf-8")
    header = json.loads(header_json)
    payload_start = 12 + header_len
    buffers: dict[str, np.ndarray] = {}
    for name, desc in header["buffers"].items():
        off = desc["offset"]
        length = desc["length"]
        assert off % 4 == 0, f"Buffer {name} offset {off} not 4-byte aligned"
        dtype = np.float32 if desc["dtype"] == "f32" else np.uint16
        arr = np.frombuffer(raw, dtype=dtype, count=length // np.dtype(dtype).itemsize, offset=payload_start + off)
        buffers[name] = arr.reshape(desc["shape"])
    return header, buffers


def make_raw_chain_request() -> dict:
    # add x1, x5, x6; xor x2, x1, x7; add x3, x2, x8; sub x4, x3, x9
    return {
        "pc_base": 0x1000,
        "insts": [
            enc_add(1, 5, 6),
            enc_xor(2, 1, 7),
            enc_add(3, 2, 8),
            enc_sub(4, 3, 9),
        ],
        "rs1_vals": [0x12345678, 0x00000000, 0x00000000, 0x00000000],
        "rs2_vals": [0x0FEDCBA9, 0xA5A55A5A, 0x00112233, 0x01020304],
    }


@pytest.fixture(scope="module")
def engine() -> ObservatoryProbeEngine:
    return ObservatoryProbeEngine(
        ckpt_path=REPO_ROOT / DEFAULT_CKPT,
        device="auto",
        precision="fp32",
        calib_n=32,
    )


def test_ping_and_clean_parity(engine: ObservatoryProbeEngine) -> None:
    info = engine.ping()
    assert info["ready"] is True
    assert info["d_model"] == 256
    assert info["n_heads"] == 8
    assert info["num_loops"] == 12

    req = make_raw_chain_request()
    # Native forward reference (both explicit-weights and SDPA paths)
    pc_b, insts, r1, r2 = engine._req_to_tensors(req)
    with torch.no_grad():
        native_expl = engine.model(pc_b, insts, r1, r2, return_states=True)
        native_sdpa = engine.model(pc_b, insts, r1, r2, return_states=False)
    native_expl_alu = native_expl.alu_out_logits[0].float().cpu().numpy()
    native_sdpa_alu = native_sdpa.alu_out_logits[0].float().cpu().numpy()

    # Fast step_neural RPC
    step_res = engine.step_neural({"request": req})
    assert step_res["min_margin"] > 0.0

    # Full LVOP probe_window
    summary, packet = engine.probe_window(
        {
            "window_idx": 7,
            "request": req,
            "fast_response": step_res["response"],
            "precision": "fp32",
            "top_k_attn": 6,
            "attn_threshold": 0.05,
        }
    )
    header, bufs = parse_lvop(packet)
    assert header["window_idx"] == 7
    assert header["num_loops"] == 12
    assert header["num_half_steps"] == 25
    assert header["parity"]["status"] == "PARITY_EXACT", header["parity"]
    assert summary["parity_status"] == "PARITY_EXACT"

    # Check bit-exact numerical parity vs native explicit-weights forward, and SDPA tolerance
    max_diff_expl = float(np.abs(bufs["alu_logits"][-1] - native_expl_alu).max())
    max_diff_sdpa = float(np.abs(bufs["alu_logits"][-1] - native_sdpa_alu).max())
    print(
        f"\n[parity] device={info['device']} max_diff_expl={max_diff_expl:.2e} "
        f"max_diff_sdpa={max_diff_sdpa:.2e} probe_ms={header['elapsed_ms']:.2f}"
    )
    assert max_diff_expl == 0.0, f"Probe vs native(return_states=True) max_diff={max_diff_expl}"
    assert max_diff_sdpa < 5e-5, f"Probe vs native(SDPA) max_diff={max_diff_sdpa}"

    # Check all required buffer shapes
    assert bufs["alu_logits"].shape == (25, 4, 32)
    assert bufs["mem_wdata_logits"].shape == (25, 4, 32)
    assert bufs["commit_logits"].shape == (25, 4)
    assert bufs["rd_we_logits"].shape == (25, 4)
    assert bufs["next_pc_logits"].shape == (25, 32)
    assert bufs["halt_logits"].shape == (25,)
    assert bufs["fwd_rs1_logits"].shape == (25, 4, 4)
    assert bufs["fwd_rs2_logits"].shape == (25, 4, 4)
    assert bufs["resid_norm"].shape == (25, 172)
    assert bufs["step_delta"].shape == (25, 172)
    assert np.allclose(bufs["step_delta"][0], 0.0)
    assert bufs["slot_confidence"].shape == (25, 172)
    assert bufs["slot_convergence"].shape == (172,)
    assert bufs["slot_attribution"].shape == (172,)
    assert bufs["sa_edges_meta"].shape[1] == 4
    assert bufs["sa_edges_weight"].shape[0] == bufs["sa_edges_meta"].shape[0]
    assert bufs["ca_edges_meta"].shape[1] == 4
    assert bufs["ca_edges_weight"].shape[0] == bufs["ca_edges_meta"].shape[0]
    assert bufs["sa_edges_meta"].shape[0] > 0
    assert bufs["ca_edges_meta"].shape[0] > 0


def test_fp16_probe_mode(engine: ObservatoryProbeEngine) -> None:
    req = make_raw_chain_request()
    summary, packet = engine.probe_window(
        {"window_idx": 9, "request": req, "precision": "fp16", "top_k_attn": 4, "attn_threshold": 0.08}
    )
    header, bufs = parse_lvop(packet)
    assert header["parity"]["status"] == "PARITY_EXACT", header["parity"]
    assert summary["parity_status"] == "PARITY_EXACT"
    assert bufs["alu_logits"].dtype == np.float32
    assert bufs["alu_logits"].shape == (25, 4, 32)
    print(f"\n[fp16 probe] precision={header['precision']} elapsed_ms={header['elapsed_ms']:.2f} bytes={len(packet)}")


def test_ablate_s0_sa_h2_raw_chain(engine: ObservatoryProbeEngine) -> None:
    req = make_raw_chain_request()
    _, packet = engine.probe_window(
        {
            "window_idx": 0,
            "request": req,
            "compare_with_clean": True,
            "intervention": {
                "head_ablations": [
                    {
                        "loop_start": 0,
                        "loop_end": 11,
                        "sublayer": 0,
                        "kind": "sa",
                        "head": 2,
                        "mode": "zero",
                    }
                ]
            },
        }
    )
    header, bufs = parse_lvop(packet)
    assert header["intervened_response"] is not None
    diff = header["diff_summary"]
    assert diff is not None
    print(f"\n[H2 ablation] lanes_changed={diff['lanes_changed']} first_diff={diff['first_diff']} flipped={diff['flipped_bits_total']}")

    # Lane 0 has NO RAW dependency so must remain exact; lanes 1-3 must diverge!
    assert header["intervened_response"]["alu_out"][0] == header["shadow_response"]["alu_out"][0]
    assert diff["lanes_changed"][0] is False
    assert any(diff["lanes_changed"][1:])
    assert diff["first_diff"] is not None
    assert diff["first_diff"]["lane"] == 1
    assert diff["flipped_bits_total"] > 0

    # Diff buffers present and aligned
    assert bufs["clean_alu_logits"].shape == (25, 4, 32)
    assert bufs["clean_commit_logits"].shape == (25, 4)
    assert bufs["diff_resid_norm"].shape == (25, 172)
    assert bufs["diff_alu_logits"].shape == (25, 4, 32)


def test_noise_recovery_and_t16_extrapolation(engine: ObservatoryProbeEngine) -> None:
    req = make_raw_chain_request()
    # 1. Inject sigma=0.35 noise at loop t=4 across all 172 slots -> must recover by t=12!
    _, pkt_noise = engine.probe_window(
        {
            "window_idx": 1,
            "request": req,
            "compare_with_clean": True,
            "intervention": {
                "slot_interventions": [
                    {
                        "slots": list(range(172)),
                        "loop_start": 4,
                        "loop_end": 4,
                        "mode": "noise",
                        "sigma": 0.35,
                    }
                ]
            },
        }
    )
    h_noise, b_noise = parse_lvop(pkt_noise)
    # Perturbation should be non-zero right after loop 4 starts
    assert float(b_noise["diff_resid_norm"][9].mean()) > 0.1
    # Final decoded output recovers to exact shadow match
    assert h_noise["intervened_response"]["alu_out"] == h_noise["shadow_response"]["alu_out"]
    assert h_noise["diff_summary"]["flipped_bits_total"] == 0
    print(f"\n[noise t=4] diff_resid@h9={float(b_noise['diff_resid_norm'][9].mean()):.3f} -> recovered exact!")

    # 2. Extrapolate T=16 loops cleanly (clamping loop_step_emb to 11 for t>=12)
    _, pkt_t16 = engine.probe_window(
        {
            "window_idx": 2,
            "request": req,
            "compare_with_clean": True,
            "intervention": {"num_loops": 16},
        }
    )
    h_t16, b_t16 = parse_lvop(pkt_t16)
    assert h_t16["num_loops"] == 16
    assert h_t16["num_half_steps"] == 33
    assert b_t16["alu_logits"].shape == (33, 4, 32)
    assert b_t16["clean_alu_logits"].shape == (33, 4, 32)
    assert h_t16["intervened_response"]["alu_out"] == h_t16["shadow_response"]["alu_out"]
    print(f"[T=16] elapsed_ms={h_t16['elapsed_ms']:.2f} flipped={h_t16['diff_summary']['flipped_bits_total']}")


def test_mean_ablation_and_donor_patch(engine: ObservatoryProbeEngine) -> None:
    req = make_raw_chain_request()
    donor_req = {
        "pc_base": 0x1000,
        "insts": req["insts"],
        "rs1_vals": [0x00000005, 0x0, 0x0, 0x0],
        "rs2_vals": [0x00000007, 0x0, 0x0, 0x0],
    }
    _, pkt_mean = engine.probe_window(
        {
            "request": req,
            "intervention": {
                "head_ablations": [
                    {"loop_start": 4, "loop_end": 8, "sublayer": 0, "kind": "sa", "head": 2, "mode": "mean"}
                ]
            },
        }
    )
    h_mean, _ = parse_lvop(pkt_mean)
    assert h_mean["intervened_response"] is not None

    _, pkt_donor = engine.probe_window(
        {
            "request": req,
            "intervention": {
                "slot_interventions": [
                    {
                        "slots": list(range(32)),
                        "loop_start": 0,
                        "loop_end": 0,
                        "mode": "patch_from_donor",
                        "donor_request": donor_req,
                    }
                ]
            },
        }
    )
    h_donor, _ = parse_lvop(pkt_donor)
    assert h_donor["diff_summary"]["lanes_changed"][0] is True


def test_dla_and_attn_slice(engine: ObservatoryProbeEngine) -> None:
    req = make_raw_chain_request()
    dla = engine.probe_dla({"request": req, "lane": 1, "bit": 5})
    assert dla["lane"] == 1
    assert dla["bit"] == 5
    assert len(dla["by_loop_sum"]) == 12
    assert dla["recon_err"] < 1e-4, f"DLA recon_err={dla['recon_err']}"
    print(f"\n[DLA] final_logit={dla['final_logit']:.4f} recon_err={dla['recon_err']:.2e} n_comp={len(dla['components'])}")

    sa_meta, sa_raw = engine.probe_attn_slice({"request": req, "half_step": 9, "kind": "sa", "head": 2})
    assert sa_meta["shape"] == [172, 172]
    sa_mat = np.frombuffer(sa_raw, dtype="<f4").reshape(172, 172)
    assert np.allclose(sa_mat.sum(axis=-1), 1.0, atol=1e-4)

    ca_meta, ca_raw = engine.probe_attn_slice({"request": req, "half_step": 1, "kind": "ca", "head": 6})
    assert ca_meta["shape"] == [172, 128]
    ca_mat = np.frombuffer(ca_raw, dtype="<f4").reshape(172, 128)
    assert np.allclose(ca_mat.sum(axis=-1), 1.0, atol=1e-4)


def test_subprocess_jsonrpc_roundtrip() -> None:
    env = {"PYTHONPATH": str(REPO_ROOT / "python")}
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(REPO_ROOT / "python" / "lainv" / "observatory_probe.py"),
            "--ckpt",
            str(REPO_ROOT / DEFAULT_CKPT),
            "--device",
            "auto",
            "--precision",
            "fp32",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def call(req_id: int, method: str, params: dict | None = None) -> tuple[dict, bytes]:
        line = json.dumps({"id": req_id, "method": method, "params": params or {}}) + "\n"
        proc.stdin.write(line.encode("utf-8"))
        proc.stdin.flush()
        hdr_line = proc.stdout.readline()
        assert hdr_line, f"EOF from worker; stderr={proc.stderr.read().decode()}"
        hdr = json.loads(hdr_line.decode("utf-8"))
        assert hdr["id"] == req_id
        assert hdr["ok"] is True, hdr
        blen = int(hdr["binary_len"])
        raw = proc.stdout.read(blen) if blen > 0 else b""
        assert len(raw) == blen
        return hdr["result"], raw

    try:
        ping_res, ping_raw = call(1, "ping")
        startup_ms = (time.perf_counter() - t0) * 1000.0
        assert ping_raw == b""
        assert ping_res["ready"] is True
        print(f"\n[subprocess] startup+ping={startup_ms:.1f}ms device={ping_res['device']} ({ping_res['device_name']})")

        req = make_raw_chain_request()
        t1 = time.perf_counter()
        step_res, _ = call(2, "step_neural", {"request": req})
        step_wall_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        probe_res, lvop_bytes = call(3, "probe_window", {"window_idx": 0, "request": req, "fast_response": step_res["response"]})
        probe_wall_ms = (time.perf_counter() - t2) * 1000.0
        header, bufs = parse_lvop(lvop_bytes)
        assert header["parity"]["status"] == "PARITY_EXACT"
        assert probe_res["packet_bytes"] == len(lvop_bytes)
        print(
            f"[subprocess] step_neural={step_wall_ms:.1f}ms (gpu {step_res['elapsed_ms']:.1f}ms) "
            f"probe_window={probe_wall_ms:.1f}ms (gpu {probe_res['elapsed_ms']:.1f}ms) "
            f"bytes={len(lvop_bytes)} sa_edges={probe_res['sa_edge_count']} ca_edges={probe_res['ca_edge_count']}"
        )

        t3 = time.perf_counter()
        dla_res, _ = call(4, "probe_dla", {"request": req, "lane": 1, "bit": 0})
        dla_wall_ms = (time.perf_counter() - t3) * 1000.0
        assert dla_res["recon_err"] < 1e-4
        print(f"[subprocess] probe_dla={dla_wall_ms:.1f}ms recon_err={dla_res['recon_err']:.2e}")

        attn_res, attn_bytes = call(5, "probe_attn_slice", {"request": req, "half_step": 9, "kind": "sa", "head": 2})
        assert len(attn_bytes) == 172 * 172 * 4
        assert attn_res["shape"] == [172, 172]

        proc.stdin.close()
        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
