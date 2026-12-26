use std::fs;

use lainv_soc::{
    disassemble, eval_rv32m_exact, generate_batch, generate_mdu_batch, generate_window_batch,
    run_mdu_radix4_reference, step_mdu_radix4, step_rv32i, MduBackend, MduOp, MduStepInput, MemOp,
    Soc, StepInput, StepOutput, WindowBackend, WindowRequest, WindowResponse, ALL_MDU_OPS,
    ALL_OP_KINDS, W4_SCENARIO_NAMES, WINDOW_WIDTH,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};

fn u32_vec_to_pybytes<'py>(py: Python<'py>, v: &[u32]) -> Bound<'py, PyBytes> {
    let raw: &[u8] =
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, raw)
}

/// Generate `count` adversarial RV32I transitions as zero-copy little-endian raw byte buffers.
#[pyfunction]
#[pyo3(signature = (count, seed, balanced_ops=false))]
fn gen_training_batch<'py>(
    py: Python<'py>,
    count: usize,
    seed: u64,
    balanced_ops: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let b = generate_batch(count, seed, balanced_ops);
    let d = PyDict::new(py);
    d.set_item("inst", u32_vec_to_pybytes(py, &b.inst))?;
    d.set_item("pc", u32_vec_to_pybytes(py, &b.pc))?;
    d.set_item("rs1_val", u32_vec_to_pybytes(py, &b.rs1_val))?;
    d.set_item("rs2_val", u32_vec_to_pybytes(py, &b.rs2_val))?;
    d.set_item("op_kind", PyBytes::new(py, &b.op_kind))?;
    d.set_item("rd_val", u32_vec_to_pybytes(py, &b.rd_val))?;
    d.set_item("next_pc", u32_vec_to_pybytes(py, &b.next_pc))?;
    d.set_item("mem_addr", u32_vec_to_pybytes(py, &b.mem_addr))?;
    d.set_item("mem_wdata", u32_vec_to_pybytes(py, &b.mem_wdata))?;
    d.set_item("rd_idx", PyBytes::new(py, &b.rd_idx))?;
    d.set_item("rd_we", PyBytes::new(py, &b.rd_we))?;
    d.set_item("mem_op", PyBytes::new(py, &b.mem_op))?;
    d.set_item("branch_taken", PyBytes::new(py, &b.branch_taken))?;
    d.set_item("halt", PyBytes::new(py, &b.halt))?;
    d.set_item("rd_val_valid", PyBytes::new(py, &b.rd_val_valid))?;
    d.set_item("mem_addr_valid", PyBytes::new(py, &b.mem_addr_valid))?;
    d.set_item("mem_wdata_valid", PyBytes::new(py, &b.mem_wdata_valid))?;
    Ok(d)
}

#[pyfunction]
fn step_rv32i_py(inst: u32, pc: u32, rs1_val: u32, rs2_val: u32) -> PyResult<String> {
    let out = step_rv32i(StepInput {
        inst,
        pc,
        rs1_val,
        rs2_val,
    })
    .map_err(PyValueError::new_err)?;
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Zero-JSON fast oracle returning native 13-tuple:
/// (op_kind, rd_val, next_pc, mem_addr, mem_wdata, rd_idx, rd_we, mem_op,
///  branch_taken, halt, rd_val_valid, mem_addr_valid, mem_wdata_valid)
#[pyfunction]
fn step_rv32i_fast<'py>(
    py: Python<'py>,
    inst: u32,
    pc: u32,
    rs1_val: u32,
    rs2_val: u32,
) -> PyResult<Bound<'py, PyTuple>> {
    let o = step_rv32i(StepInput {
        inst,
        pc,
        rs1_val,
        rs2_val,
    })
    .map_err(PyValueError::new_err)?;
    let items: [Bound<'py, PyAny>; 13] = [
        o.op_kind.into_pyobject(py)?.into_any(),
        o.rd_val.into_pyobject(py)?.into_any(),
        o.next_pc.into_pyobject(py)?.into_any(),
        o.mem_addr.into_pyobject(py)?.into_any(),
        o.mem_wdata.into_pyobject(py)?.into_any(),
        o.rd_idx.into_pyobject(py)?.into_any(),
        o.rd_we.into_pyobject(py)?.to_owned().into_any(),
        (o.mem_op as u8).into_pyobject(py)?.into_any(),
        o.branch_taken.into_pyobject(py)?.to_owned().into_any(),
        o.halt.into_pyobject(py)?.to_owned().into_any(),
        o.rd_val_valid.into_pyobject(py)?.to_owned().into_any(),
        o.mem_addr_valid.into_pyobject(py)?.to_owned().into_any(),
        o.mem_wdata_valid.into_pyobject(py)?.to_owned().into_any(),
    ];
    PyTuple::new(py, items)
}

#[pyfunction]
fn disassemble_py(inst: u32, pc: u32) -> String {
    disassemble(inst, pc)
}

#[pyfunction]
fn op_kind_names() -> Vec<&'static str> {
    ALL_OP_KINDS.iter().map(|k| k.name()).collect()
}

#[pyfunction]
fn w4_scenario_names() -> Vec<&'static str> {
    W4_SCENARIO_NAMES.to_vec()
}

/// Generate `count` adversarial W=4 superscalar windows as raw little-endian byte buffers.
#[pyfunction]
#[pyo3(signature = (count, seed, balanced_scenarios=false, scenario_weights=None))]
fn gen_window_batch<'py>(
    py: Python<'py>,
    count: usize,
    seed: u64,
    balanced_scenarios: bool,
    scenario_weights: Option<Vec<f32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let b = generate_window_batch(count, seed, balanced_scenarios, scenario_weights.as_deref());
    let d = PyDict::new(py);
    d.set_item("pc_base", u32_vec_to_pybytes(py, &b.pc_base))?;
    d.set_item("insts", u32_vec_to_pybytes(py, &b.insts))?;
    d.set_item("rs1_vals", u32_vec_to_pybytes(py, &b.rs1_vals))?;
    d.set_item("rs2_vals", u32_vec_to_pybytes(py, &b.rs2_vals))?;
    d.set_item("alu_out", u32_vec_to_pybytes(py, &b.alu_out))?;
    d.set_item("mem_wdata", u32_vec_to_pybytes(py, &b.mem_wdata))?;
    d.set_item("commit", PyBytes::new(py, &b.commit))?;
    d.set_item("rd_we", PyBytes::new(py, &b.rd_we))?;
    d.set_item("mem_op", PyBytes::new(py, &b.mem_op))?;
    d.set_item("next_pc", u32_vec_to_pybytes(py, &b.next_pc))?;
    d.set_item("halt", PyBytes::new(py, &b.halt))?;
    d.set_item("alu_out_valid", PyBytes::new(py, &b.alu_out_valid))?;
    d.set_item("mem_wdata_valid", PyBytes::new(py, &b.mem_wdata_valid))?;
    d.set_item("op_kinds", PyBytes::new(py, &b.op_kinds))?;
    d.set_item("fwd_rs1", PyBytes::new(py, &b.fwd_rs1))?;
    d.set_item("fwd_rs2", PyBytes::new(py, &b.fwd_rs2))?;
    d.set_item("scenario_id", PyBytes::new(py, &b.scenario_id))?;
    Ok(d)
}

#[pyfunction]
fn mdu_op_names() -> Vec<&'static str> {
    ALL_MDU_OPS.iter().map(|k| k.name()).collect()
}

/// Generate `count` adversarial single-cycle Radix-4 MDU transitions as zero-copy byte buffers.
#[pyfunction]
#[pyo3(signature = (count, seed, balanced_ops=false))]
fn gen_mdu_batch<'py>(
    py: Python<'py>,
    count: usize,
    seed: u64,
    balanced_ops: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let b = generate_mdu_batch(count, seed, balanced_ops);
    let d = PyDict::new(py);
    d.set_item("phase", PyBytes::new(py, &b.phase))?;
    d.set_item("funct3", PyBytes::new(py, &b.funct3))?;
    d.set_item("acc_hi", u32_vec_to_pybytes(py, &b.acc_hi))?;
    d.set_item("acc_lo", u32_vec_to_pybytes(py, &b.acc_lo))?;
    d.set_item("operand_b", u32_vec_to_pybytes(py, &b.operand_b))?;
    d.set_item("flags", PyBytes::new(py, &b.flags))?;
    d.set_item("next_acc_hi", u32_vec_to_pybytes(py, &b.next_acc_hi))?;
    d.set_item("next_acc_lo", u32_vec_to_pybytes(py, &b.next_acc_lo))?;
    d.set_item("next_operand_b", u32_vec_to_pybytes(py, &b.next_operand_b))?;
    d.set_item("next_flags", PyBytes::new(py, &b.next_flags))?;
    d.set_item("mid_acc_hi", u32_vec_to_pybytes(py, &b.mid_acc_hi))?;
    d.set_item("mid_bit", PyBytes::new(py, &b.mid_bit))?;
    d.set_item("mid_valid", PyBytes::new(py, &b.mid_valid))?;
    d.set_item("acc_hi_valid", PyBytes::new(py, &b.acc_hi_valid))?;
    d.set_item("operand_b_valid", PyBytes::new(py, &b.operand_b_valid))?;
    d.set_item("flags_valid", PyBytes::new(py, &b.flags_valid))?;
    Ok(d)
}

#[pyfunction]
fn eval_rv32m_py(funct3: u8, rs1: u32, rs2: u32) -> PyResult<u32> {
    let op = MduOp::from_funct3(funct3)
        .ok_or_else(|| PyValueError::new_err(format!("invalid RV32M funct3={funct3}")))?;
    Ok(eval_rv32m_exact(op, rs1, rs2))
}

#[pyfunction]
fn step_mdu_radix4_py(
    phase: u8,
    funct3: u8,
    acc_hi: u32,
    acc_lo: u32,
    operand_b: u32,
    flags: u8,
) -> PyResult<String> {
    let out = step_mdu_radix4(MduStepInput {
        phase,
        funct3,
        acc_hi,
        acc_lo,
        operand_b,
        flags,
    });
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (funct3, rs1, rs2, record_cycles=false))]
fn run_mdu_radix4_ref_py(
    funct3: u8,
    rs1: u32,
    rs2: u32,
    record_cycles: bool,
) -> PyResult<(u32, Vec<String>)> {
    let (res, trace) = run_mdu_radix4_reference(funct3, rs1, rs2, record_cycles);
    let mut trace_json = Vec::with_capacity(trace.len());
    for s in trace {
        trace_json.push(serde_json::to_string(&s).map_err(|e| PyValueError::new_err(e.to_string()))?);
    }
    Ok((res, trace_json))
}

struct PyCallbackMduBackend<'py> {
    callback: Bound<'py, PyAny>,
}

impl<'py> MduBackend for PyCallbackMduBackend<'py> {
    fn execute_mdu(&mut self, funct3: u8, rs1: u32, rs2: u32) -> Result<u32, String> {
        let res = self
            .callback
            .call1((funct3, rs1, rs2))
            .map_err(|e| e.to_string())?;
        res.extract::<u32>()
            .map_err(|e| format!("invalid MDU callback return u32: {e}"))
    }
}

struct PyCallbackBackend<'py> {
    callback: Bound<'py, PyAny>,
}

impl<'py> WindowBackend for PyCallbackBackend<'py> {
    fn execute(&mut self, req: &WindowRequest) -> Result<WindowResponse, String> {
        let res = self
            .callback
            .call1((req.pc_base, req.insts, req.rs1_vals, req.rs2_vals))
            .map_err(|e| e.to_string())?;
        #[allow(clippy::type_complexity)]
        let (alu_out, mem_wdata, commit, rd_we, mem_op_u8, next_pc, halt): (
            [u32; WINDOW_WIDTH],
            [u32; WINDOW_WIDTH],
            [bool; WINDOW_WIDTH],
            [bool; WINDOW_WIDTH],
            [u8; WINDOW_WIDTH],
            u32,
            bool,
        ) = res.extract().map_err(|e| format!("invalid callback return tuple: {e}"))?;

        let mut mem_op = [MemOp::None; WINDOW_WIDTH];
        for w in 0..WINDOW_WIDTH {
            mem_op[w] = MemOp::from_u8(mem_op_u8[w])
                .ok_or_else(|| format!("invalid mem_op[{}]={}", w, mem_op_u8[w]))?;
        }
        Ok(WindowResponse {
            alu_out,
            mem_wdata,
            commit,
            rd_we,
            mem_op,
            next_pc,
            halt,
            ..WindowResponse::default()
        })
    }
}

#[pyclass(unsendable)]
struct PySoc {
    inner: Soc,
}

#[pymethods]
impl PySoc {
    #[new]
    fn new() -> Self {
        Self { inner: Soc::new() }
    }

    fn load_elf_file(&mut self, path: &str) -> PyResult<u32> {
        let bytes = fs::read(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.inner
            .load_elf(&bytes)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn load_elf_bytes(&mut self, bytes: &[u8]) -> PyResult<u32> {
        self.inner
            .load_elf(bytes)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn fetch(&self) -> PyResult<(u32, u32, u32, u32)> {
        let inp = self
            .inner
            .fetch_cycle_input()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((inp.inst, inp.pc, inp.rs1_val, inp.rs2_val))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (inst, pc, rs1_val, rs2_val, rd_val, next_pc, mem_addr, mem_wdata, rd_idx, rd_we, mem_op, branch_taken, halt, record_snapshot=false, op_kind=None, rd_val_valid=None, mem_addr_valid=None, mem_wdata_valid=None))]
    fn commit(
        &mut self,
        inst: u32,
        pc: u32,
        rs1_val: u32,
        rs2_val: u32,
        rd_val: u32,
        next_pc: u32,
        mem_addr: u32,
        mem_wdata: u32,
        rd_idx: u8,
        rd_we: bool,
        mem_op: u8,
        branch_taken: bool,
        halt: bool,
        record_snapshot: bool,
        op_kind: Option<u8>,
        rd_val_valid: Option<bool>,
        mem_addr_valid: Option<bool>,
        mem_wdata_valid: Option<bool>,
    ) -> PyResult<Option<String>> {
        let mop = MemOp::from_u8(mem_op)
            .ok_or_else(|| PyValueError::new_err(format!("invalid mem_op {mem_op}")))?;
        let inp = StepInput {
            inst,
            pc,
            rs1_val,
            rs2_val,
        };
        let (k, rvv, mav, mwv) = match (op_kind, rd_val_valid, mem_addr_valid, mem_wdata_valid) {
            (Some(k), Some(rv), Some(ma), Some(mw)) => (k, rv, ma, mw),
            _ => match step_rv32i(inp) {
                Ok(ref_out) => (
                    op_kind.unwrap_or(ref_out.op_kind),
                    rd_val_valid.unwrap_or(ref_out.rd_val_valid),
                    mem_addr_valid.unwrap_or(ref_out.mem_addr_valid),
                    mem_wdata_valid.unwrap_or(ref_out.mem_wdata_valid),
                ),
                Err(_) => (
                    op_kind.unwrap_or(0),
                    rd_val_valid.unwrap_or(rd_we && !mop.is_load()),
                    mem_addr_valid.unwrap_or(mop != MemOp::None),
                    mem_wdata_valid.unwrap_or(mop.is_store()),
                ),
            },
        };
        let out = StepOutput {
            op_kind: k,
            rd_val,
            next_pc,
            mem_addr,
            mem_wdata,
            rd_idx,
            rd_we,
            mem_op: mop,
            branch_taken,
            halt,
            rd_val_valid: rvv,
            mem_addr_valid: mav,
            mem_wdata_valid: mwv,
        };
        let snap = self
            .inner
            .commit_step(inp, out, record_snapshot)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        match snap {
            Some(s) => Ok(Some(
                serde_json::to_string(&s).map_err(|e| PyValueError::new_err(e.to_string()))?,
            )),
            None => Ok(None),
        }
    }

    /// Zero-JSON hot-loop commit returning `Option<u8>` UART byte emitted on this cycle.
    #[allow(clippy::too_many_arguments)]
    fn commit_fast(
        &mut self,
        inst: u32,
        pc: u32,
        rs1_val: u32,
        rs2_val: u32,
        rd_val: u32,
        next_pc: u32,
        mem_addr: u32,
        mem_wdata: u32,
        rd_idx: u8,
        rd_we: bool,
        mem_op: u8,
        branch_taken: bool,
        halt: bool,
    ) -> PyResult<Option<u8>> {
        let mop = MemOp::from_u8(mem_op)
            .ok_or_else(|| PyValueError::new_err(format!("invalid mem_op {mem_op}")))?;
        let inp = StepInput {
            inst,
            pc,
            rs1_val,
            rs2_val,
        };
        let out = StepOutput {
            op_kind: 0,
            rd_val,
            next_pc,
            mem_addr,
            mem_wdata,
            rd_idx,
            rd_we,
            mem_op: mop,
            branch_taken,
            halt,
            rd_val_valid: false,
            mem_addr_valid: false,
            mem_wdata_valid: false,
        };
        let (uart_byte, _) = self
            .inner
            .commit_step_inner(inp, out, false)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(uart_byte)
    }

    #[pyo3(signature = (max_cycles=200000, record_trace=false))]
    fn run_reference(&mut self, max_cycles: usize, record_trace: bool) -> PyResult<(String, Vec<String>)> {
        let (outcome, trace) = self
            .inner
            .run_reference(max_cycles, record_trace)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let out_json =
            serde_json::to_string(&outcome).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut trace_json = Vec::with_capacity(trace.len());
        for s in trace {
            trace_json
                .push(serde_json::to_string(&s).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        Ok((out_json, trace_json))
    }

    #[pyo3(signature = (max_windows=200000, record_trace=false))]
    fn run_reference_window(
        &mut self,
        max_windows: usize,
        record_trace: bool,
    ) -> PyResult<(String, Vec<String>)> {
        let (outcome, trace) = self.inner.run_reference_window(max_windows, record_trace);
        let out_json =
            serde_json::to_string(&outcome).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut trace_json = Vec::with_capacity(trace.len());
        for s in trace {
            trace_json
                .push(serde_json::to_string(&s).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        Ok((out_json, trace_json))
    }

    /// Rust-hosted W=4 main execution loop with optional independent MDU backend callback (RV32IM!).
    #[pyo3(signature = (backend_fn, max_windows=100000, shadow_check=true, stop_on_mismatch=false, record_trace=false, mdu_fn=None))]
    fn run_window_with_backend(
        &mut self,
        backend_fn: Bound<'_, PyAny>,
        max_windows: usize,
        shadow_check: bool,
        stop_on_mismatch: bool,
        record_trace: bool,
        mdu_fn: Option<Bound<'_, PyAny>>,
    ) -> PyResult<(String, Vec<String>)> {
        let mut backend = PyCallbackBackend {
            callback: backend_fn,
        };
        let (outcome, trace) = match mdu_fn {
            Some(cb) => {
                let mut mdu_backend = PyCallbackMduBackend { callback: cb };
                self.inner.run_window_loop_with_mdu(
                    &mut backend,
                    &mut mdu_backend,
                    max_windows,
                    shadow_check,
                    stop_on_mismatch,
                    record_trace,
                )
            }
            None => self.inner.run_window_loop(
                &mut backend,
                max_windows,
                shadow_check,
                stop_on_mismatch,
                record_trace,
            ),
        };
        let out_json =
            serde_json::to_string(&outcome).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut trace_json = Vec::with_capacity(trace.len());
        for s in trace {
            trace_json
                .push(serde_json::to_string(&s).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        Ok((out_json, trace_json))
    }

    #[getter]
    fn halted(&self) -> bool {
        self.inner.halted
    }

    #[getter]
    fn cycles(&self) -> usize {
        self.inner.cycles
    }

    #[getter]
    fn pc(&self) -> u32 {
        self.inner.pc
    }

    fn regs(&self) -> Vec<u32> {
        self.inner.regs.to_vec()
    }

    fn uart_text(&self) -> String {
        self.inner.uart_text()
    }

    fn read_ram<'py>(&self, py: Python<'py>, addr: usize, len: usize) -> PyResult<Bound<'py, PyBytes>> {
        let end = addr
            .checked_add(len)
            .ok_or_else(|| PyValueError::new_err("RAM read address overflow"))?;
        if end > self.inner.ram.len() {
            return Err(PyValueError::new_err("RAM read out of bounds"));
        }
        Ok(PyBytes::new(py, &self.inner.ram[addr..end]))
    }
}

#[pymodule]
fn _soc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gen_training_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gen_window_batch, m)?)?;
    m.add_function(wrap_pyfunction!(gen_mdu_batch, m)?)?;
    m.add_function(wrap_pyfunction!(step_rv32i_py, m)?)?;
    m.add_function(wrap_pyfunction!(step_rv32i_fast, m)?)?;
    m.add_function(wrap_pyfunction!(eval_rv32m_py, m)?)?;
    m.add_function(wrap_pyfunction!(step_mdu_radix4_py, m)?)?;
    m.add_function(wrap_pyfunction!(run_mdu_radix4_ref_py, m)?)?;
    m.add_function(wrap_pyfunction!(disassemble_py, m)?)?;
    m.add_function(wrap_pyfunction!(op_kind_names, m)?)?;
    m.add_function(wrap_pyfunction!(mdu_op_names, m)?)?;
    m.add_function(wrap_pyfunction!(w4_scenario_names, m)?)?;
    m.add_class::<PySoc>()?;
    Ok(())
}
