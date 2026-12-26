//! Native CUDA C++ (NVRTC + CUDA Driver API) direct inference engine for Lain-V.
//!
//! Provides zero-Python, zero-retraining Rust backends implementing `lainv_soc::WindowBackend`
//! and `lainv_soc::MduBackend` with both FP16 (W16A16) and Per-Channel INT8 (W8A16) support.

pub mod cpu_engine;
pub mod ffi;
pub mod gpu_vm_engine;
pub mod mdu_engine;
pub mod pack;

pub use cpu_engine::LainVW4CudaEngine;
pub use ffi::CudaContext;
pub use gpu_vm_engine::{
    BurstOutcome, GpuKernelConfig, GpuResidentVmEngine, GpuStopReason, KernelStats, WindowTrace,
};
pub use mdu_engine::LainVMduCudaEngine;
pub use pack::{GpuWeightPack, QuantMode};
