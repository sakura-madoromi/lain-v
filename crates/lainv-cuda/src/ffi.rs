//! Zero-dependency dynamic bindings to the CUDA Driver API (`libcuda.so.1`) and NVRTC (`libnvrtc.so.12`).
//!
//! Designed to run on any Linux NVIDIA GPU with PyTorch/CUDA runtime libraries installed (no `nvcc` required).

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::collections::hash_map::DefaultHasher;
use std::env;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

pub type nvrtcResult = c_int;
pub type nvrtcProgram = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const NVRTC_SUCCESS: nvrtcResult = 0;

pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: c_int = 95;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: c_int = 2;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;

pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

const RTLD_NOW: c_int = 0x0002;
const RTLD_GLOBAL: c_int = 0x0100;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

unsafe fn load_lib(name: &str, global: bool) -> Result<*mut c_void, String> {
    let cname = CString::new(name).map_err(|e| format!("invalid library name {name}: {e}"))?;
    let flags = if global { RTLD_NOW | RTLD_GLOBAL } else { RTLD_NOW };
    let h = dlopen(cname.as_ptr(), flags);
    if h.is_null() {
        let err = dlerror();
        let msg = if err.is_null() {
            "unknown dlopen error".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        Err(format!("dlopen({name}) failed: {msg}"))
    } else {
        Ok(h)
    }
}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, sym: &str) -> Result<T, String> {
    let csym = CString::new(sym).map_err(|e| format!("invalid symbol {sym}: {e}"))?;
    let ptr = dlsym(handle, csym.as_ptr());
    if ptr.is_null() {
        Err(format!("dlsym({sym}) failed: symbol not found"))
    } else {
        Ok(std::mem::transmute_copy(&ptr))
    }
}

pub struct CudaDriver {
    _lib: *mut c_void,
    pub cuInit: unsafe extern "C" fn(c_uint) -> CUresult,
    pub cuDeviceGet: unsafe extern "C" fn(*mut CUdevice, c_int) -> CUresult,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    pub cuCtxCreate_v2: unsafe extern "C" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult,
    pub cuCtxDestroy_v2: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxSetCurrent: unsafe extern "C" fn(CUcontext) -> CUresult,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> CUresult,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut CUdeviceptr, usize) -> CUresult,
    pub cuMemFree_v2: unsafe extern "C" fn(CUdeviceptr) -> CUresult,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CUresult,
    pub cuMemHostGetDevicePointer_v2:
        unsafe extern "C" fn(*mut CUdeviceptr, *mut c_void, c_uint) -> CUresult,
    pub cuMemFreeHost: unsafe extern "C" fn(*mut c_void) -> CUresult,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    pub cuMemcpyHtoDAsync_v2:
        unsafe extern "C" fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult,
    pub cuMemcpyDtoHAsync_v2:
        unsafe extern "C" fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult,
    pub cuMemsetD8_v2: unsafe extern "C" fn(CUdeviceptr, u8, usize) -> CUresult,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut CUmodule, *const c_void) -> CUresult,
    pub cuModuleUnload: unsafe extern "C" fn(CUmodule) -> CUresult,
    pub cuModuleGetFunction:
        unsafe extern "C" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    pub cuFuncGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, CUfunction) -> CUresult,
    pub cuFuncSetAttribute: unsafe extern "C" fn(CUfunction, c_int, c_int) -> CUresult,
    pub cuOccupancyMaxActiveBlocksPerMultiprocessor:
        unsafe extern "C" fn(*mut c_int, CUfunction, c_int, usize) -> CUresult,
    pub cuLaunchKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuLaunchCooperativeKernel: unsafe extern "C" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
    ) -> CUresult,
    pub cuStreamCreate: unsafe extern "C" fn(*mut CUstream, c_uint) -> CUresult,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuStreamSynchronize: unsafe extern "C" fn(CUstream) -> CUresult,
    pub cuEventCreate: unsafe extern "C" fn(*mut CUevent, c_uint) -> CUresult,
    pub cuEventRecord: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    pub cuEventSynchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, CUevent, CUevent) -> CUresult,
    pub cuEventDestroy_v2: unsafe extern "C" fn(CUevent) -> CUresult,
    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(CUstream, c_int) -> CUresult,
    pub cuStreamEndCapture: unsafe extern "C" fn(CUstream, *mut CUgraph) -> CUresult,
    pub cuGraphInstantiateWithFlags:
        unsafe extern "C" fn(*mut CUgraphExec, CUgraph, u64) -> CUresult,
    pub cuGraphLaunch: unsafe extern "C" fn(CUgraphExec, CUstream) -> CUresult,
    pub cuGraphDestroy: unsafe extern "C" fn(CUgraph) -> CUresult,
    pub cuGraphExecDestroy: unsafe extern "C" fn(CUgraphExec) -> CUresult,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    pub fn load() -> Result<Self, String> {
        unsafe {
            let lib = load_lib("libcuda.so.1", false)
                .or_else(|_| load_lib("libcuda.so", false))?;
            Ok(Self {
                _lib: lib,
                cuInit: load_sym(lib, "cuInit")?,
                cuDeviceGet: load_sym(lib, "cuDeviceGet")?,
                cuDeviceGetName: load_sym(lib, "cuDeviceGetName")?,
                cuDeviceGetAttribute: load_sym(lib, "cuDeviceGetAttribute")?,
                cuCtxCreate_v2: load_sym(lib, "cuCtxCreate_v2")?,
                cuCtxDestroy_v2: load_sym(lib, "cuCtxDestroy_v2")?,
                cuCtxSetCurrent: load_sym(lib, "cuCtxSetCurrent")?,
                cuCtxSynchronize: load_sym(lib, "cuCtxSynchronize")?,
                cuMemAlloc_v2: load_sym(lib, "cuMemAlloc_v2")?,
                cuMemFree_v2: load_sym(lib, "cuMemFree_v2")?,
                cuMemHostAlloc: load_sym(lib, "cuMemHostAlloc")?,
                cuMemHostGetDevicePointer_v2: load_sym(lib, "cuMemHostGetDevicePointer_v2")?,
                cuMemFreeHost: load_sym(lib, "cuMemFreeHost")?,
                cuMemcpyHtoD_v2: load_sym(lib, "cuMemcpyHtoD_v2")?,
                cuMemcpyDtoH_v2: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cuMemcpyHtoDAsync_v2: load_sym(lib, "cuMemcpyHtoDAsync_v2")?,
                cuMemcpyDtoHAsync_v2: load_sym(lib, "cuMemcpyDtoHAsync_v2")?,
                cuMemsetD8_v2: load_sym(lib, "cuMemsetD8_v2")?,
                cuModuleLoadData: load_sym(lib, "cuModuleLoadData")?,
                cuModuleUnload: load_sym(lib, "cuModuleUnload")?,
                cuModuleGetFunction: load_sym(lib, "cuModuleGetFunction")?,
                cuFuncGetAttribute: load_sym(lib, "cuFuncGetAttribute")?,
                cuFuncSetAttribute: load_sym(lib, "cuFuncSetAttribute")?,
                cuOccupancyMaxActiveBlocksPerMultiprocessor: load_sym(
                    lib,
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                )?,
                cuLaunchKernel: load_sym(lib, "cuLaunchKernel")?,
                cuLaunchCooperativeKernel: load_sym(lib, "cuLaunchCooperativeKernel")?,
                cuStreamCreate: load_sym(lib, "cuStreamCreate")?,
                cuStreamDestroy_v2: load_sym(lib, "cuStreamDestroy_v2")?,
                cuStreamSynchronize: load_sym(lib, "cuStreamSynchronize")?,
                cuEventCreate: load_sym(lib, "cuEventCreate")?,
                cuEventRecord: load_sym(lib, "cuEventRecord")?,
                cuEventSynchronize: load_sym(lib, "cuEventSynchronize")?,
                cuEventElapsedTime: load_sym(lib, "cuEventElapsedTime")?,
                cuEventDestroy_v2: load_sym(lib, "cuEventDestroy_v2")?,
                cuStreamBeginCapture_v2: load_sym(lib, "cuStreamBeginCapture_v2")?,
                cuStreamEndCapture: load_sym(lib, "cuStreamEndCapture")?,
                cuGraphInstantiateWithFlags: load_sym(lib, "cuGraphInstantiateWithFlags")?,
                cuGraphLaunch: load_sym(lib, "cuGraphLaunch")?,
                cuGraphDestroy: load_sym(lib, "cuGraphDestroy")?,
                cuGraphExecDestroy: load_sym(lib, "cuGraphExecDestroy")?,
            })
        }
    }
}

pub struct NvrtcLib {
    _lib: *mut c_void,
    pub nvrtcCreateProgram: unsafe extern "C" fn(
        *mut nvrtcProgram,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> nvrtcResult,
    pub nvrtcDestroyProgram: unsafe extern "C" fn(*mut nvrtcProgram) -> nvrtcResult,
    pub nvrtcCompileProgram:
        unsafe extern "C" fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult,
    pub nvrtcGetPTXSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    pub nvrtcGetPTX: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
    pub nvrtcGetProgramLogSize: unsafe extern "C" fn(nvrtcProgram, *mut usize) -> nvrtcResult,
    pub nvrtcGetProgramLog: unsafe extern "C" fn(nvrtcProgram, *mut c_char) -> nvrtcResult,
}

unsafe impl Send for NvrtcLib {}
unsafe impl Sync for NvrtcLib {}

fn discover_nvrtc_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(p) = env::var("LAINV_NVRTC_PATH") {
        if !p.is_empty() {
            out.push(PathBuf::from(p));
        }
    }
    // Check standard system paths first
    out.push(PathBuf::from("libnvrtc.so.12"));
    out.push(PathBuf::from("libnvrtc.so"));

    // Auto-discover pip-installed nvidia-cuda-nvrtc-cu12 inside common venvs
    let mut roots = Vec::new();
    if let Ok(venv) = env::var("VIRTUAL_ENV") {
        roots.push(PathBuf::from(venv));
    }
    if let Ok(cwd) = env::current_dir() {
        roots.push(cwd.join(".venv"));
    }
    if let Ok(home) = env::var("HOME") {
        let h = PathBuf::from(home);
        roots.push(h.join(".venv"));
    }
    for root in roots {
        let mut check_roots = vec![root.clone()];
        // Also follow `.pth` files or sibling venvs pointed to by pyvenv.cfg/site-packages
        if let Ok(canon) = fs::canonicalize(&root) {
            if canon != root {
                check_roots.push(canon);
            }
        }
        if let Ok(entries) = fs::read_dir(root.join("lib")) {
            for ent in entries.flatten() {
                let sp = ent.path().join("site-packages");
                if let Ok(sp_ents) = fs::read_dir(&sp) {
                    for se in sp_ents.flatten() {
                        if se.path().extension().and_then(|e| e.to_str()) == Some("pth") {
                            if let Ok(txt) = fs::read_to_string(se.path()) {
                                for line in txt.lines() {
                                    let l = line.trim();
                                    if !l.is_empty() && !l.starts_with('#') && !l.starts_with("import ") {
                                        let p = PathBuf::from(l).join("nvidia/cuda_nvrtc/lib");
                                        if p.is_dir() {
                                            let so12 = p.join("libnvrtc.so.12");
                                            if so12.exists() {
                                                out.push(so12);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for r in check_roots {
            let lib_dir = r.join("lib");
            if let Ok(entries) = fs::read_dir(&lib_dir) {
                for ent in entries.flatten() {
                    let cand_dir = ent.path().join("site-packages/nvidia/cuda_nvrtc/lib");
                    if cand_dir.is_dir() {
                        let so12 = cand_dir.join("libnvrtc.so.12");
                        if so12.exists() {
                            out.push(so12);
                        }
                        let so = cand_dir.join("libnvrtc.so");
                        if so.exists() {
                            out.push(so);
                        }
                    }
                }
            }
        }
    }
    out
}

impl NvrtcLib {
    pub fn load() -> Result<Self, String> {
        let candidates = discover_nvrtc_candidates();
        let mut last_err = String::from("no libnvrtc candidates found");
        for path in candidates {
            // If path has a parent dir, preload libnvrtc-builtins.so* from the same directory with RTLD_GLOBAL
            // so NVRTC can resolve its builtins without requiring LD_LIBRARY_PATH!
            if let Some(dir) = path.parent() {
                if dir.is_dir() {
                    if let Ok(ents) = fs::read_dir(dir) {
                        for ent in ents.flatten() {
                            let fname = ent.file_name();
                            let s = fname.to_string_lossy();
                            if s.starts_with("libnvrtc-builtins.so") {
                                let _ = unsafe { load_lib(&ent.path().to_string_lossy(), true) };
                            }
                        }
                    }
                }
            }
            match unsafe { load_lib(&path.to_string_lossy(), false) } {
                Ok(lib) => unsafe {
                    return Ok(Self {
                        _lib: lib,
                        nvrtcCreateProgram: load_sym(lib, "nvrtcCreateProgram")?,
                        nvrtcDestroyProgram: load_sym(lib, "nvrtcDestroyProgram")?,
                        nvrtcCompileProgram: load_sym(lib, "nvrtcCompileProgram")?,
                        nvrtcGetPTXSize: load_sym(lib, "nvrtcGetPTXSize")?,
                        nvrtcGetPTX: load_sym(lib, "nvrtcGetPTX")?,
                        nvrtcGetProgramLogSize: load_sym(lib, "nvrtcGetProgramLogSize")?,
                        nvrtcGetProgramLog: load_sym(lib, "nvrtcGetProgramLog")?,
                    });
                },
                Err(e) => {
                    last_err = e;
                }
            }
        }
        Err(format!(
            "Failed to load libnvrtc (set LAINV_NVRTC_PATH if installed elsewhere): {last_err}"
        ))
    }

    /// Compile CUDA C++ source to PTX with on-disk caching in `~/.cache/lainv_cuda/`.
    pub fn compile_ptx_cached(
        &self,
        name: &str,
        src: &str,
        options: &[String],
    ) -> Result<Vec<u8>, String> {
        let mut hasher = DefaultHasher::new();
        name.hash(&mut hasher);
        src.hash(&mut hasher);
        options.hash(&mut hasher);
        let key = format!("{name}_{:016x}.ptx", hasher.finish());

        let cache_dir = env::var("HOME")
            .map(|h| PathBuf::from(h).join(".cache/lainv_cuda"))
            .unwrap_or_else(|_| PathBuf::from("/tmp/lainv_cuda"));
        let cache_path = cache_dir.join(&key);
        if let Ok(bytes) = fs::read(&cache_path) {
            if !bytes.is_empty() && bytes.ends_with(&[0]) {
                return Ok(bytes);
            }
        }

        let ptx = self.compile_ptx(name, src, options)?;
        if fs::create_dir_all(&cache_dir).is_ok() {
            let _ = fs::write(&cache_path, &ptx);
        }
        Ok(ptx)
    }

    pub fn compile_ptx(
        &self,
        name: &str,
        src: &str,
        options: &[String],
    ) -> Result<Vec<u8>, String> {
        let c_src = CString::new(src).map_err(|e| format!("NUL in CUDA source: {e}"))?;
        let c_name = CString::new(name).map_err(|e| format!("NUL in program name: {e}"))?;
        let c_opts: Vec<CString> = options
            .iter()
            .map(|s| CString::new(s.as_str()).map_err(|e| format!("NUL in option: {e}")))
            .collect::<Result<_, _>>()?;
        let opt_ptrs: Vec<*const c_char> = c_opts.iter().map(|s| s.as_ptr()).collect();

        unsafe {
            let mut prog: nvrtcProgram = ptr::null_mut();
            let r = (self.nvrtcCreateProgram)(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            );
            if r != NVRTC_SUCCESS {
                return Err(format!("nvrtcCreateProgram({name}) failed with code {r}"));
            }
            let comp_r = (self.nvrtcCompileProgram)(
                prog,
                opt_ptrs.len() as c_int,
                if opt_ptrs.is_empty() {
                    ptr::null()
                } else {
                    opt_ptrs.as_ptr()
                },
            );

            let mut log_size: usize = 0;
            let _ = (self.nvrtcGetProgramLogSize)(prog, &mut log_size);
            let mut log_buf = vec![0u8; log_size.max(1)];
            if log_size > 1 {
                let _ = (self.nvrtcGetProgramLog)(prog, log_buf.as_mut_ptr() as *mut c_char);
            }
            let log_str = CStr::from_bytes_until_nul(&log_buf)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default();

            if comp_r != NVRTC_SUCCESS {
                let _ = (self.nvrtcDestroyProgram)(&mut prog);
                return Err(format!(
                    "nvrtcCompileProgram({name}) failed (code {comp_r}):\n{log_str}"
                ));
            }

            let mut ptx_size: usize = 0;
            let r_sz = (self.nvrtcGetPTXSize)(prog, &mut ptx_size);
            if r_sz != NVRTC_SUCCESS {
                let _ = (self.nvrtcDestroyProgram)(&mut prog);
                return Err(format!("nvrtcGetPTXSize failed: {r_sz}"));
            }
            let mut ptx = vec![0u8; ptx_size];
            let r_ptx = (self.nvrtcGetPTX)(prog, ptx.as_mut_ptr() as *mut c_char);
            let _ = (self.nvrtcDestroyProgram)(&mut prog);
            if r_ptx != NVRTC_SUCCESS {
                return Err(format!("nvrtcGetPTX failed: {r_ptx}"));
            }
            if !ptx.ends_with(&[0]) {
                ptx.push(0);
            }
            Ok(ptx)
        }
    }
}

pub fn check_cu(res: CUresult, op: &str) -> Result<(), String> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA Driver error in {op}: code {res}"))
    }
}

pub struct CudaContext {
    pub drv: CudaDriver,
    pub nvrtc: NvrtcLib,
    pub device: CUdevice,
    pub ctx: CUcontext,
    pub stream: CUstream,
    pub device_name: String,
    pub sm_count: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub cooperative_launch: bool,
    pub max_shared_optin: i32,
    pub clock_rate_khz: i32,
    pub l2_cache_bytes: i32,
}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        let drv = CudaDriver::load()?;
        let nvrtc = NvrtcLib::load()?;
        unsafe {
            check_cu((drv.cuInit)(0), "cuInit")?;
            let mut device: CUdevice = 0;
            check_cu((drv.cuDeviceGet)(&mut device, device_ordinal), "cuDeviceGet")?;

            let mut name_buf = [0u8; 256];
            check_cu(
                (drv.cuDeviceGetName)(name_buf.as_mut_ptr() as *mut c_char, 256, device),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_bytes_until_nul(&name_buf)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "CUDA Device".to_string());

            let get_attr = |attr: c_int| -> Result<i32, String> {
                let mut v: c_int = 0;
                check_cu(
                    (drv.cuDeviceGetAttribute)(&mut v, attr, device),
                    "cuDeviceGetAttribute",
                )?;
                Ok(v)
            };
            let sm_count = get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
            let cc_major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let cc_minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let cooperative_launch = get_attr(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH)? != 0;
            let max_shared_optin =
                get_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?;
            let clock_rate_khz = get_attr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE).unwrap_or(0);
            let l2_cache_bytes = get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE).unwrap_or(0);

            let mut ctx: CUcontext = ptr::null_mut();
            // CU_CTX_SCHED_SPIN (1) avoids Linux futex wakeup latency on short B=1 syncs
            check_cu((drv.cuCtxCreate_v2)(&mut ctx, 1, device), "cuCtxCreate_v2")?;
            let mut stream: CUstream = ptr::null_mut();
            check_cu((drv.cuStreamCreate)(&mut stream, 0), "cuStreamCreate")?;

            Ok(Self {
                drv,
                nvrtc,
                device,
                ctx,
                stream,
                device_name,
                sm_count,
                cc_major,
                cc_minor,
                cooperative_launch,
                max_shared_optin,
                clock_rate_khz,
                l2_cache_bytes,
            })
        }
    }

    pub fn make_current(&self) -> Result<(), String> {
        unsafe { check_cu((self.drv.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }

    pub fn arch_flag(&self) -> String {
        format!("--gpu-architecture=compute_{}{}", self.cc_major, self.cc_minor)
    }

    pub fn alloc_dev(&self, nbytes: usize) -> Result<CUdeviceptr, String> {
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            check_cu((self.drv.cuMemAlloc_v2)(&mut ptr, nbytes.max(16)), "cuMemAlloc_v2")?;
        }
        Ok(ptr)
    }

    pub fn alloc_dev_zeroed(&self, nbytes: usize) -> Result<CUdeviceptr, String> {
        let ptr = self.alloc_dev(nbytes)?;
        unsafe {
            check_cu((self.drv.cuMemsetD8_v2)(ptr, 0, nbytes.max(16)), "cuMemsetD8_v2")?;
        }
        Ok(ptr)
    }

    pub fn free_dev(&self, ptr: CUdeviceptr) {
        if ptr != 0 {
            unsafe {
                let _ = (self.drv.cuMemFree_v2)(ptr);
            }
        }
    }

    pub fn memcpy_htod(&self, dst: CUdeviceptr, src: &[u8]) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.drv.cuMemcpyHtoD_v2)(dst, src.as_ptr() as *const c_void, src.len()),
                "cuMemcpyHtoD_v2",
            )
        }
    }

    pub fn memcpy_dtoh(&self, dst: &mut [u8], src: CUdeviceptr) -> Result<(), String> {
        unsafe {
            check_cu(
                (self.drv.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, src, dst.len()),
                "cuMemcpyDtoH_v2",
            )
        }
    }

    pub fn alloc_mapped_host(&self, nbytes: usize) -> Result<(*mut u8, CUdeviceptr), String> {
        unsafe {
            let mut hptr: *mut c_void = ptr::null_mut();
            check_cu(
                (self.drv.cuMemHostAlloc)(
                    &mut hptr,
                    nbytes.max(64),
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                ),
                "cuMemHostAlloc",
            )?;
            let mut dptr: CUdeviceptr = 0;
            check_cu(
                (self.drv.cuMemHostGetDevicePointer_v2)(&mut dptr, hptr, 0),
                "cuMemHostGetDevicePointer_v2",
            )?;
            ptr::write_bytes(hptr as *mut u8, 0, nbytes.max(64));
            Ok((hptr as *mut u8, dptr))
        }
    }

    pub fn free_mapped_host(&self, hptr: *mut u8) {
        if !hptr.is_null() {
            unsafe {
                let _ = (self.drv.cuMemFreeHost)(hptr as *mut c_void);
            }
        }
    }

    pub fn load_module_and_func(
        &self,
        ptx: &[u8],
        func_name: &str,
    ) -> Result<(CUmodule, CUfunction), String> {
        let cname = CString::new(func_name).map_err(|e| format!("invalid func name: {e}"))?;
        unsafe {
            let mut module: CUmodule = ptr::null_mut();
            check_cu(
                (self.drv.cuModuleLoadData)(&mut module, ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            let mut func: CUfunction = ptr::null_mut();
            let r = (self.drv.cuModuleGetFunction)(&mut func, module, cname.as_ptr());
            if r != CUDA_SUCCESS {
                let _ = (self.drv.cuModuleUnload)(module);
                return Err(format!("cuModuleGetFunction({func_name}) failed: {r}"));
            }
            Ok((module, func))
        }
    }

    pub fn sync_stream(&self) -> Result<(), String> {
        unsafe { check_cu((self.drv.cuStreamSynchronize)(self.stream), "cuStreamSynchronize") }
    }

    pub fn func_attr(&self, func: CUfunction, attr: c_int) -> Result<i32, String> {
        let mut val: c_int = 0;
        unsafe {
            check_cu((self.drv.cuFuncGetAttribute)(&mut val, attr, func), "cuFuncGetAttribute")?;
        }
        Ok(val)
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                let _ = (self.drv.cuStreamDestroy_v2)(self.stream);
            }
            if !self.ctx.is_null() {
                let _ = (self.drv.cuCtxDestroy_v2)(self.ctx);
            }
        }
    }
}
