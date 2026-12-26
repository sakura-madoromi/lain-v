//! Loader for flat 64-byte-aligned `.lainv` binary weight packs (`LAINVW4\0` and `LAINVMDU`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;

use crate::ffi::{CUdeviceptr, CudaContext};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Fp16,
    W8A16,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PackHeader {
    pub config: serde_json::Value,
    pub quant_mode: String,
    pub tensors: Vec<TensorMeta>,
}

pub struct GpuWeightPack {
    ctx: Arc<CudaContext>,
    pub magic: [u8; 8],
    pub quant_mode: QuantMode,
    pub config: serde_json::Value,
    pub dev_base: CUdeviceptr,
    pub total_blob_bytes: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

impl GpuWeightPack {
    pub fn load_file(
        ctx: Arc<CudaContext>,
        path: impl AsRef<Path>,
        expected_magic: &[u8; 8],
    ) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|e| format!("Failed to read weight pack {}: {e}", path_ref.display()))?;
        if bytes.len() < 24 {
            return Err(format!("Weight pack {} too short ({} bytes)", path_ref.display(), bytes.len()));
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        if &magic != expected_magic {
            return Err(format!(
                "Invalid magic in {}: expected {:?}, got {:?}",
                path_ref.display(),
                expected_magic,
                magic
            ));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let qcode = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let _num_tensors = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
        let header_len = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if version != 1 {
            return Err(format!("Unsupported weight pack version {version}"));
        }
        let quant_mode = match qcode {
            0 => QuantMode::Fp16,
            1 => QuantMode::W8A16,
            _ => return Err(format!("Unknown quant_mode code {qcode}")),
        };
        let header_end = 24 + header_len;
        if header_end > bytes.len() {
            return Err("Truncated header JSON in weight pack".to_string());
        }
        let header: PackHeader = serde_json::from_slice(&bytes[24..header_end])
            .map_err(|e| format!("Failed to parse weight pack header JSON: {e}"))?;
        let pad = (64 - (header_end % 64)) % 64;
        let data_start = header_end + pad;
        if data_start > bytes.len() {
            return Err("Truncated payload padding in weight pack".to_string());
        }
        let blob = &bytes[data_start..];
        let dev_base = ctx.alloc_dev(blob.len())?;
        if let Err(e) = ctx.memcpy_htod(dev_base, blob) {
            ctx.free_dev(dev_base);
            return Err(e);
        }

        let mut tensors = HashMap::with_capacity(header.tensors.len());
        for meta in header.tensors {
            if meta.offset + meta.nbytes > blob.len() {
                ctx.free_dev(dev_base);
                return Err(format!("Tensor {} extends beyond weight pack blob", meta.name));
            }
            tensors.insert(meta.name.clone(), meta);
        }

        Ok(Self {
            ctx,
            magic,
            quant_mode,
            config: header.config,
            dev_base,
            total_blob_bytes: blob.len(),
            tensors,
        })
    }

    pub fn ptr(&self, name: &str) -> Result<CUdeviceptr, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor '{name}' in weight pack"))?;
        Ok(self.dev_base + meta.offset as u64)
    }

    pub fn opt_ptr(&self, name: &str) -> CUdeviceptr {
        self.tensors
            .get(name)
            .map(|m| self.dev_base + m.offset as u64)
            .unwrap_or(0)
    }
}

impl Drop for GpuWeightPack {
    fn drop(&mut self) {
        self.ctx.free_dev(self.dev_base);
    }
}
