//! Hardware and kernel system telemetry accessors.

use navi_abi::AbiSysInfo;

use crate::runtime;

/// Query hardware neural-CPU and OS telemetry snapshot.
#[inline]
pub fn info() -> Result<AbiSysInfo, i32> {
    let api = runtime::api();
    let mut out = AbiSysInfo::default();
    let rc = (api.sys_info)(&mut out);
    if rc < 0 {
        Err(rc)
    } else {
        Ok(out)
    }
}
