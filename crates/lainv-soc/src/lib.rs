pub mod block;
pub mod datagen;
pub mod datagen_w4;
pub mod mdu;
pub mod net;
pub mod rv32i;
pub mod soc;
pub mod superscalar;

pub use block::{
    VirtBlockDevice, BLK_CMD_ADDR, BLK_CMD_FLUSH, BLK_CMD_READ_SECTOR, BLK_CMD_WRITE_SECTOR,
    BLK_DATA_BUF_BASE, BLK_DATA_BUF_SIZE, BLK_ERR_CODE_ADDR, BLK_ERR_IO_ERROR, BLK_ERR_NO_DISK,
    BLK_ERR_OK, BLK_ERR_OUT_OF_RANGE, BLK_ERR_READONLY, BLK_NUM_SECTORS_ADDR, BLK_SECTOR_IDX_ADDR,
    BLK_SECTOR_SIZE, BLK_STATUS_ADDR, BLK_STATUS_ERROR, BLK_STATUS_PRESENT, BLK_STATUS_READONLY,
    BLK_STATUS_READY,
};
pub use datagen::{generate_batch, TrainingBatch};
pub use datagen_w4::{
    generate_window_batch, WindowTrainingBatch, NUM_W4_SCENARIOS, W4_SCENARIO_NAMES,
};
pub use mdu::{
    decode_rv32m, disassemble_rv32m, eval_rv32m_exact, generate_mdu_batch, is_rv32m_inst,
    run_mdu_radix4_reference, step_mdu_radix4, MduBackend, MduCycleSnapshot, MduOp, MduStepInput,
    MduStepOutput, MduTrainingBatch, ReferenceMduBackend, ALL_MDU_OPS, MDU_FLAG_NEG_OUT,
    MDU_FLAG_SPECIAL_DONE, MDU_PHASE_FINAL, MDU_PHASE_INIT, MDU_PHASE_STEP, MDU_RADIX4_STEPS,
    MDU_TOTAL_CYCLES,
};
#[cfg(target_os = "linux")]
pub use net::LinuxTapBackend;
pub use net::{
    build_arp_reply, build_arp_request, build_eth_frame, build_icmp_echo_request, build_ipv4_frame,
    build_tcp_frame, build_udp_frame, internet_checksum, ipv4_header_checksum,
    transport_pseudo_checksum, verify_ipv4_checksum, LainVNetNic, NetBackend, NullNetBackend,
    PcapTapWrapper, ScriptedNetBackend, ScriptedNetReport, ScriptedStepResult, UserNetBridge,
    UserNetConfig, DEFAULT_GATEWAY_IP, DEFAULT_GATEWAY_MAC, DEFAULT_GUEST_IP, DEFAULT_GUEST_MAC,
    MAX_ETH_FRAME_LEN, NIC_CMD_ADDR, NIC_CMD_RX_POP, NIC_CMD_TX_SEND, NIC_MAC_HI_ADDR,
    NIC_MAC_LO_ADDR, NIC_RX_BUF_BASE, NIC_RX_BUF_SIZE, NIC_RX_LEN_ADDR, NIC_RX_PKTS_ADDR,
    NIC_STATUS_ADDR, NIC_STATUS_LINK_UP, NIC_STATUS_RX_READY, NIC_STATUS_TX_READY, NIC_TX_BUF_BASE,
    NIC_TX_BUF_SIZE, NIC_TX_LEN_ADDR, NIC_TX_PKTS_ADDR, NIC_WAIT_RX_ADDR, SYS_CYCLES_LO_ADDR,
    SYS_MDU_OPS_LO_ADDR, SYS_UPTIME_MS_ADDR, SYS_WINDOWS_LO_ADDR,
};
pub use rv32i::{disassemble, step_rv32i, MemOp, OpKind, StepInput, StepOutput, ALL_OP_KINDS};
pub use soc::{
    ClockMode, CycleSnapshot, EventNotifier, RunOutcome, Soc, SocCheckpoint, SocError,
    UartRxHandle, UartRxState, BACKEND_ID_CUDA_FP16, BACKEND_ID_CUDA_GPUVM_FP16,
    BACKEND_ID_CUDA_GPUVM_W8A16, BACKEND_ID_CUDA_W8A16, BACKEND_ID_PYTORCH, BACKEND_ID_REF,
    DEFAULT_EVT_WAIT_CAP_MS, DEFAULT_NAVI_RAM_SIZE, EVT_ACK_ADDR, EVT_ALL_MASK, EVT_DISK,
    EVT_NET_RX, EVT_PENDING_ADDR, EVT_SW_WAKE_ADDR, EVT_TIMER, EVT_UART_RX, EVT_WAIT_ADDR,
    EVT_WAIT_MASK_ADDR, EVT_WAIT_TIMEOUT_MS_ADDR, EVT_WAKE, RAM_SIZE, SYS_BACKEND_ID_ADDR,
    SYS_CYCLES_HI_ADDR, SYS_IDLE_MS_ADDR, SYS_IDLE_PAUSES_ADDR, SYS_MIN_MARGIN_Q16_ADDR,
    SYS_RAM_BYTES_ADDR, SYS_SHADOW_MISMATCHES_ADDR, SYS_SHUTDOWN_ADDR, SYS_WALL_MS_ADDR,
    SYS_WINDOWS_HI_ADDR, TIMER_CMP_MS_HI_ADDR, TIMER_CMP_MS_LO_ADDR, TIMER_CTRL_ADDR,
    TIMER_CTRL_ARMED, TIMER_CTRL_FIRED, TIMER_NOW_MS_HI_ADDR, TIMER_NOW_MS_LO_ADDR,
    UART_RX_DATA_ADDR, UART_RX_EMPTY, UART_RX_LEN_ADDR, UART_STATUS_ADDR, UART_STATUS_RX_EOF,
    UART_STATUS_RX_READY, UART_STATUS_TX_READY, UART_TX_ADDR,
};
pub use superscalar::{
    diff_window_response, disassemble_window, step_rv32i_window, ReferenceWindowBackend,
    WindowBackend, WindowMismatch, WindowRequest, WindowResponse, WindowRunOutcome, WindowSnapshot,
    WINDOW_WIDTH,
};
