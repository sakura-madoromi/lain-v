import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  Cpu,
  FolderOpen,
  GitBranch,
  HardDrive,
  Loader2,
  Play,
  Send,
  SlidersHorizontal,
  Terminal,
  Trash2,
} from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import { BackendKind, PrecisionKind } from "../types/protocol";
import {
  FALLBACK_PRESETS,
  FluentButton,
  PRESET_ZH_MAP,
  PanelHeader,
  SegmentedControl,
  SettingsExpander,
  StatusBadge,
  formatNum,
  getPresetTitleZh,
} from "../components/Primitives";

const QUICK_CMDS = ["uname", "neural", "ls /bin", "run /bin/hello.elf", "help", "ps"];

export function Workspace00Run() {
  const sessionState = useObservatoryStore((s) => s.sessionState);
  const probePacket = useObservatoryStore((s) => s.probePacket);
  const selectedEntry = useObservatoryStore((s) => s.selectedEntry);
  const uartOutput = useObservatoryStore((s) => s.uartOutput);
  const precision = useObservatoryStore((s) => s.precision);
  const isLoadingAction = useObservatoryStore((s) => s.isLoadingAction);
  const scenarioBusy = useObservatoryStore((s) => s.scenarioBusy);
  const health = useObservatoryStore((s) => s.health);

  const loadPreset = useObservatoryStore((s) => s.loadPreset);
  const loadCustom = useObservatoryStore((s) => s.loadCustom);
  const control = useObservatoryStore((s) => s.control);
  const sendUart = useObservatoryStore((s) => s.sendUart);
  const setPrecision = useObservatoryStore((s) => s.setPrecision);
  const setActiveLayer = useObservatoryStore((s) => s.setActiveLayer);
  const startScenarioRaw = useObservatoryStore((s) => s.startScenarioRaw);
  const startScenarioBranch = useObservatoryStore((s) => s.startScenarioBranch);
  const startScenarioNavios = useObservatoryStore((s) => s.startScenarioNavios);

  const [selectedBackend, setSelectedBackend] = useState<BackendKind>("ref");
  const [customElf, setCustomElf] = useState("");
  const [customDisk, setCustomDisk] = useState("");
  const [customOpen, setCustomOpen] = useState(false);
  const [uartInput, setUartInput] = useState("");
  const [clearedAt, setClearedAt] = useState(0);
  const termEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (sessionState?.backend) {
      setSelectedBackend(sessionState.backend);
    }
  }, [sessionState?.backend]);

  const visibleUart = uartOutput.slice(clearedAt);

  useEffect(() => {
    termEndRef.current?.scrollIntoView({ behavior: "auto" });
  }, [visibleUart]);

  const presets =
    sessionState?.presets && sessionState.presets.length > 0
      ? sessionState.presets
      : FALLBACK_PRESETS;

  const stats = sessionState?.stats;
  const mismatchCount = stats?.shadow_mismatches ?? 0;

  const handleSendUart = async (raw?: string) => {
    const text = raw !== undefined ? raw : uartInput;
    if (!text.length && raw === undefined) return;
    await sendUart(text.endsWith("\n") ? text : text + "\n");
    if (raw === undefined) setUartInput("");
  };

  const activeEntry = selectedEntry ?? sessionState?.last_entry ?? null;
  const activeWinIdx = probePacket?.header?.window_idx ?? activeEntry?.window_idx ?? null;
  const activeTitle = getPresetTitleZh(
    sessionState?.active_preset,
    sessionState?.elf_path?.split("/").pop() ?? "当前程序",
  );
  const isSquashed = Boolean(
    activeEntry?.response?.squashed_by_branch || activeEntry?.squashed_by_branch,
  );

  const scenarios = [
    {
      id: "raw" as const,
      title: "观察数据前递与消融 S0.SA.H2",
      description: "自动加载快速排序并停在多跳 RAW 窗口，直接进入剖析台体验关闭前递头导致的级联报错",
      icon: Activity,
      tone: "accent" as const,
      onClick: () => void startScenarioRaw(),
    },
    {
      id: "branch" as const,
      title: "观察分支推测执行与冲刷",
      description: "自动停在条件跳转窗口，实时观看被冲刷指令先算出再转负撤销的波形",
      icon: GitBranch,
      tone: "crimson" as const,
      onClick: () => void startScenarioBranch(),
    },
    {
      id: "navios" as const,
      title: "启动 NAVI OS 交互终端",
      description: "加载自研 RV32IM 微型操作系统与虚拟磁盘，直接在下方终端输入命令",
      icon: Terminal,
      tone: "emerald" as const,
      onClick: () => void startScenarioNavios(),
    },
  ];

  const toneColor = (tone: "accent" | "crimson" | "emerald") =>
    tone === "crimson"
      ? "var(--crimson-fg)"
      : tone === "emerald"
        ? "var(--emerald-fg)"
        : "var(--accent)";

  const engineDescription =
    selectedBackend === "ref"
      ? "高速参考引擎（瞬间快进，暂停时自动由 GPU 神经模型展开内部状态）"
      : "实时神经引擎（逐窗口由本地 GPU 神经网络运行）";

  return (
    <div className="flex h-full flex-col gap-3 overflow-y-auto p-4">
      {/* Top Hero Strip: 3 One-Click Guided Scenario Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5 shrink-0">
        {scenarios.map((sc) => {
          const Icon = sc.icon;
          const busy = scenarioBusy === sc.id;
          return (
            <button
              key={sc.id}
              type="button"
              disabled={isLoadingAction}
              onClick={sc.onClick}
              className="fluent-card-interactive group flex flex-col justify-between gap-2.5 px-4 py-3.5 text-left cursor-pointer disabled:opacity-55 disabled:cursor-not-allowed"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  {busy ? (
                    <Loader2
                      strokeWidth={1.9}
                      className="h-4.5 w-4.5 shrink-0 animate-spin"
                      style={{ color: toneColor(sc.tone) }}
                    />
                  ) : (
                    <Icon
                      strokeWidth={1.75}
                      className="h-4.5 w-4.5 shrink-0"
                      style={{ color: toneColor(sc.tone) }}
                    />
                  )}
                  <span
                    className="text-[13.5px] font-semibold leading-snug"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {sc.title}
                  </span>
                </div>
                <ArrowRight
                  strokeWidth={1.7}
                  className="h-4 w-4 shrink-0 mt-0.5 transition-transform group-hover:translate-x-0.5"
                  style={{ color: "var(--text-muted)" }}
                />
              </div>
              <p
                className="text-[12px] leading-relaxed"
                style={{ color: "var(--text-secondary)" }}
              >
                {sc.description}
              </p>
            </button>
          );
        })}
      </div>

      {/* Slim status banner if a window is already probed */}
      {probePacket && activeWinIdx != null && (
        <div
          className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border px-4 py-2 text-[12.5px] shrink-0"
          style={{
            backgroundColor: "var(--accent-soft-bg)",
            borderColor: "var(--accent-soft-border)",
          }}
        >
          <div className="flex items-center gap-2 flex-wrap min-w-0">
            <span
              className="h-2 w-2 rounded-full shrink-0"
              style={{ backgroundColor: "var(--accent)" }}
            />
            <span style={{ color: "var(--text-primary)" }}>
              当前已停在 <strong>{activeTitle}</strong> ·{" "}
              <span className="font-mono-num">窗口 #{activeWinIdx}</span>
              {activeEntry && activeEntry.raw_depth > 0
                ? `（RAW 深度 ${activeEntry.raw_depth}）`
                : isSquashed
                  ? "（分支跳转冲刷）"
                  : ""}
            </span>
          </div>
          <FluentButton
            size="sm"
            variant="accent"
            onClick={() => setActiveLayer(1)}
          >
            <span>打开剖析台</span>
            <ArrowRight strokeWidth={1.7} className="h-3.5 w-3.5" />
          </FluentButton>
        </div>
      )}

      {/* Main 2-Column Split */}
      <div className="grid flex-1 min-h-[420px] grid-cols-1 lg:grid-cols-12 gap-3">
        {/* Left: Program Loader + Engine Settings */}
        <div className="lg:col-span-6 flex flex-col gap-3 min-h-0">
          {/* Preset Program Cards */}
          <div className="fluent-card flex flex-col flex-1 min-h-0">
            <PanelHeader
              title="预设程序与系统镜像"
              subtitle="点击卡片即可加载到虚拟机，暂停后会自动采集探针状态"
              right={
                <span className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                  共 {presets.length} 项
                </span>
              }
            />
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 p-3.5 overflow-y-auto">
              {presets.map((preset) => {
                const isActive = sessionState?.active_preset === preset.id;
                const zhMeta = PRESET_ZH_MAP[preset.id];
                const missing = preset.exists === false;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isLoadingAction || missing}
                    onClick={() => void loadPreset(preset.id, selectedBackend, preset.disk_path)}
                    className="group flex flex-col items-start justify-between rounded-[8px] border p-3 text-left transition-all duration-150 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed active:scale-[0.99]"
                    style={
                      isActive
                        ? {
                            backgroundColor: "var(--accent-soft-bg)",
                            borderColor: "var(--accent-soft-border)",
                          }
                        : {
                            backgroundColor: "var(--well-bg)",
                            borderColor: "var(--divider)",
                          }
                    }
                  >
                    <div className="flex w-full items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        {preset.disk_path ? (
                          <HardDrive
                            strokeWidth={1.7}
                            className="h-4 w-4 shrink-0"
                            style={{ color: "var(--accent)" }}
                          />
                        ) : (
                          <Cpu
                            strokeWidth={1.7}
                            className="h-4 w-4 shrink-0"
                            style={{ color: isActive ? "var(--accent)" : "var(--text-secondary)" }}
                          />
                        )}
                        <span
                          className="text-[13px] font-semibold truncate"
                          style={{ color: "var(--text-primary)" }}
                        >
                          {zhMeta?.title ?? preset.name ?? preset.id}
                        </span>
                      </div>
                      {isActive ? (
                        <StatusBadge tone="accent">已加载</StatusBadge>
                      ) : preset.disk_path ? (
                        <StatusBadge tone="neutral">含磁盘</StatusBadge>
                      ) : missing ? (
                        <StatusBadge tone="amber">未找到</StatusBadge>
                      ) : null}
                    </div>
                    <p
                      className="mt-1.5 text-[12px] leading-relaxed"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {zhMeta?.description ?? preset.description ?? preset.elf_path}
                    </p>
                    <div
                      className="mt-2.5 flex w-full items-center justify-between font-mono-num text-[11px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      <span className="truncate">{preset.elf_path}</span>
                      <Play
                        strokeWidth={1.7}
                        className="h-3.5 w-3.5 shrink-0 ml-2 transition-transform group-hover:translate-x-0.5"
                        style={{ color: isActive ? "var(--accent)" : "var(--text-muted)" }}
                      />
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Runtime Engine & Precision */}
          <div className="fluent-card shrink-0">
            <PanelHeader
              icon={<SlidersHorizontal strokeWidth={1.7} className="h-4 w-4" />}
              title="运行引擎与探针精度"
              right={
                <StatusBadge tone={health?.probe_ready ? "emerald" : "amber"} dot>
                  {health?.probe_ready ? "探针就绪" : "按需加载"}
                </StatusBadge>
              }
            />
            <div className="flex flex-col gap-3 p-4">
              <div className="flex flex-col gap-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                    执行引擎
                  </span>
                  <SegmentedControl<BackendKind>
                    ariaLabel="执行引擎"
                    value={selectedBackend}
                    onChange={(b) => {
                      setSelectedBackend(b);
                      if (sessionState?.loaded && sessionState.backend !== b) {
                        void control("set_backend", undefined, b);
                      }
                    }}
                    options={[
                      { id: "ref", label: "高速参考引擎" },
                      { id: "local_neural", label: "实时神经引擎" },
                    ]}
                  />
                </div>
                <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                  {engineDescription}
                </p>
              </div>

              <div
                className="flex flex-wrap items-center justify-between gap-2 pt-3"
                style={{ borderTop: "1px solid var(--divider-subtle)" }}
              >
                <div>
                  <div className="text-[13px] font-medium" style={{ color: "var(--text-primary)" }}>
                    探针精度
                  </div>
                  <div className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                    FP32 用于精确归因与一致性核对，FP16 用于加速采样
                  </div>
                </div>
                <SegmentedControl<PrecisionKind>
                  ariaLabel="探针精度"
                  value={precision}
                  onChange={setPrecision}
                  options={[
                    { id: "fp32", label: "FP32" },
                    { id: "fp16", label: "FP16" },
                  ]}
                />
              </div>
            </div>
          </div>

          {/* Collapsible Custom ELF / Disk Loader */}
          <SettingsExpander
            open={customOpen}
            onToggle={() => setCustomOpen((v) => !v)}
            header={
              <div className="flex items-center gap-2.5">
                <FolderOpen
                  strokeWidth={1.7}
                  className="h-4 w-4 shrink-0"
                  style={{ color: "var(--text-secondary)" }}
                />
                <div>
                  <div className="text-[13px] font-semibold" style={{ color: "var(--text-primary)" }}>
                    加载自定义 ELF 与磁盘镜像
                  </div>
                  <div className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                    指定仓库内或本机路径的 RV32IM 可执行文件
                  </div>
                </div>
              </div>
            }
          >
            <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
              <div className="sm:col-span-6">
                <label className="block text-[12px] mb-1" style={{ color: "var(--text-secondary)" }}>
                  ELF 文件路径
                </label>
                <input
                  type="text"
                  value={customElf}
                  onChange={(e) => setCustomElf(e.target.value)}
                  placeholder="examples/build/fib.elf"
                  className="fluent-input w-full px-2.5 py-1.5 font-mono-num text-[12px]"
                />
              </div>
              <div className="sm:col-span-4">
                <label className="block text-[12px] mb-1" style={{ color: "var(--text-secondary)" }}>
                  磁盘镜像（可选）
                </label>
                <input
                  type="text"
                  value={customDisk}
                  onChange={(e) => setCustomDisk(e.target.value)}
                  placeholder="navios/build/navios_disk.img"
                  className="fluent-input w-full px-2.5 py-1.5 font-mono-num text-[12px]"
                />
              </div>
              <div className="sm:col-span-2 flex items-end">
                <FluentButton
                  variant="accent"
                  disabled={!customElf.trim() || isLoadingAction}
                  onClick={() =>
                    void loadCustom(customElf.trim(), customDisk.trim() || null, selectedBackend)
                  }
                  className="w-full h-[34px]"
                >
                  加载
                </FluentButton>
              </div>
            </div>
          </SettingsExpander>
        </div>

        {/* Right: Interactive UART Terminal + Compact 6-Metric Summary Grid */}
        <div className="lg:col-span-6 flex flex-col gap-3 min-h-0">
          <div className="fluent-card flex flex-col flex-1 min-h-[300px] overflow-hidden">
            <PanelHeader
              icon={<Terminal strokeWidth={1.7} className="h-4 w-4" />}
              title="交互式 UART 串口终端"
              right={
                <div className="flex items-center gap-2">
                  {sessionState?.halted && <StatusBadge tone="amber">已停机</StatusBadge>}
                  {sessionState?.running && (
                    <StatusBadge tone="emerald" dot>
                      运行中
                    </StatusBadge>
                  )}
                  <button
                    type="button"
                    onClick={() => setClearedAt(uartOutput.length)}
                    className="flex h-7 w-7 items-center justify-center rounded-[6px] cursor-pointer transition-colors hover:bg-[var(--nav-hover)]"
                    style={{ color: "var(--text-muted)" }}
                    title="清空终端显示"
                  >
                    <Trash2 strokeWidth={1.7} className="h-3.5 w-3.5" />
                  </button>
                </div>
              }
            />

            {/* Quick NAVI OS Commands */}
            <div
              className="flex items-center gap-1.5 px-3.5 py-2 overflow-x-auto shrink-0"
              style={{
                borderBottom: "1px solid var(--divider-subtle)",
                backgroundColor: "var(--well-bg-subtle)",
              }}
            >
              <span className="text-[12px] shrink-0 mr-1" style={{ color: "var(--text-muted)" }}>
                快捷命令
              </span>
              {QUICK_CMDS.map((cmd) => (
                <button
                  key={cmd}
                  type="button"
                  disabled={!sessionState?.loaded}
                  onClick={() => void handleSendUart(cmd)}
                  className="rounded-full border px-2.5 py-0.5 font-mono-num text-[11px] whitespace-nowrap cursor-pointer transition-colors hover:bg-[var(--control-bg-hover)] disabled:opacity-40 disabled:cursor-not-allowed shrink-0"
                  style={{
                    backgroundColor: "var(--control-bg)",
                    borderColor: "var(--control-border)",
                    color: "var(--text-secondary)",
                  }}
                >
                  {cmd}
                </button>
              ))}
            </div>

            {/* Monospace Output Well */}
            <div
              className="flex-1 min-h-0 overflow-y-auto px-4 py-3 font-mono-num text-[12.5px] leading-[1.6] whitespace-pre-wrap break-words"
              style={{
                backgroundColor: "var(--term-bg)",
                color: "var(--term-text)",
              }}
            >
              {visibleUart ? (
                visibleUart
              ) : (
                <span style={{ color: "var(--term-muted)" }}>
                  {sessionState?.loaded
                    ? "镜像已就绪。点击顶栏「运行」或上方「启动 NAVI OS 交互终端」即可查看串口输出。"
                    : "请先在左侧选择预设程序，或点击上方引导场景直接开始。"}
                </span>
              )}
              <div ref={termEndRef} />
            </div>

            {/* Command Input Bar */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void handleSendUart();
              }}
              className="flex items-center gap-2 px-3.5 py-2.5 shrink-0"
              style={{ borderTop: "1px solid var(--divider-subtle)" }}
            >
              <span
                className="font-mono-num text-[12px] font-semibold shrink-0"
                style={{ color: "var(--accent)" }}
              >
                uart&gt;
              </span>
              <input
                type="text"
                value={uartInput}
                onChange={(e) => setUartInput(e.target.value)}
                placeholder={
                  sessionState?.loaded
                    ? "输入命令发送到客体 Shell（如 ls /bin、run /bin/hello.elf）…"
                    : "请先加载程序镜像…"
                }
                disabled={!sessionState?.loaded}
                className="fluent-input flex-1 px-2.5 py-1.5 font-mono-num text-[12.5px] disabled:opacity-45"
              />
              <FluentButton
                type="submit"
                variant="accent"
                size="sm"
                disabled={!sessionState?.loaded}
              >
                <Send strokeWidth={1.7} className="h-3.5 w-3.5" />
                <span>发送</span>
              </FluentButton>
            </form>
          </div>

          {/* Compact 6-metric summary grid */}
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 shrink-0">
            {[
              { label: "执行周期", value: formatNum(stats?.cycles), color: "var(--text-primary)" },
              { label: "四发射窗口", value: formatNum(stats?.windows), color: "var(--accent)" },
              { label: "IPC", value: formatNum(stats?.ipc, 2), color: "var(--text-primary)" },
              { label: "IPS", value: formatNum(stats?.ips), color: "var(--emerald-fg)" },
              { label: "MDU 乘除", value: formatNum(stats?.mdu_ops), color: "var(--amber-text)" },
              {
                label: "Shadow 失配",
                value: formatNum(mismatchCount),
                color: mismatchCount > 0 ? "var(--crimson-fg)" : "var(--emerald-fg)",
              },
            ].map((item) => (
              <div key={item.label} className="fluent-card px-3.5 py-2.5">
                <div className="text-[11.5px]" style={{ color: "var(--text-muted)" }}>
                  {item.label}
                </div>
                <div
                  className="font-mono-num text-[17px] font-semibold mt-0.5 leading-snug"
                  style={{ color: item.color }}
                >
                  {item.value}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
