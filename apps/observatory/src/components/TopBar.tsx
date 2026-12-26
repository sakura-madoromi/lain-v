import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  Cpu,
  GitBranch,
  HardDrive,
  Moon,
  Pause,
  Play,
  RotateCcw,
  StepForward,
  Sun,
  Wifi,
  WifiOff,
  AlertTriangle,
  X,
  Check,
} from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import { getParityStatus, hex32 } from "../types/protocol";
import {
  FALLBACK_PRESETS,
  FluentButton,
  PRESET_ZH_MAP,
  StatusBadge,
  formatParityZh,
  getPresetTitleZh,
} from "./Primitives";

export function TopBar() {
  const sessionState = useObservatoryStore((s) => s.sessionState);
  const probePacket = useObservatoryStore((s) => s.probePacket);
  const connected = useObservatoryStore((s) => s.connected);
  const wsConnected = useObservatoryStore((s) => s.wsConnected);
  const isProbing = useObservatoryStore((s) => s.isProbing);
  const isLoadingAction = useObservatoryStore((s) => s.isLoadingAction);
  const control = useObservatoryStore((s) => s.control);
  const loadPreset = useObservatoryStore((s) => s.loadPreset);
  const stepAndProbe = useObservatoryStore((s) => s.stepAndProbe);
  const probeCurrentWindow = useObservatoryStore((s) => s.probeCurrentWindow);
  const errorBanner = useObservatoryStore((s) => s.errorBanner);
  const setErrorBanner = useObservatoryStore((s) => s.setErrorBanner);
  const theme = useObservatoryStore((s) => s.theme);
  const toggleTheme = useObservatoryStore((s) => s.toggleTheme);

  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen]);

  const parity = getParityStatus(probePacket);
  const parityMeta = formatParityZh(parity);

  const isRunning = Boolean(sessionState?.running);
  const isLoaded = Boolean(sessionState?.loaded);
  const presets =
    sessionState?.presets && sessionState.presets.length > 0
      ? sessionState.presets
      : FALLBACK_PRESETS;

  const activePresetId = sessionState?.active_preset ?? null;
  const activeProgramTitle = activePresetId
    ? getPresetTitleZh(activePresetId)
    : sessionState?.elf_path?.split("/").pop() ?? "未加载程序";

  return (
    <header className="shrink-0 select-none relative z-30">
      <div className="flex h-[52px] items-center justify-between gap-3 px-3.5">
        {/* Left: Brand + clickable Program Quick-Switcher */}
        <div className="flex items-center gap-2.5 min-w-0">
          <div
            className="flex items-center gap-2.5 pr-3 shrink-0"
            style={{ borderRight: "1px solid var(--divider)" }}
          >
            <div
              className="flex h-7 w-7 items-center justify-center rounded-[7px] shrink-0"
              style={{
                backgroundColor: "var(--accent-soft-bg)",
                border: "1px solid var(--accent-soft-border)",
              }}
            >
              <span
                className="h-2.5 w-2.5 rounded-[3px]"
                style={{ backgroundColor: "var(--accent)" }}
              />
            </div>
            <div className="leading-tight">
              <div
                className="text-[13px] font-semibold tracking-tight whitespace-nowrap"
                style={{ color: "var(--text-primary)" }}
              >
                Lain-V 观测台
              </div>
              <div className="text-[11px] whitespace-nowrap" style={{ color: "var(--text-muted)" }}>
                RV32IM 神经处理器
              </div>
            </div>
          </div>

          {/* Quick-switcher dropdown pill */}
          <div ref={menuRef} className="relative min-w-0">
            <button
              type="button"
              disabled={isLoadingAction}
              onClick={() => setMenuOpen((v) => !v)}
              className="flex items-center gap-2 rounded-full border px-3 py-1 text-[12px] cursor-pointer transition-colors hover:bg-[var(--control-bg-hover)] disabled:opacity-50"
              style={{
                backgroundColor: "var(--control-bg)",
                borderColor: menuOpen ? "var(--accent-soft-border)" : "var(--control-border)",
              }}
              title="点击快速切换预设程序"
            >
              <span
                className="font-medium truncate max-w-[160px]"
                style={{ color: "var(--text-primary)" }}
              >
                {activeProgramTitle}
              </span>
              <span style={{ color: "var(--divider)" }}>·</span>
              <span
                className="shrink-0 text-[11px]"
                style={{
                  color:
                    sessionState?.backend === "local_neural"
                      ? "var(--accent)"
                      : "var(--text-muted)",
                }}
              >
                {sessionState?.backend === "local_neural" ? "神经" : "参考"}
              </span>
              <ChevronDown
                strokeWidth={1.7}
                className={`h-3.5 w-3.5 shrink-0 transition-transform ${menuOpen ? "rotate-180" : ""}`}
                style={{ color: "var(--text-muted)" }}
              />
            </button>

            {menuOpen && (
              <div
                className="fluent-popover-enter absolute left-0 top-full mt-1.5 w-[280px] rounded-[9px] border p-1.5 z-50"
                style={{
                  backgroundColor: "var(--card-bg-elevated)",
                  borderColor: "var(--control-border)",
                  boxShadow: "var(--shadow-popover)",
                }}
              >
                <div
                  className="px-2.5 py-1.5 text-[11px] font-medium"
                  style={{ color: "var(--text-muted)" }}
                >
                  快速切换预设程序
                </div>
                <div className="space-y-0.5">
                  {presets.map((preset) => {
                    const selected = activePresetId === preset.id;
                    const zh = PRESET_ZH_MAP[preset.id];
                    const missing = preset.exists === false;
                    return (
                      <button
                        key={preset.id}
                        type="button"
                        disabled={missing || isLoadingAction}
                        onClick={() => {
                          setMenuOpen(false);
                          void loadPreset(
                            preset.id,
                            sessionState?.backend ?? "ref",
                            preset.disk_path,
                          );
                        }}
                        className="flex w-full items-center justify-between gap-2 rounded-[6px] px-2.5 py-2 text-left cursor-pointer transition-colors hover:bg-[var(--nav-hover)] disabled:opacity-40 disabled:cursor-not-allowed"
                        style={{
                          backgroundColor: selected ? "var(--accent-soft-bg)" : "transparent",
                        }}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          {preset.disk_path ? (
                            <HardDrive
                              strokeWidth={1.7}
                              className="h-3.5 w-3.5 shrink-0"
                              style={{ color: "var(--accent)" }}
                            />
                          ) : (
                            <Cpu
                              strokeWidth={1.7}
                              className="h-3.5 w-3.5 shrink-0"
                              style={{
                                color: selected ? "var(--accent)" : "var(--text-muted)",
                              }}
                            />
                          )}
                          <div className="min-w-0">
                            <div
                              className="text-[12.5px] font-medium truncate"
                              style={{ color: "var(--text-primary)" }}
                            >
                              {zh?.title ?? preset.name ?? preset.id}
                            </div>
                            <div
                              className="font-mono-num text-[10.5px] truncate"
                              style={{ color: "var(--text-muted)" }}
                            >
                              {preset.elf_path}
                            </div>
                          </div>
                        </div>
                        {selected && (
                          <Check
                            strokeWidth={2}
                            className="h-3.5 w-3.5 shrink-0"
                            style={{ color: "var(--accent)" }}
                          />
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Center: Clean GDB/VSCode-style program-level controls (NO manual probe button!) */}
        <div className="flex items-center gap-1.5 shrink-0">
          {isRunning ? (
            <FluentButton
              size="sm"
              variant="crimson"
              onClick={() => void control("pause")}
              disabled={!isLoaded || isLoadingAction}
              title="暂停虚拟机（暂停后自动展开当前窗口的神经内部状态）"
            >
              <Pause strokeWidth={1.7} className="h-3.5 w-3.5" />
              <span>暂停</span>
            </FluentButton>
          ) : (
            <FluentButton
              size="sm"
              variant="accent"
              onClick={() => void control("run")}
              disabled={!isLoaded || isLoadingAction || sessionState?.halted}
              title="连续运行虚拟机"
            >
              <Play strokeWidth={1.7} className="h-3.5 w-3.5" />
              <span>运行</span>
            </FluentButton>
          )}

          <FluentButton
            size="sm"
            onClick={() => void stepAndProbe()}
            disabled={!isLoaded || isLoadingAction || sessionState?.halted}
            title="执行下一四发射窗口并自动采集神经探针"
          >
            <StepForward strokeWidth={1.7} className="h-3.5 w-3.5" />
            <span>下一窗口</span>
          </FluentButton>

          <FluentButton
            size="sm"
            onClick={() => void control("fast_raw")}
            disabled={!isLoaded || isLoadingAction || sessionState?.halted}
            title="快进至下一个包含 RAW 数据依赖的窗口并自动采集探针"
          >
            <Activity strokeWidth={1.7} className="h-3.5 w-3.5" style={{ color: "var(--amber-text)" }} />
            <span className="hidden xl:inline">停在 RAW</span>
          </FluentButton>

          <FluentButton
            size="sm"
            onClick={() => void control("fast_branch")}
            disabled={!isLoaded || isLoadingAction || sessionState?.halted}
            title="快进至下一个发生分支跳转冲刷的窗口并自动采集探针"
          >
            <GitBranch strokeWidth={1.7} className="h-3.5 w-3.5" style={{ color: "var(--crimson-fg)" }} />
            <span className="hidden xl:inline">停在分支</span>
          </FluentButton>

          <FluentButton
            size="sm"
            variant="ghost"
            onClick={() => void control("reset")}
            disabled={!isLoaded || isLoadingAction}
            title="重置虚拟机到启动状态"
          >
            <RotateCcw strokeWidth={1.7} className="h-3.5 w-3.5" />
            <span className="hidden 2xl:inline">重置</span>
          </FluentButton>
        </div>

        {/* Right: Auto-probing consistency badge + window/PC chip + theme toggle + connection */}
        <div className="flex items-center gap-2.5 shrink-0 text-[12px]">
          <StatusBadge
            tone={isProbing ? "accent" : parityMeta.tone}
            dot={!isProbing}
            spinning={isProbing}
            onClick={isLoaded && !isProbing ? () => void probeCurrentWindow() : undefined}
            title={
              isProbing
                ? "正在后台自动采集当前窗口的 PyTorch 神经探针…"
                : "三方重放一致性状态（暂停时自动刷新，点击可手动重新采集）"
            }
          >
            {isProbing ? "探针计算中…" : parityMeta.label}
          </StatusBadge>

          <div
            className="hidden md:flex items-center gap-2 rounded-full border px-2.5 py-0.5 font-mono-num text-[11.5px]"
            style={{
              backgroundColor: "var(--well-bg)",
              borderColor: "var(--divider)",
            }}
          >
            <span style={{ color: "var(--text-primary)" }}>
              窗口 #{sessionState?.window_idx ?? 0}
            </span>
            <span style={{ color: "var(--divider)" }}>·</span>
            <span style={{ color: "var(--accent)" }}>{hex32(sessionState?.pc)}</span>
          </div>

          <div
            className="flex items-center gap-1 pl-2"
            style={{ borderLeft: "1px solid var(--divider)" }}
          >
            <button
              type="button"
              onClick={toggleTheme}
              title={theme === "dark" ? "切换至浅色云白主题" : "切换至深色石墨主题"}
              aria-label="切换深浅主题"
              className="flex h-8 w-8 items-center justify-center rounded-[6px] cursor-pointer transition-colors hover:bg-[var(--nav-hover)]"
              style={{ color: "var(--text-secondary)" }}
            >
              {theme === "dark" ? (
                <Sun strokeWidth={1.7} className="h-4 w-4" />
              ) : (
                <Moon strokeWidth={1.7} className="h-4 w-4" />
              )}
            </button>

            <span
              className="flex h-7 w-7 items-center justify-center rounded-[6px]"
              title={
                connected
                  ? `HTTP 服务已连接；WebSocket ${wsConnected ? "实时推送中" : "重连中"}`
                  : "后端服务未连接"
              }
            >
              {connected && wsConnected ? (
                <Wifi strokeWidth={1.7} className="h-4 w-4" style={{ color: "var(--emerald-fg)" }} />
              ) : connected ? (
                <Wifi strokeWidth={1.7} className="h-4 w-4" style={{ color: "var(--amber-text)" }} />
              ) : (
                <WifiOff strokeWidth={1.7} className="h-4 w-4" style={{ color: "var(--crimson-fg)" }} />
              )}
            </span>
          </div>
        </div>
      </div>

      {/* Inline dismissible error strip (only shown on error) */}
      {errorBanner && (
        <div
          className="fluent-popover-enter mx-2 mb-2 flex items-center justify-between rounded-[8px] border px-3.5 py-2 text-[12px]"
          style={{
            backgroundColor: "var(--crimson-bg)",
            borderColor: "var(--crimson-border)",
            color: "var(--crimson-fg)",
          }}
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle strokeWidth={1.7} className="h-4 w-4 shrink-0" />
            <span className="truncate">{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="ml-3 inline-flex items-center gap-1 rounded-[4px] px-2 py-0.5 text-[12px] font-medium cursor-pointer hover:bg-black/10"
          >
            <X strokeWidth={1.7} className="h-3.5 w-3.5" />
            关闭
          </button>
        </div>
      )}
    </header>
  );
}
