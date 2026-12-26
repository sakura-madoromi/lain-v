import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  Camera,
  Cpu,
  FlaskConical,
  GitCompare,
  PanelRightClose,
  PanelRightOpen,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import {
  hasIntervention,
  type ColorMode,
  type InspectorTab,
} from "../types/protocol";
import {
  formatHalfStepLabel,
  getColorModes,
} from "../viz/ColorMaps";
import { getHeadColor, getHeadMeta } from "../viz/HeadCatalog";
import { SiliconCanvas, type SceneMetrics } from "../viz/SiliconCanvas";
import type { CameraPreset, HoverTarget, RendererBackend } from "../viz/SiliconScene";
import { FluentButton, SegmentedControl } from "../components/Primitives";
import { LaneDagPanel } from "../components/inspector/LaneDagPanel";
import { InlineHeadDrawer } from "../components/inspector/InlineHeadDrawer";
import { BitWaveformDrawer } from "../components/inspector/BitWaveformDrawer";

const CAMERA_OPTIONS: readonly { id: CameraPreset; label: string; title: string }[] = [
  { id: "isometric", label: "2.5D 等距", title: "切换到 2.5D 等距观察视角" },
  { id: "topdown", label: "俯视平面", title: "切换到垂直俯视版图视角" },
  { id: "profile", label: "侧视剖面", title: "切换到通道侧视剖面视角" },
];

interface IndicatorBox {
  left: number;
  width: number;
  ready: boolean;
}

export function Workspace01Inspect() {
  const theme = useObservatoryStore((s) => s.theme);
  const sessionState = useObservatoryStore((s) => s.sessionState);
  const selectedEntry = useObservatoryStore((s) => s.selectedEntry);
  const probePacket = useObservatoryStore((s) => s.probePacket);
  const dlaResult = useObservatoryStore((s) => s.dlaResult);
  const interventionSpec = useObservatoryStore((s) => s.interventionSpec);
  const isProbing = useObservatoryStore((s) => s.isProbing);
  const isLoadingDla = useObservatoryStore((s) => s.isLoadingDla);

  const halfStep = useObservatoryStore((s) => s.halfStep);
  const colorMode = useObservatoryStore((s) => s.colorMode);
  const selectedHead = useObservatoryStore((s) => s.selectedHead);
  const selectedLane = useObservatoryStore((s) => s.selectedLane);
  const selectedBit = useObservatoryStore((s) => s.selectedBit);
  const selectedSlot = useObservatoryStore((s) => s.selectedSlot);
  const attnThreshold = useObservatoryStore((s) => s.attnThreshold);
  const attnFilterMode = useObservatoryStore((s) => s.attnFilterMode);
  const inspectorTab = useObservatoryStore((s) => s.inspectorTab);

  const setActiveLayer = useObservatoryStore((s) => s.setActiveLayer);
  const setHalfStep = useObservatoryStore((s) => s.setHalfStep);
  const setColorMode = useObservatoryStore((s) => s.setColorMode);
  const setSelectedHead = useObservatoryStore((s) => s.setSelectedHead);
  const setSelectedLane = useObservatoryStore((s) => s.setSelectedLane);
  const setSelectedBit = useObservatoryStore((s) => s.setSelectedBit);
  const setSelectedSlot = useObservatoryStore((s) => s.setSelectedSlot);
  const setAttnThreshold = useObservatoryStore((s) => s.setAttnThreshold);
  const setAttnFilterMode = useObservatoryStore((s) => s.setAttnFilterMode);
  const setInspectorTab = useObservatoryStore((s) => s.setInspectorTab);

  const probeCurrentWindow = useObservatoryStore((s) => s.probeCurrentWindow);
  const toggleHeadAblation = useObservatoryStore((s) => s.toggleHeadAblation);
  const clearIntervention = useObservatoryStore((s) => s.clearIntervention);
  const inspectBitInStudio = useObservatoryStore((s) => s.inspectBitInStudio);
  const fetchDla = useObservatoryStore((s) => s.fetchDla);

  const [drawerOpen, setDrawerOpen] = useState(true);
  const [rendererBackend, setRendererBackend] = useState<RendererBackend>("WEBGL2");
  const [fps, setFps] = useState<number>(60);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("isometric");
  const [cameraPresetNonce, setCameraPresetNonce] = useState<number>(0);
  const [hoverTarget, setHoverTarget] = useState<HoverTarget | null>(null);
  const [metrics, setMetrics] = useState<SceneMetrics>({
    arcCount: 0,
    effectiveStepLabel: "待机中",
    isCrossSublayerPreview: false,
    topIncoming: [],
    instSlotMass: new Float32Array(128),
    workSlotMass: new Float32Array(172),
  });

  // Measured sliding pill for 6-mode coloring toolbar
  const modeGroupRef = useRef<HTMLDivElement | null>(null);
  const modeBtnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [modePill, setModePill] = useState<IndicatorBox>({ left: 0, width: 0, ready: false });

  const measureModePill = useCallback(() => {
    const btn = modeBtnRefs.current[colorMode];
    if (!btn) return;
    setModePill({ left: btn.offsetLeft, width: btn.offsetWidth, ready: true });
  }, [colorMode]);

  useLayoutEffect(() => {
    measureModePill();
  }, [measureModePill, probePacket, drawerOpen]);

  useEffect(() => {
    const el = modeGroupRef.current;
    if (!el) return;
    const ro = new ResizeObserver(measureModePill);
    ro.observe(el);
    return () => ro.disconnect();
  }, [measureModePill]);

  // Measured sliding pill for 3 camera presets
  const camGroupRef = useRef<HTMLDivElement | null>(null);
  const camBtnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [camPill, setCamPill] = useState<IndicatorBox>({ left: 0, width: 0, ready: false });

  const measureCamPill = useCallback(() => {
    const btn = camBtnRefs.current[cameraPreset];
    if (!btn) return;
    setCamPill({ left: btn.offsetLeft, width: btn.offsetWidth, ready: true });
  }, [cameraPreset]);

  useLayoutEffect(() => {
    measureCamPill();
  }, [measureCamPill, drawerOpen]);

  useEffect(() => {
    const el = camGroupRef.current;
    if (!el) return;
    const ro = new ResizeObserver(measureCamPill);
    ro.observe(el);
    return () => ro.disconnect();
  }, [measureCamPill]);

  const isLight = theme === "light";
  const entry = selectedEntry ?? sessionState?.last_entry ?? null;
  const activeIntervention = hasIntervention(interventionSpec);
  const headAblations = interventionSpec?.head_ablations ?? [];
  const hasDiffBuffer = Boolean(probePacket?.diffResidNorm);
  const diffSummary = activeIntervention ? (probePacket?.header?.diff_summary ?? null) : null;

  const attentionKind: "sa" | "ca" = selectedHead?.kind ?? "sa";
  const colorModes = useMemo(
    () => getColorModes(theme, attentionKind),
    [theme, attentionKind],
  );
  const activeColorMeta = useMemo(
    () => colorModes.find((m) => m.id === colorMode) ?? colorModes[0],
    [colorModes, colorMode],
  );
  const activeHeadMeta = selectedHead ? getHeadMeta(selectedHead) : null;
  const activeHeadColor = activeHeadMeta ? getHeadColor(activeHeadMeta, theme) : null;

  // Hover overrides selected slot for live inspection
  const inspectWorkSlot: number | null =
    hoverTarget?.kind === "work"
      ? hoverTarget.index
      : selectedSlot != null
        ? selectedSlot
        : selectedLane * 32 + selectedBit;

  const handleSelect3DSlot = useCallback(
    (target: HoverTarget | null) => {
      if (!target) {
        setSelectedSlot(null);
        return;
      }
      if (target.kind === "work") {
        setSelectedSlot(target.index);
      } else {
        setSelectedSlot(target.lane * 32 + target.bit);
      }
      setDrawerOpen(true);
      setInspectorTab("waveforms");
    },
    [setSelectedSlot, setInspectorTab],
  );

  const handleInspectBitFromPanel = useCallback(
    (lane: number, bit: number) => {
      setDrawerOpen(true);
      inspectBitInStudio(lane, bit);
    },
    [inspectBitInStudio],
  );

  const handleSwitchToDiffMode = useCallback(() => {
    setColorMode("difference");
    const firstH = diffSummary?.first_diff?.half_step;
    if (firstH != null) {
      setHalfStep(firstH);
    }
  }, [setColorMode, setHalfStep, diffSummary]);

  const triggerPreset = (preset: CameraPreset) => {
    setCameraPreset(preset);
    setCameraPresetNonce((n) => n + 1);
  };

  // Plain Chinese summary for conditional top InfoBar
  const interventionSummary = useMemo(() => {
    if (!activeIntervention || !interventionSpec) return "";
    const parts: string[] = [];
    const abls = interventionSpec.head_ablations ?? [];
    const slotInts = interventionSpec.slot_interventions ?? [];
    if (abls.length > 0) {
      const names = abls.map((a) => `S${a.sublayer}.${a.kind.toUpperCase()}.H${a.head}`);
      const shown = names.length <= 3 ? names.join("、") : `${names.slice(0, 3).join("、")} 等 ${names.length} 头`;
      parts.push(`已关闭 ${shown}`);
    }
    if (slotInts.length > 0) {
      parts.push(`已干预 ${slotInts.length} 组工作槽`);
    }
    if (interventionSpec.num_loops != null && interventionSpec.num_loops !== 12) {
      parts.push(`循环深度 ${interventionSpec.num_loops} 轮`);
    }
    if (diffSummary) {
      parts.push(`翻转 ${diffSummary.flipped_bits_total} bit`);
      if (diffSummary.first_diff) {
        const fd = diffSummary.first_diff;
        parts.push(
          `首个分叉 Lane ${fd.lane} · Bit ${fd.bit}（${formatHalfStepLabel(fd.half_step)}）`,
        );
      } else {
        parts.push("当前窗口输出未分叉");
      }
    }
    return parts.join(" · ");
  }, [activeIntervention, interventionSpec, diffSummary]);

  // Floating Acrylic HUD material
  const acrylicHudStyle: React.CSSProperties = {
    backgroundColor: isLight ? "rgba(255, 255, 255, 0.86)" : "rgba(34, 38, 48, 0.84)",
    border: "1px solid var(--control-border)",
    borderTopColor: "var(--control-border-top)",
    borderBottomColor: "var(--control-border-bottom)",
    boxShadow: "var(--shadow-popover)",
    backdropFilter: "blur(14px)",
    WebkitBackdropFilter: "blur(14px)",
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden">
      {/* 1. Conditional Top Fluent InfoBar (only when interventionSpec is active!) */}
      {activeIntervention && (
        <div
          role="status"
          className="fluent-popover-enter mx-2.5 mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-[8px] border px-3 py-1.5 shrink-0"
          style={{
            backgroundColor: "var(--crimson-bg)",
            borderColor: "var(--crimson-border)",
          }}
        >
          <div className="flex items-center gap-2 min-w-0 text-[12px]">
            <FlaskConical
              className="h-3.5 w-3.5 shrink-0"
              strokeWidth={1.7}
              style={{ color: "var(--crimson-fg)" }}
            />
            <span className="font-semibold shrink-0" style={{ color: "var(--crimson-fg)" }}>
              因果干预生效：
            </span>
            <span className="truncate" style={{ color: "var(--text-primary)" }}>
              {interventionSummary}
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <FluentButton
              variant={colorMode === "difference" ? "crimson" : "default"}
              size="sm"
              disabled={!hasDiffBuffer}
              onClick={handleSwitchToDiffMode}
              title={hasDiffBuffer ? "切换 2.5D 核心至差异对比模式并跳转至首个分叉半步" : "正在生成差异数据"}
            >
              <GitCompare className="h-3.5 w-3.5" strokeWidth={1.7} />
              切至 2.5D 差异模式
            </FluentButton>
            <FluentButton
              variant="default"
              size="sm"
              disabled={isProbing}
              onClick={() => void clearIntervention()}
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.7} />
              撤销干预
            </FluentButton>
            <button
              type="button"
              onClick={() => setActiveLayer(2)}
              className="ml-1 inline-flex items-center gap-1 text-[11.5px] font-medium cursor-pointer hover:underline whitespace-nowrap"
              style={{ color: "var(--accent)" }}
            >
              前往高级实验台
              <ArrowRight className="h-3 w-3" strokeWidth={1.8} />
            </button>
          </div>
        </div>
      )}

      {/* 2. Three-Column Synchronized Workbench */}
      <div className="flex flex-1 min-h-0 gap-2.5 p-2.5 overflow-hidden">
        {/* Left Column: 4-Lane DAG + Lane Cards / 32-Register File */}
        <div className="w-[370px] xl:w-[410px] shrink-0 min-h-0">
          <LaneDagPanel
            entry={entry}
            probePacket={probePacket}
            sessionRegs={sessionState?.regs ?? []}
            halfStep={halfStep}
            selectedLane={selectedLane}
            selectedBit={selectedBit}
            isProbing={isProbing}
            hasActiveIntervention={activeIntervention}
            onSelectLane={(lane) => {
              setSelectedLane(lane);
              setSelectedSlot(lane * 32 + selectedBit);
            }}
            onInspectBit={handleInspectBitFromPanel}
            onProbe={() => void probeCurrentWindow()}
            onGoRun={() => setActiveLayer(0)}
          />
        </div>

        {/* Center Column: 2.5D Neural Core Stage */}
        <div
          className="relative flex flex-1 min-w-0 flex-col overflow-hidden rounded-[8px] border"
          style={{
            backgroundColor: isLight ? "#EEF1F6" : "#1A1D24",
            borderColor: "var(--control-border)",
            borderTopColor: "var(--control-border-top)",
            borderBottomColor: "var(--control-border-bottom)",
            boxShadow: "var(--shadow-card)",
          }}
        >
          {/* Top Floating HUD: 6-Mode Segmented Control + Compact Status Pill */}
          <div className="pointer-events-none absolute top-2.5 left-2.5 right-2.5 z-20 flex flex-wrap items-center justify-between gap-2">
            <div
              className="pointer-events-auto flex items-center rounded-[9px] p-1"
              style={acrylicHudStyle}
            >
              <div ref={modeGroupRef} className="relative flex items-center gap-0.5">
                {modePill.ready && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0 bottom-0 rounded-[6px]"
                    style={{
                      transform: `translateX(${modePill.left}px)`,
                      width: `${modePill.width}px`,
                      backgroundColor:
                        colorMode === "difference"
                          ? "var(--crimson-solid)"
                          : "var(--accent-fill)",
                      transition:
                        "transform 220ms var(--ease-spring), width 220ms var(--ease-spring), background-color 180ms var(--ease-decelerate)",
                    }}
                  />
                )}
                {colorModes.map((m) => {
                  const active = colorMode === m.id;
                  const disabledDiff = m.id === "difference" && !hasDiffBuffer;
                  return (
                    <button
                      key={m.id}
                      ref={(el) => {
                        modeBtnRefs.current[m.id] = el;
                      }}
                      type="button"
                      disabled={disabledDiff}
                      onClick={() => setColorMode(m.id as ColorMode)}
                      title={
                        disabledDiff
                          ? "请先在右侧「一键消融实验」关闭任意注意力头或在「实验台」运行干预，以启用差异对比模式"
                          : m.shortDesc
                      }
                      className="relative z-10 rounded-[6px] px-2 py-1 text-[11.5px] font-medium whitespace-nowrap transition-colors duration-150"
                      style={{
                        color: active
                          ? "#FFFFFF"
                          : disabledDiff
                            ? "var(--text-disabled)"
                            : "var(--text-secondary)",
                        cursor: disabledDiff ? "not-allowed" : "pointer",
                      }}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div
              className="pointer-events-auto flex items-center gap-2 rounded-[9px] px-2.5 py-1.5 text-[11px]"
              style={acrylicHudStyle}
            >
              <span className="flex items-center gap-1.5 font-medium" style={{ color: "var(--text-primary)" }}>
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{
                    backgroundColor: isProbing
                      ? "var(--amber-fg)"
                      : probePacket
                        ? "var(--emerald-fg)"
                        : "var(--text-muted)",
                  }}
                />
                {metrics.effectiveStepLabel}
              </span>
              {metrics.isCrossSublayerPreview && (
                <span
                  className="rounded-full px-1.5 py-px text-[9.5px] font-medium"
                  style={{
                    backgroundColor: "var(--amber-bg)",
                    border: "1px solid var(--amber-border)",
                    color: "var(--amber-text)",
                  }}
                >
                  预览
                </span>
              )}
              <span className="h-3 w-px" style={{ backgroundColor: "var(--divider)" }} />
              <span className="font-mono-num" style={{ color: "var(--text-secondary)" }}>
                连线{" "}
                <strong style={{ color: "var(--text-primary)" }}>{metrics.arcCount}</strong>
              </span>
            </div>
          </div>

          {/* 2.5D Three.js Canvas */}
          <SiliconCanvas
            packet={probePacket}
            halfStep={halfStep}
            colorMode={colorMode}
            theme={theme}
            selectedHead={selectedHead}
            selectedLane={selectedLane}
            selectedBit={selectedBit}
            selectedSlot={selectedSlot}
            attnThreshold={attnThreshold}
            attnFilterMode={attnFilterMode}
            inspectSlot={inspectWorkSlot}
            cameraPreset={cameraPreset}
            cameraPresetNonce={cameraPresetNonce}
            onRendererReady={setRendererBackend}
            onFpsUpdate={setFps}
            onHoverSlot={setHoverTarget}
            onSelectSlot={handleSelect3DSlot}
            onMetricsUpdate={setMetrics}
          />

          {/* Standby Prompt Card when unprobed */}
          {!probePacket && (
            <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center p-4">
              <div
                className="pointer-events-auto fluent-popover-enter flex max-w-sm flex-col items-center gap-2.5 rounded-[12px] px-6 py-5 text-center"
                style={acrylicHudStyle}
              >
                <div
                  className="flex items-center gap-2 text-[13px] font-semibold"
                  style={{ color: "var(--text-primary)" }}
                >
                  <Cpu className="h-4 w-4" strokeWidth={1.7} style={{ color: "var(--accent)" }} />
                  神经核心待机
                </div>
                <p className="text-[12px] leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                  采集当前窗口探针后，即可在此同步观察 172 工作槽激活高度、注意力路由与逐位收敛。
                </p>
                <FluentButton
                  variant="accent"
                  disabled={isProbing || !entry}
                  onClick={() => void probeCurrentWindow()}
                >
                  <Sparkles className="h-3.5 w-3.5" strokeWidth={1.7} />
                  {isProbing ? "正在探测…" : entry ? "采集当前窗口探针" : "请先在「运行」加载程序"}
                </FluentButton>
              </div>
            </div>
          )}

          {/* Bottom-Left Floating Legend + Renderer/FPS Pill */}
          <div className="pointer-events-none absolute bottom-2.5 left-2.5 z-20 flex flex-wrap items-center gap-1.5 max-w-[62%]">
            <div
              className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-[9px] px-2.5 py-1.5 text-[11px]"
              style={acrylicHudStyle}
            >
              <span className="font-semibold" style={{ color: "var(--text-primary)" }}>
                {activeColorMeta.label}
              </span>
              <span className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                {activeColorMeta.minLabel}
              </span>
              <div
                className="h-2 w-20 rounded-full"
                style={{
                  background: activeColorMeta.gradientCss,
                  border: "1px solid var(--divider)",
                }}
              />
              <span className="text-[10px]" style={{ color: "var(--text-muted)" }}>
                {activeColorMeta.maxLabel}
              </span>
              {activeHeadMeta && activeHeadColor && (
                <>
                  <span className="h-3 w-px" style={{ backgroundColor: "var(--divider)" }} />
                  <span className="flex items-center gap-1 font-mono-num text-[10.5px]">
                    <span
                      className="h-1.5 w-1.5 rounded-full"
                      style={{ backgroundColor: activeHeadColor }}
                    />
                    <strong style={{ color: "var(--text-primary)" }}>
                      {activeHeadMeta.label}
                    </strong>
                  </span>
                </>
              )}
              <span className="h-3 w-px" style={{ backgroundColor: "var(--divider)" }} />
              <span
                className="rounded-full px-1.5 py-px font-mono-num text-[10px] font-semibold"
                style={
                  rendererBackend === "WEBGPU"
                    ? {
                        backgroundColor: "var(--emerald-bg)",
                        border: "1px solid var(--emerald-border)",
                        color: "var(--emerald-fg)",
                      }
                    : {
                        backgroundColor: "var(--accent-soft-bg)",
                        border: "1px solid var(--accent-soft-border)",
                        color: "var(--accent)",
                      }
                }
              >
                {rendererBackend === "WEBGPU" ? "WebGPU" : "WebGL 2"}
              </span>
              <span className="font-mono-num text-[10.5px]" style={{ color: "var(--text-secondary)" }}>
                <strong style={{ color: "var(--text-primary)" }}>{fps}</strong> FPS
              </span>
            </div>
          </div>

          {/* Bottom-Right Floating Camera Presets + Collapse Drawer Toggle */}
          <div className="pointer-events-none absolute bottom-2.5 right-2.5 z-20 flex items-center gap-1.5">
            <div
              className="pointer-events-auto flex items-center gap-1 rounded-[9px] p-1"
              style={acrylicHudStyle}
            >
              <Camera
                className="mx-1 h-3.5 w-3.5 shrink-0"
                strokeWidth={1.7}
                style={{ color: "var(--text-muted)" }}
              />
              <div ref={camGroupRef} className="relative flex items-center gap-0.5">
                {camPill.ready && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0 bottom-0 rounded-[6px]"
                    style={{
                      transform: `translateX(${camPill.left}px)`,
                      width: `${camPill.width}px`,
                      backgroundColor: "var(--accent-soft-bg)",
                      border: "1px solid var(--accent-soft-border)",
                      transition:
                        "transform 220ms var(--ease-spring), width 220ms var(--ease-spring)",
                    }}
                  />
                )}
                {CAMERA_OPTIONS.map((cam) => {
                  const active = cameraPreset === cam.id;
                  return (
                    <button
                      key={cam.id}
                      ref={(el) => {
                        camBtnRefs.current[cam.id] = el;
                      }}
                      type="button"
                      onClick={() => triggerPreset(cam.id)}
                      title={cam.title}
                      className="relative z-10 rounded-[6px] px-2 py-1 text-[11px] font-medium whitespace-nowrap cursor-pointer transition-colors"
                      style={{
                        color: active ? "var(--accent)" : "var(--text-secondary)",
                      }}
                    >
                      {cam.label}
                    </button>
                  );
                })}
              </div>
              <span className="mx-0.5 h-4 w-px" style={{ backgroundColor: "var(--divider)" }} />
              <button
                type="button"
                onClick={() => setDrawerOpen((v) => !v)}
                title={drawerOpen ? "收起右侧检查抽屉" : "展开右侧检查抽屉"}
                className="flex h-7 w-7 items-center justify-center rounded-[6px] cursor-pointer transition-colors hover:bg-[var(--nav-hover)]"
                style={{ color: "var(--text-secondary)" }}
                aria-label={drawerOpen ? "收起右侧检查抽屉" : "展开右侧检查抽屉"}
              >
                {drawerOpen ? (
                  <PanelRightClose className="h-4 w-4" strokeWidth={1.7} />
                ) : (
                  <PanelRightOpen className="h-4 w-4" strokeWidth={1.7} />
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Right Collapsible Inspector Drawer */}
        {drawerOpen && (
          <aside className="fluent-card flex w-[320px] xl:w-[348px] shrink-0 min-h-0 flex-col overflow-hidden">
            <div
              className="flex items-center justify-between gap-2 px-3 py-2.5 shrink-0"
              style={{ borderBottom: "1px solid var(--divider-subtle)" }}
            >
              <SegmentedControl<InspectorTab>
                ariaLabel="右侧检查面板"
                value={inspectorTab}
                onChange={setInspectorTab}
                options={[
                  {
                    id: "heads",
                    label: (
                      <span className="inline-flex items-center gap-1.5">
                        注意力头
                        {headAblations.length > 0 && (
                          <span
                            className="h-2 w-2 rounded-full"
                            style={{ backgroundColor: "var(--crimson-solid)" }}
                            title={`当前已消融 ${headAblations.length} 个头`}
                          />
                        )}
                      </span>
                    ),
                  },
                  { id: "waveforms", label: "位与波形" },
                ]}
              />
              <button
                type="button"
                onClick={() => setDrawerOpen(false)}
                title="收起抽屉"
                aria-label="收起抽屉"
                className="flex h-7 w-7 items-center justify-center rounded-[6px] cursor-pointer transition-colors hover:bg-[var(--nav-hover)]"
                style={{ color: "var(--text-muted)" }}
              >
                <PanelRightClose className="h-4 w-4" strokeWidth={1.7} />
              </button>
            </div>

            {inspectorTab === "heads" ? (
              <InlineHeadDrawer
                theme={theme}
                selectedHead={selectedHead}
                attnThreshold={attnThreshold}
                attnFilterMode={attnFilterMode}
                headAblations={headAblations}
                disabled={!entry || isProbing}
                onSelectHead={setSelectedHead}
                onAttnThresholdChange={setAttnThreshold}
                onAttnFilterModeChange={setAttnFilterMode}
                onToggleHeadAblation={(sublayer, kind, head) => {
                  void toggleHeadAblation(sublayer, kind, head);
                }}
              />
            ) : (
              <BitWaveformDrawer
                theme={theme}
                probePacket={probePacket}
                halfStep={halfStep}
                selectedLane={selectedLane}
                selectedBit={selectedBit}
                selectedSlot={selectedSlot}
                topIncoming={metrics.topIncoming}
                dlaResult={dlaResult}
                isLoadingDla={isLoadingDla}
                onSelectLane={setSelectedLane}
                onSelectBit={setSelectedBit}
                onSelectSlot={setSelectedSlot}
                onSetHalfStep={setHalfStep}
                onFetchDla={(lane, bit) => void fetchDla(lane, bit)}
              />
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
