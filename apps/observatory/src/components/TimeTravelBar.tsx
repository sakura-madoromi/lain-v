import { useEffect } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, Repeat } from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import { SegmentedControl, formatHalfStepZh } from "./Primitives";

const SPEED_OPTIONS = [
  { id: "520", label: "0.5×" },
  { id: "260", label: "1×" },
  { id: "120", label: "2×" },
];

export function TimeTravelBar() {
  const probePacket = useObservatoryStore((s) => s.probePacket);
  const halfStep = useObservatoryStore((s) => s.halfStep);
  const isPlaying = useObservatoryStore((s) => s.isPlaying);
  const playSpeedMs = useObservatoryStore((s) => s.playSpeedMs);
  const history = useObservatoryStore((s) => s.history);
  const selectedEntry = useObservatoryStore((s) => s.selectedEntry);

  const setHalfStep = useObservatoryStore((s) => s.setHalfStep);
  const stepHalfStep = useObservatoryStore((s) => s.stepHalfStep);
  const setIsPlaying = useObservatoryStore((s) => s.setIsPlaying);
  const setPlaySpeedMs = useObservatoryStore((s) => s.setPlaySpeedMs);
  const selectHistoryEntry = useObservatoryStore((s) => s.selectHistoryEntry);

  const maxH = probePacket ? probePacket.numHalfSteps - 1 : 24;
  const numLoops = probePacket ? probePacket.numLoops : 12;

  // Playback loop across Transformer internal half-steps
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      const cur = useObservatoryStore.getState().halfStep;
      const limit = useObservatoryStore.getState().probePacket
        ? useObservatoryStore.getState().probePacket!.numHalfSteps - 1
        : 24;
      if (cur >= limit) {
        setHalfStep(0);
      } else {
        setHalfStep(cur + 1);
      }
    }, playSpeedMs);
    return () => window.clearInterval(id);
  }, [isPlaying, playSpeedMs, setHalfStep]);

  // History prev/next window stepping (always auto-probes!)
  const curWinIdx = selectedEntry?.window_idx ?? probePacket?.header?.window_idx ?? -1;
  const histPos = history.findIndex((e) => e.window_idx === curWinIdx);

  const stepWindow = (delta: number) => {
    if (history.length === 0) return;
    if (histPos < 0) {
      const target = delta < 0 ? history[history.length - 1] : history[0];
      void selectHistoryEntry(target, true);
      return;
    }
    const nextPos = Math.max(0, Math.min(history.length - 1, histPos + delta));
    if (nextPos !== histPos) {
      void selectHistoryEntry(history[nextPos], true);
    }
  };

  const speedValue = SPEED_OPTIONS.some((o) => Number(o.id) === playSpeedMs)
    ? String(playSpeedMs)
    : "260";

  return (
    <footer
      className="shrink-0 px-3.5 py-2 select-none"
      style={{
        borderTop: "1px solid var(--divider)",
        backgroundColor: "var(--mica-shell)",
      }}
    >
      <div className="flex items-center gap-3.5">
        {/* Left badge: unmistakably Transformer internal loop player */}
        <div
          className="flex items-center gap-2 pr-3.5 shrink-0"
          style={{ borderRight: "1px solid var(--divider)" }}
        >
          <span
            className="inline-flex items-center gap-1 rounded-[5px] border px-2 py-0.5 text-[11.5px] font-semibold"
            style={{
              backgroundColor: "var(--accent-soft-bg)",
              borderColor: "var(--accent-soft-border)",
              color: "var(--accent)",
            }}
          >
            <Repeat strokeWidth={1.8} className="h-3 w-3" />
            内部推演
          </span>

          <button
            type="button"
            onClick={() => setIsPlaying(!isPlaying)}
            className="inline-flex h-7 items-center gap-1.5 rounded-[6px] border px-2.5 text-[12px] font-medium cursor-pointer transition-all hover:brightness-110 active:scale-95"
            style={
              isPlaying
                ? {
                    backgroundColor: "var(--accent-fill)",
                    borderColor: "transparent",
                    color: "var(--accent-on-fill)",
                  }
                : {
                    backgroundColor: "var(--control-bg)",
                    borderColor: "var(--control-border)",
                    color: "var(--text-primary)",
                  }
            }
            title={isPlaying ? "暂停循环动画（空格键）" : "播放循环动画（空格键）"}
          >
            {isPlaying ? (
              <>
                <Pause strokeWidth={1.7} className="h-3.5 w-3.5" />
                <span>暂停循环</span>
              </>
            ) : (
              <>
                <Play strokeWidth={1.7} className="h-3.5 w-3.5" />
                <span>播放循环</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={() => stepHalfStep(-1)}
            className="flex h-7 w-6 items-center justify-center rounded-[6px] border cursor-pointer transition-colors hover:bg-[var(--control-bg-hover)]"
            style={{
              backgroundColor: "var(--control-bg)",
              borderColor: "var(--control-border)",
              color: "var(--text-secondary)",
            }}
            title="后退半步（←）"
          >
            <ChevronLeft strokeWidth={1.7} className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => stepHalfStep(1)}
            className="flex h-7 w-6 items-center justify-center rounded-[6px] border cursor-pointer transition-colors hover:bg-[var(--control-bg-hover)]"
            style={{
              backgroundColor: "var(--control-bg)",
              borderColor: "var(--control-border)",
              color: "var(--text-secondary)",
            }}
            title="前进半步（→）"
          >
            <ChevronRight strokeWidth={1.7} className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Center: h = 0..24 range slider with clear loop tick marks */}
        <div className="flex flex-1 flex-col gap-1 min-w-[200px]">
          <div className="flex items-center justify-between gap-2 text-[12px]">
            <div className="flex items-center gap-2 min-w-0">
              <span className="font-semibold truncate" style={{ color: "var(--accent)" }}>
                {formatHalfStepZh(halfStep)}
              </span>
              <span
                className="font-mono-num text-[11px] shrink-0"
                style={{ color: "var(--text-muted)" }}
              >
                h = {halfStep} / {maxH}
              </span>
            </div>
            <span
              className="hidden xl:inline text-[11px] shrink-0"
              style={{ color: "var(--text-muted)" }}
            >
              空格播放循环 · ←/→ 步进半步 · 1–4 切换工作区
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={maxH}
            step={1}
            value={halfStep}
            onChange={(e) => setHalfStep(Number(e.target.value))}
            className="fluent-slider w-full"
            aria-label="Transformer 内部循环时间轴"
          />
          <div
            className="flex justify-between font-mono-num text-[10px] leading-none"
            style={{ color: "var(--text-muted)" }}
          >
            <span>w0</span>
            <span>L2</span>
            <span>L4</span>
            <span>L6</span>
            <span>L8</span>
            <span>L10</span>
            <span>L{numLoops}</span>
          </div>
        </div>

        {/* Right: speed segmented pills + compact adjacent window navigation */}
        <div
          className="flex items-center gap-3 pl-3.5 shrink-0"
          style={{ borderLeft: "1px solid var(--divider)" }}
        >
          <SegmentedControl
            options={SPEED_OPTIONS}
            value={speedValue}
            onChange={(id) => setPlaySpeedMs(Number(id))}
            ariaLabel="循环播放倍速"
          />

          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={() => stepWindow(-1)}
              disabled={history.length === 0 || histPos === 0}
              className="flex h-7 w-6 items-center justify-center rounded-[6px] border cursor-pointer transition-colors hover:bg-[var(--control-bg-hover)] disabled:opacity-35 disabled:cursor-not-allowed"
              style={{
                backgroundColor: "var(--control-bg)",
                borderColor: "var(--control-border)",
                color: "var(--text-secondary)",
              }}
              title="切换至上一已记录窗口（自动重探针）"
            >
              <ChevronLeft strokeWidth={1.7} className="h-3.5 w-3.5" />
            </button>
            <span
              className="font-mono-num text-[12px] font-medium min-w-[66px] text-center"
              style={{ color: "var(--text-primary)" }}
            >
              {curWinIdx >= 0 ? `窗口 #${curWinIdx}` : "未选窗口"}
            </span>
            <button
              type="button"
              onClick={() => stepWindow(1)}
              disabled={history.length === 0 || histPos === history.length - 1}
              className="flex h-7 w-6 items-center justify-center rounded-[6px] border cursor-pointer transition-colors hover:bg-[var(--control-bg-hover)] disabled:opacity-35 disabled:cursor-not-allowed"
              style={{
                backgroundColor: "var(--control-bg)",
                borderColor: "var(--control-border)",
                color: "var(--text-secondary)",
              }}
              title="切换至下一已记录窗口（自动重探针）"
            >
              <ChevronRight strokeWidth={1.7} className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </div>
    </footer>
  );
}
