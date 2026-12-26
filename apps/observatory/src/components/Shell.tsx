import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  PlayCircle,
  Microscope,
  FlaskConical,
  History,
} from "lucide-react";
import { useObservatoryStore } from "../store/useObservatoryStore";
import { LayerId } from "../types/protocol";
import { TopBar } from "./TopBar";
import { TimeTravelBar } from "./TimeTravelBar";
import { Workspace00Run } from "../layers/Workspace00Run";
import { Workspace01Inspect } from "../layers/Workspace01Inspect";
import { Workspace02Lab } from "../layers/Workspace02Lab";
import { Workspace03Timeline } from "../layers/Workspace03Timeline";

interface NavWorkspace {
  id: LayerId;
  label: string;
  subtitle: string;
  icon: typeof PlayCircle;
}

const WORKSPACES: NavWorkspace[] = [
  { id: 0, label: "运行台", subtitle: "程序、场景与终端", icon: PlayCircle },
  { id: 1, label: "剖析台", subtitle: "指令依赖、核心与消融", icon: Microscope },
  { id: 2, label: "实验台", subtitle: "因果实验与 A/B 对照", icon: FlaskConical },
  { id: 3, label: "时间线", subtitle: "历史、热力图与断点", icon: History },
];

export function Shell() {
  const activeLayer = useObservatoryStore((s) => s.activeLayer);
  const setActiveLayer = useObservatoryStore((s) => s.setActiveLayer);
  const stepHalfStep = useObservatoryStore((s) => s.stepHalfStep);
  const setIsPlaying = useObservatoryStore((s) => s.setIsPlaying);
  const isPlaying = useObservatoryStore((s) => s.isPlaying);
  const init = useObservatoryStore((s) => s.init);
  const health = useObservatoryStore((s) => s.health);
  const breakpoints = useObservatoryStore((s) => s.breakpoints);
  const probePacket = useObservatoryStore((s) => s.probePacket);

  const navListRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [indicatorY, setIndicatorY] = useState<number>(0);
  const [indicatorReady, setIndicatorReady] = useState<boolean>(false);

  const showLoopBar = activeLayer === 1 || activeLayer === 2;

  // Measure active nav item to slide single 3px × 16px accent bar via transform
  const updateIndicator = () => {
    const btn = itemRefs.current[activeLayer];
    if (!btn) return;
    const centerY = btn.offsetTop + btn.offsetHeight / 2 - 8;
    setIndicatorY(centerY);
    setIndicatorReady(true);
  };

  useLayoutEffect(() => {
    updateIndicator();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeLayer]);

  useEffect(() => {
    const node = navListRef.current;
    if (!node) return;
    const ro = new ResizeObserver(() => updateIndicator());
    ro.observe(node);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeLayer]);

  // Initialize connection, WebSocket stream & zero-blank auto-boot
  useEffect(() => {
    let cleanup: (() => void) | undefined;
    void init().then((fn) => {
      cleanup = fn;
    });
    return () => {
      cleanup?.();
    };
  }, [init]);

  // Pause internal loop animation when leaving 剖析台/实验台
  useEffect(() => {
    if (!showLoopBar && isPlaying) {
      setIsPlaying(false);
    }
  }, [showLoopBar, isPlaying, setIsPlaying]);

  // Global keyboard shortcuts: 1-4 switch workspaces; Space & ←/→ only control loop player on 剖析台/实验台
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || target?.isContentEditable) {
        return;
      }
      if (e.key >= "1" && e.key <= "4") {
        e.preventDefault();
        setActiveLayer((Number(e.key) - 1) as LayerId);
        return;
      }
      if (activeLayer === 1 || activeLayer === 2) {
        if (e.code === "Space") {
          e.preventDefault();
          setIsPlaying(!isPlaying);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          stepHalfStep(-1);
        } else if (e.key === "ArrowRight") {
          e.preventDefault();
          stepHalfStep(1);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeLayer, isPlaying, setActiveLayer, setIsPlaying, stepHalfStep]);

  const activeBps = breakpoints.filter((b) => b.enabled).length;
  const deviceRaw = probePacket?.header?.device ?? health?.device ?? null;
  const deviceLabel =
    deviceRaw === "cuda"
      ? "ROCm / CUDA"
      : deviceRaw === "cpu"
        ? "CPU"
        : deviceRaw ?? "—";

  return (
    <div className="mica-shell flex h-screen w-screen flex-col overflow-hidden">
      <TopBar />

      <div className="flex flex-1 min-h-0 overflow-hidden px-2 pb-2 gap-2">
        {/* Left NavigationView (Magpie / WinUI 3 style) */}
        <nav
          aria-label="工作区导航"
          className="flex w-[192px] shrink-0 flex-col justify-between py-2 select-none"
        >
          <div ref={navListRef} className="relative flex flex-col gap-1 px-1">
            {/* Single measured 3px × 16px sliding accent bar */}
            <span
              aria-hidden="true"
              className="pointer-events-none absolute left-1 w-[3px] h-[16px] rounded-full z-10"
              style={{
                top: 0,
                backgroundColor: "var(--accent)",
                opacity: indicatorReady ? 1 : 0,
                transform: `translateY(${indicatorY}px)`,
                transition: "transform 220ms var(--ease-spring), opacity 160ms ease",
              }}
            />

            {WORKSPACES.map((ws, idx) => {
              const Icon = ws.icon;
              const active = activeLayer === ws.id;
              return (
                <button
                  key={ws.id}
                  ref={(el) => {
                    itemRefs.current[idx] = el;
                  }}
                  type="button"
                  onClick={() => setActiveLayer(ws.id)}
                  className="group relative flex items-center gap-3 rounded-[6px] pl-3.5 pr-2.5 py-2.5 text-left cursor-pointer transition-colors duration-150"
                  style={{
                    backgroundColor: active ? "var(--nav-active)" : "transparent",
                    color: active ? "var(--text-primary)" : "var(--text-secondary)",
                  }}
                  onMouseEnter={(e) => {
                    if (!active) e.currentTarget.style.backgroundColor = "var(--nav-hover)";
                  }}
                  onMouseLeave={(e) => {
                    if (!active) e.currentTarget.style.backgroundColor = "transparent";
                  }}
                >
                  <Icon
                    strokeWidth={1.7}
                    className="h-[18px] w-[18px] shrink-0 transition-colors"
                    style={{
                      color: active ? "var(--accent)" : "var(--text-muted)",
                    }}
                  />
                  <div className="min-w-0 leading-snug flex-1">
                    <div className="flex items-center justify-between gap-1.5">
                      <span
                        className="text-[13px] truncate"
                        style={{
                          fontWeight: active ? 600 : 500,
                          color: active ? "var(--text-primary)" : "var(--text-secondary)",
                        }}
                      >
                        {ws.label}
                      </span>
                      <span
                        className="font-mono-num text-[10px] opacity-50"
                        style={{ color: "var(--text-muted)" }}
                      >
                        {idx + 1}
                      </span>
                    </div>
                    <div
                      className="text-[11px] truncate"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {ws.subtitle}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          {/* Single restrained rail footer status summary */}
          <div
            className="mx-2 rounded-[8px] px-3 py-2.5 text-[12px] space-y-1.5"
            style={{
              backgroundColor: "var(--well-bg-subtle)",
              border: "1px solid var(--divider-subtle)",
            }}
          >
            <div className="flex items-center justify-between gap-2">
              <span style={{ color: "var(--text-muted)" }}>神经探针</span>
              <span
                className="font-medium"
                style={{
                  color: health?.probe_ready ? "var(--emerald-fg)" : "var(--amber-text)",
                }}
              >
                {health?.probe_ready ? "就绪" : "按需启动"}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span style={{ color: "var(--text-muted)" }}>计算设备</span>
              <span
                className="font-mono-num text-[11px] truncate"
                style={{ color: "var(--text-secondary)" }}
              >
                {deviceLabel}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span style={{ color: "var(--text-muted)" }}>启用断点</span>
              <span
                className="font-mono-num font-medium"
                style={{
                  color: activeBps > 0 ? "var(--accent)" : "var(--text-muted)",
                }}
              >
                {activeBps} 个
              </span>
            </div>
          </div>
        </nav>

        {/* Inset Rounded Mica Content Canvas */}
        <main
          key={activeLayer}
          className="mica-canvas layer-enter flex-1 min-w-0 min-h-0 overflow-hidden"
        >
          {activeLayer === 0 && <Workspace00Run />}
          {activeLayer === 1 && <Workspace01Inspect />}
          {activeLayer === 2 && <Workspace02Lab />}
          {activeLayer === 3 && <Workspace03Timeline />}
        </main>
      </div>

      {/* Render internal Transformer loop bar ONLY on 剖析台 & 实验台 */}
      {showLoopBar && <TimeTravelBar />}
    </div>
  );
}
