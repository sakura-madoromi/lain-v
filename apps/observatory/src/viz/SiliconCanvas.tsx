import { useEffect, useMemo, useRef } from 'react';
import {
  AttnFilterMode,
  ColorMode,
  ProbePacket,
  SelectedHead,
} from '../types/protocol';
import { getHeadColor, getHeadMeta } from './HeadCatalog';
import {
  AttentionArc,
  CameraPreset,
  HoverTarget,
  RendererBackend,
  SiliconScene,
  SiliconSceneData,
} from './SiliconScene';
import { TOTAL_INST_SLOTS, TOTAL_WORK_SLOTS, ThemeMode } from './ColorMaps';

export interface IncomingEdge {
  kind: 'sa' | 'ca';
  sublayer: 0 | 1;
  head: number;
  srcSlot: number;
  weight: number;
  colorHex: string;
}

export interface SceneMetrics {
  arcCount: number;
  effectiveStepLabel: string;
  isCrossSublayerPreview: boolean;
  topIncoming: IncomingEdge[];
  instSlotMass: Float32Array;
  workSlotMass: Float32Array;
}

function slotBelongsToLane(slot: number, lane: number, isInst: boolean): boolean {
  if (isInst) {
    return Math.floor(slot / 32) === lane;
  }
  if (slot >= 0 && slot < 128) return Math.floor(slot / 32) === lane;
  if (slot >= 128 && slot < 136) return Math.floor((slot - 128) / 2) === lane;
  return false;
}

export function computeSceneFrame(
  packet: ProbePacket | null,
  halfStep: number,
  colorMode: ColorMode,
  theme: ThemeMode,
  selectedHead: SelectedHead | null,
  selectedLane: number,
  selectedBit: number,
  selectedSlot: number | null,
  attnThreshold: number,
  attnFilterMode: AttnFilterMode,
  inspectSlot: number | null,
): { data: SiliconSceneData; metrics: SceneMetrics } {
  const workAttnMass = new Float32Array(TOTAL_WORK_SLOTS);
  const instAttnMass = new Float32Array(TOTAL_INST_SLOTS);

  if (!packet) {
    return {
      data: {
        halfStep,
        numHalfSteps: 25,
        colorMode,
        theme,
        selectedHead,
        selectedLane,
        selectedSlot,
        residNorm: null,
        stepDelta: null,
        slotConfidence: null,
        slotConvergence: null,
        slotAttribution: null,
        diffResidNorm: null,
        maxResidNorm: 1,
        maxDiffNorm: 1,
        maxAbsAttribution: 1,
        workAttnMass,
        instAttnMass,
        arcs: [],
        instWords: null,
      },
      metrics: {
        arcCount: 0,
        effectiveStepLabel: '待机中',
        isCrossSublayerPreview: false,
        topIncoming: [],
        instSlotMass: instAttnMass,
        workSlotMass: workAttnMass,
      },
    };
  }

  const numHalfSteps = packet.numHalfSteps;
  const h = Math.max(0, Math.min(numHalfSteps - 1, Math.round(halfStep)));
  const off = h * TOTAL_WORK_SLOTS;

  const residNorm = packet.residNorm.subarray(off, off + TOTAL_WORK_SLOTS);
  const stepDelta = packet.stepDelta.subarray(off, off + TOTAL_WORK_SLOTS);
  const slotConfidence = packet.slotConfidence.subarray(off, off + TOTAL_WORK_SLOTS);
  const diffResidNorm = packet.diffResidNorm
    ? packet.diffResidNorm.subarray(off, off + TOTAL_WORK_SLOTS)
    : null;

  let maxResidNorm = 1;
  for (let i = 0; i < packet.residNorm.length; i++) {
    const v = packet.residNorm[i];
    if (v > maxResidNorm) maxResidNorm = v;
  }

  let maxDiffNorm = 0.05;
  if (packet.diffResidNorm) {
    for (let i = 0; i < packet.diffResidNorm.length; i++) {
      const v = packet.diffResidNorm[i];
      if (v > maxDiffNorm) maxDiffNorm = v;
    }
  }

  let maxAbsAttribution = 0.001;
  for (let i = 0; i < packet.slotAttribution.length; i++) {
    const a = Math.abs(packet.slotAttribution[i]);
    if (a > maxAbsAttribution) maxAbsAttribution = a;
  }

  const arcs: AttentionArc[] = [];
  const topIncoming: IncomingEdge[] = [];
  const effectiveFocusSlot =
    selectedSlot != null ? selectedSlot : selectedLane * 32 + selectedBit;

  let effectiveStepLabel = '第 0 轮 · 初始化';
  let isCrossSublayerPreview = false;

  if (h >= 1) {
    const curSubStep = h - 1;
    const curLoop = Math.floor(curSubStep / 2);
    const curSub = (curSubStep % 2) as 0 | 1;
    effectiveStepLabel = `第 ${curLoop + 1} 轮 · S${curSub}`;

    const passesFilter = (dst: number, src: number, isCa: boolean): boolean => {
      if (attnFilterMode === 'all') return true;
      if (attnFilterMode === 'focused_lane') {
        return slotBelongsToLane(dst, selectedLane, false) || slotBelongsToLane(src, selectedLane, isCa);
      }
      if (dst === effectiveFocusSlot) return true;
      if (!isCa && src === effectiveFocusSlot) return true;
      return false;
    };

    const targetSaStep =
      selectedHead?.kind === 'sa' ? curLoop * 2 + selectedHead.sublayer : curSubStep;
    const targetCaLoop = curLoop;

    if (selectedHead?.kind === 'sa' && selectedHead.sublayer !== curSub) {
      isCrossSublayerPreview = true;
      effectiveStepLabel = `第 ${curLoop + 1} 轮 · S${selectedHead.sublayer}`;
    } else if (selectedHead?.kind === 'ca' && curSub !== 0) {
      isCrossSublayerPreview = true;
      effectiveStepLabel = `第 ${curLoop + 1} 轮 · S0`;
    }

    const saMeta = packet.saEdgesMeta;
    const saW = packet.saEdgesWeight;
    const nSa = saW.length;

    const caMeta = packet.caEdgesMeta;
    const caW = packet.caEdgesWeight;
    const nCa = caW.length;

    const showSa = selectedHead === null || selectedHead.kind === 'sa';
    if (showSa) {
      for (let i = 0; i < nSa; i++) {
        const w = saW[i];
        const m4 = i * 4;
        const step = saMeta[m4];
        if (step !== targetSaStep) continue;
        const head = saMeta[m4 + 1];
        const dst = saMeta[m4 + 2];
        const src = saMeta[m4 + 3];
        const sub = (step % 2) as 0 | 1;

        if (selectedHead !== null && head !== selectedHead.head) continue;

        const colorHex = getHeadColor(getHeadMeta({ kind: 'sa', sublayer: sub, head }), theme);

        if (inspectSlot != null && dst === inspectSlot && w > 0.01) {
          topIncoming.push({
            kind: 'sa',
            sublayer: sub,
            head,
            srcSlot: src,
            weight: w,
            colorHex,
          });
        }

        if (dst < TOTAL_WORK_SLOTS && src < TOTAL_WORK_SLOTS) {
          workAttnMass[dst] += w;
          workAttnMass[src] += w * 0.65;
        }

        if (w < attnThreshold) continue;
        if (!passesFilter(dst, src, false)) continue;

        arcs.push({
          kind: 'sa',
          sublayer: sub,
          head,
          dstSlot: dst,
          srcSlot: src,
          weight: w,
          colorHex,
        });
      }
    }

    const showCa =
      (selectedHead !== null && selectedHead.kind === 'ca') ||
      (selectedHead === null && curSub === 0);

    if (showCa) {
      for (let i = 0; i < nCa; i++) {
        const w = caW[i];
        const m4 = i * 4;
        const loop = caMeta[m4];
        if (loop !== targetCaLoop) continue;
        const head = caMeta[m4 + 1];
        const dst = caMeta[m4 + 2];
        const srcInst = caMeta[m4 + 3];

        if (selectedHead !== null && head !== selectedHead.head) continue;

        const colorHex = getHeadColor(getHeadMeta({ kind: 'ca', sublayer: 0, head }), theme);

        if (srcInst < TOTAL_INST_SLOTS) {
          instAttnMass[srcInst] += w;
        }

        if (inspectSlot != null && dst === inspectSlot && w > 0.01) {
          topIncoming.push({
            kind: 'ca',
            sublayer: 0,
            head,
            srcSlot: srcInst,
            weight: w,
            colorHex,
          });
        }

        if (dst < TOTAL_WORK_SLOTS && selectedHead?.kind === 'ca') {
          workAttnMass[dst] += w;
        }

        if (w < attnThreshold) continue;
        if (!passesFilter(dst, srcInst, true)) continue;

        arcs.push({
          kind: 'ca',
          sublayer: 0,
          head,
          dstSlot: dst,
          srcSlot: srcInst,
          weight: w,
          colorHex,
        });
      }
    } else {
      for (let i = 0; i < nCa; i++) {
        const m4 = i * 4;
        if (caMeta[m4] !== curLoop) continue;
        const srcInst = caMeta[m4 + 3];
        if (srcInst < TOTAL_INST_SLOTS) {
          instAttnMass[srcInst] += caW[i] * 0.25;
        }
      }
    }

    arcs.sort((a, b) => b.weight - a.weight);
    const maxCap = selectedHead === null ? 40 : 240;
    if (arcs.length > maxCap) {
      arcs.length = maxCap;
    }

    topIncoming.sort((a, b) => b.weight - a.weight);
    if (topIncoming.length > 5) topIncoming.length = 5;
  }

  let maxWork = 0.25;
  for (let i = 0; i < TOTAL_WORK_SLOTS; i++) {
    if (workAttnMass[i] > maxWork) maxWork = workAttnMass[i];
  }
  for (let i = 0; i < TOTAL_WORK_SLOTS; i++) {
    workAttnMass[i] = Math.min(1, workAttnMass[i] / maxWork);
  }

  let maxInst = 0.25;
  for (let i = 0; i < TOTAL_INST_SLOTS; i++) {
    if (instAttnMass[i] > maxInst) maxInst = instAttnMass[i];
  }
  for (let i = 0; i < TOTAL_INST_SLOTS; i++) {
    instAttnMass[i] = Math.min(1, instAttnMass[i] / maxInst);
  }

  return {
    data: {
      halfStep: h,
      numHalfSteps,
      colorMode,
      theme,
      selectedHead,
      selectedLane,
      selectedSlot,
      residNorm,
      stepDelta,
      slotConfidence,
      slotConvergence: packet.slotConvergence,
      slotAttribution: packet.slotAttribution,
      diffResidNorm,
      maxResidNorm,
      maxDiffNorm,
      maxAbsAttribution,
      workAttnMass,
      instAttnMass,
      arcs,
      instWords: packet.header.request?.insts ?? null,
    },
    metrics: {
      arcCount: arcs.length,
      effectiveStepLabel,
      isCrossSublayerPreview,
      topIncoming,
      instSlotMass: instAttnMass,
      workSlotMass: workAttnMass,
    },
  };
}

export interface SiliconCanvasProps {
  packet: ProbePacket | null;
  halfStep: number;
  colorMode: ColorMode;
  theme: ThemeMode;
  selectedHead: SelectedHead | null;
  selectedLane: number;
  selectedBit: number;
  selectedSlot: number | null;
  attnThreshold: number;
  attnFilterMode: AttnFilterMode;
  inspectSlot: number | null;
  cameraPreset: CameraPreset;
  cameraPresetNonce: number;
  onRendererReady?: (backend: RendererBackend) => void;
  onFpsUpdate?: (fps: number) => void;
  onHoverSlot?: (target: HoverTarget | null) => void;
  onSelectSlot?: (target: HoverTarget | null) => void;
  onMetricsUpdate?: (metrics: SceneMetrics) => void;
}

export function SiliconCanvas({
  packet,
  halfStep,
  colorMode,
  theme,
  selectedHead,
  selectedLane,
  selectedBit,
  selectedSlot,
  attnThreshold,
  attnFilterMode,
  inspectSlot,
  cameraPreset,
  cameraPresetNonce,
  onRendererReady,
  onFpsUpdate,
  onHoverSlot,
  onSelectSlot,
  onMetricsUpdate,
}: SiliconCanvasProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<SiliconScene | null>(null);
  const initialThemeRef = useRef<ThemeMode>(theme);

  const cbRef = useRef({ onRendererReady, onFpsUpdate, onHoverSlot, onSelectSlot });
  cbRef.current = { onRendererReady, onFpsUpdate, onHoverSlot, onSelectSlot };

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;

    const scene = new SiliconScene(
      el,
      {
        onRendererReady: (b) => cbRef.current.onRendererReady?.(b),
        onFpsUpdate: (fps) => cbRef.current.onFpsUpdate?.(fps),
        onHoverSlot: (t) => cbRef.current.onHoverSlot?.(t),
        onSelectSlot: (t) => cbRef.current.onSelectSlot?.(t),
      },
      initialThemeRef.current,
    );
    sceneRef.current = scene;

    return () => {
      scene.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    sceneRef.current?.setTheme(theme);
  }, [theme]);

  const frame = useMemo(
    () =>
      computeSceneFrame(
        packet,
        halfStep,
        colorMode,
        theme,
        selectedHead,
        selectedLane,
        selectedBit,
        selectedSlot,
        attnThreshold,
        attnFilterMode,
        inspectSlot,
      ),
    [
      packet,
      halfStep,
      colorMode,
      theme,
      selectedHead,
      selectedLane,
      selectedBit,
      selectedSlot,
      attnThreshold,
      attnFilterMode,
      inspectSlot,
    ],
  );

  useEffect(() => {
    sceneRef.current?.setData(frame.data);
    onMetricsUpdate?.(frame.metrics);
  }, [frame, onMetricsUpdate]);

  useEffect(() => {
    if (cameraPresetNonce === 0) return;
    sceneRef.current?.setCameraPreset(cameraPreset);
  }, [cameraPreset, cameraPresetNonce]);

  return (
    <div
      ref={hostRef}
      className="relative h-full w-full select-none overflow-hidden transition-colors duration-200"
      style={{ backgroundColor: theme === 'light' ? '#EEF1F6' : '#1A1D24' }}
    />
  );
}
