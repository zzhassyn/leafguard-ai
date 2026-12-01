import React from "react";
import {
  AbsoluteFill,
  Easing,
  OffthreadVideo,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { COLORS, FONTS } from "../styles/theme";

export interface CameraKeyframe {
  /** Frame relative to the start of the scene */
  frame: number;
  /** Scale >= 1.0 (1.0 = full 1920x1080 frame) */
  scale: number;
  /** Normalized horizontal focus center (0..1) */
  focusX: number;
  /** Normalized vertical focus center (0..1) */
  focusY: number;
}

export interface CalloutHighlight {
  startFrame: number;
  endFrame: number;
  label: string;
  /** Normalized rect in 1920x1080 source coordinates */
  box: { x: number; y: number; w: number; h: number };
}

interface CameraClipProps {
  clipFile: string;
  startFromSec?: number;
  keyframes?: readonly CameraKeyframe[];
  callouts?: readonly CalloutHighlight[];
  playbackRate?: number;
}

const EASE_OUT = Easing.bezier(0.16, 1, 0.3, 1);

function evaluateCamera(
  frame: number,
  keyframes?: readonly CameraKeyframe[]
): { scale: number; txPct: number; tyPct: number } {
  if (!keyframes || keyframes.length === 0) {
    return { scale: 1, txPct: 0, tyPct: 0 };
  }
  if (keyframes.length === 1 || frame <= keyframes[0].frame) {
    const k = keyframes[0];
    return computeTransform(k.scale, k.focusX, k.focusY);
  }
  const last = keyframes[keyframes.length - 1];
  if (frame >= last.frame) {
    return computeTransform(last.scale, last.focusX, last.focusY);
  }

  for (let i = 0; i < keyframes.length - 1; i++) {
    const a = keyframes[i];
    const b = keyframes[i + 1];
    if (frame >= a.frame && frame <= b.frame) {
      const span = Math.max(1, b.frame - a.frame);
      const t = EASE_OUT((frame - a.frame) / span);
      const scale = a.scale + (b.scale - a.scale) * t;
      const fx = a.focusX + (b.focusX - a.focusX) * t;
      const fy = a.focusY + (b.focusY - a.focusY) * t;
      return computeTransform(scale, fx, fy);
    }
  }
  return { scale: 1, txPct: 0, tyPct: 0 };
}

/** Keep scaled 1920x1080 frame strictly inside viewport bounds (zero edge gaps). */
function computeTransform(
  scale: number,
  focusX: number,
  focusY: number
): { scale: number; txPct: number; tyPct: number } {
  const s = Math.max(1, scale);
  const maxShiftPct = ((s - 1) / (2 * s)) * 100;
  const rawTx = (0.5 - focusX) * 100;
  const rawTy = (0.5 - focusY) * 100;
  const txPct = Math.max(-maxShiftPct, Math.min(maxShiftPct, rawTx));
  const tyPct = Math.max(-maxShiftPct, Math.min(maxShiftPct, rawTy));
  return { scale: s, txPct, tyPct };
}

export const CameraClip: React.FC<CameraClipProps> = ({
  clipFile,
  startFromSec = 1.0,
  keyframes,
  callouts,
  playbackRate = 1,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const startFrom = Math.max(0, Math.round(startFromSec * fps));
  const { scale, txPct, tyPct } = evaluateCamera(frame, keyframes);

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg, overflow: "hidden" }}>
      <div
        style={{
          width: "100%",
          height: "100%",
          position: "relative",
          transform: `scale(${scale.toFixed(4)}) translate3d(${txPct.toFixed(3)}%, ${tyPct.toFixed(3)}%, 0)`,
          transformOrigin: "center center",
        }}
      >
        <OffthreadVideo
          src={staticFile(`clips/${clipFile}`)}
          startFrom={startFrom}
          playbackRate={playbackRate}
          muted
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            display: "block",
          }}
        />

        {callouts?.map((c, idx) => {
          const fadeIn = interpolate(frame, [c.startFrame, c.startFrame + 16], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          const fadeOut = interpolate(frame, [c.endFrame - 16, c.endFrame], [1, 0], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          });
          const opacity = Math.min(fadeIn, fadeOut);
          if (opacity <= 0.01) return null;

          return (
            <div
              key={idx}
              style={{
                position: "absolute",
                left: `${(c.box.x - 0.005) * 100}%`,
                top: `${(c.box.y - 0.007) * 100}%`,
                width: `${(c.box.w + 0.01) * 100}%`,
                height: `${(c.box.h + 0.014) * 100}%`,
                border: `2px solid ${COLORS.accent}`,
                borderRadius: 6,
                backgroundColor: "rgba(15, 118, 110, 0.05)",
                opacity,
                pointerEvents: "none",
              }}
            >
              <div
                style={{
                  position: "absolute",
                  top: -28,
                  left: 0,
                  padding: "4px 9px",
                  borderRadius: 4,
                  backgroundColor: COLORS.ink,
                  color: COLORS.darkInk,
                  fontFamily: FONTS.mono,
                  fontSize: 12,
                  fontWeight: 600,
                  letterSpacing: "0.04em",
                  whiteSpace: "nowrap",
                }}
              >
                {c.label}
              </div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};
