import React from "react";
import { interpolate, useCurrentFrame, useVideoConfig } from "remotion";
import { SUBTITLE_CUES } from "../data/subtitles";
import { TOTAL_FRAMES } from "../data/timeline";
import { COLORS, FONTS } from "../styles/theme";

interface CornerTitleProps {
  title: string;
  subtitle?: string;
  position?: "top-left" | "bottom-left" | "bottom-center";
  variant?: "light" | "dark";
  fadeInFrames?: number;
  fadeOutStartFrame?: number;
  durationInFrames: number;
}

export const CornerTitle: React.FC<CornerTitleProps> = ({
  title,
  subtitle,
  position = "bottom-left",
  variant = "dark",
  fadeInFrames = 18,
  fadeOutStartFrame,
  durationInFrames,
}) => {
  const frame = useCurrentFrame();
  const outStart = fadeOutStartFrame ?? Math.max(fadeInFrames + 1, durationInFrames - 20);
  const fadeIn = interpolate(frame, [0, fadeInFrames], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const fadeOut =
    outStart >= durationInFrames
      ? 1
      : interpolate(frame, [outStart, durationInFrames], [1, 0], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
        });
  const opacity = Math.min(fadeIn, fadeOut);
  const yShift = interpolate(frame, [0, fadeInFrames], [10, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const isDark = variant === "dark";
  const posStyle: React.CSSProperties =
    position === "top-left"
      ? { top: 32, left: 40 }
      : position === "bottom-center"
        ? { bottom: 118, left: "50%", transform: `translate(-50%, ${yShift}px)` }
        : { bottom: 118, left: 44 };

  return (
    <div
      style={{
        position: "absolute",
        ...posStyle,
        transform: position === "bottom-center" ? posStyle.transform : `translateY(${yShift}px)`,
        opacity,
        backgroundColor: isDark ? "rgba(9, 9, 11, 0.90)" : "rgba(250, 250, 250, 0.94)",
        color: isDark ? COLORS.darkInk : COLORS.ink,
        border: `1px solid ${isDark ? COLORS.darkLine : COLORS.hairline}`,
        borderLeft: `3px solid ${isDark ? COLORS.darkAccent : COLORS.accent}`,
        borderRadius: 6,
        padding: subtitle ? "12px 18px" : "11px 18px",
        display: "flex",
        flexDirection: "column",
        gap: 3,
        maxWidth: 1120,
        pointerEvents: "none",
      }}
    >
      <span
        style={{
          fontFamily: FONTS.sans,
          fontSize: 19,
          fontWeight: 700,
          letterSpacing: "-0.015em",
          lineHeight: 1.25,
        }}
      >
        {title}
      </span>
      {subtitle ? (
        <span
          style={{
            fontFamily: FONTS.mono,
            fontSize: 12.5,
            fontWeight: 500,
            color: isDark ? COLORS.darkMuted : COLORS.inkMuted,
            letterSpacing: "0.03em",
          }}
        >
          {subtitle}
        </span>
      ) : null}
    </div>
  );
};

export const ProgressRail: React.FC = () => {
  const frame = useCurrentFrame();
  const pct = Math.min(100, Math.max(0, (frame / TOTAL_FRAMES) * 100));

  return (
    <div
      style={{
        position: "absolute",
        top: 0,
        left: 0,
        right: 0,
        height: 3,
        backgroundColor: "rgba(228, 228, 231, 0.65)",
        zIndex: 50,
        pointerEvents: "none",
      }}
    >
      <div
        style={{
          width: `${pct.toFixed(3)}%`,
          height: "100%",
          backgroundColor: COLORS.accent,
        }}
      />
    </div>
  );
};

export const SubtitleLayer: React.FC<{ enabled: boolean }> = ({ enabled }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  if (!enabled) return null;

  const currentSec = frame / fps;
  const active = SUBTITLE_CUES.find((c) => currentSec >= c.startSec && currentSec <= c.endSec);
  if (!active) return null;

  const localIn = interpolate(currentSec, [active.startSec, active.startSec + 0.18], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const localOut = interpolate(currentSec, [active.endSec - 0.18, active.endSec], [1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const opacity = Math.min(localIn, localOut);

  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        bottom: 30,
        display: "flex",
        justifyContent: "center",
        paddingInline: 96,
        zIndex: 45,
        pointerEvents: "none",
        opacity,
      }}
    >
      <div
        style={{
          backgroundColor: "rgba(9, 9, 11, 0.88)",
          border: `1px solid ${COLORS.darkLine}`,
          borderRadius: 6,
          padding: "11px 22px",
          maxWidth: 1320,
          textAlign: "center",
          display: "inline-flex",
          alignItems: "center",
          gap: 12,
        }}
      >
        {active.lang === "kk" ? (
          <span
            style={{
              fontFamily: FONTS.mono,
              fontSize: 12,
              fontWeight: 700,
              color: COLORS.darkAccent,
              letterSpacing: "0.06em",
              padding: "2px 6px",
              border: `1px solid rgba(20, 184, 166, 0.35)`,
              borderRadius: 4,
              flexShrink: 0,
            }}
          >
            KZ
          </span>
        ) : null}
        <span
          style={{
            fontFamily: FONTS.sans,
            fontSize: 23,
            fontWeight: 600,
            color: COLORS.darkInk,
            lineHeight: 1.32,
            letterSpacing: "-0.01em",
          }}
        >
          {active.text}
        </span>
      </div>
    </div>
  );
};
