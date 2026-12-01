import React from "react";
import {
  AbsoluteFill,
  OffthreadVideo,
  Sequence,
  interpolate,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import type { ClipMeta } from "../data/manifest";
import { COLORS, FONTS } from "../styles/theme";

interface LlmSpliceClipProps {
  meta: ClipMeta;
  durationInFrames: number;
  /** How many seconds after submit_sec to hold before cutting the LLM wait */
  holdAfterSubmitSec?: number;
  /** Subtle corner badge shown when the cut removes wait time */
  badgeText?: string;
  /** Optional language tag shown next to badge */
  langTag?: string;
}

/**
 * Cleanly splices out the local LLM wait interval [submit_sec + hold, answer_sec]
 * while keeping both the prompt submission and the full verified response + source.
 */
export const LlmSpliceClip: React.FC<LlmSpliceClipProps> = ({
  meta,
  durationInFrames,
  holdAfterSubmitSec = 0.9,
  badgeText = "Ожидание локальной модели сокращено",
  langTag,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const readySec = meta.ready_sec + 0.15;
  const submitSec = meta.submit_sec ?? readySec + 4.5;
  const answerSec = meta.answer_sec ?? submitSec + 6.5;
  const waitSec = Math.max(0, answerSec - submitSec);

  const part1SourceStartFrame = Math.max(0, Math.round(readySec * fps));
  const rawPart1Sec = Math.max(2.5, submitSec - readySec + holdAfterSubmitSec);
  const maxPart1Frames = Math.round(durationInFrames * 0.48);
  const cutFrame = Math.min(maxPart1Frames, Math.round(rawPart1Sec * fps));

  const part2SourceStartFrame = Math.max(
    part1SourceStartFrame + cutFrame,
    Math.round(Math.max(0, answerSec - 0.18) * fps)
  );
  const part2Duration = Math.max(1, durationInFrames - cutFrame);

  // Brief subtle architectural transition pulse right at the splice seam
  const seamFlash = interpolate(
    frame,
    [cutFrame - 6, cutFrame, cutFrame + 14],
    [0, 0.16, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  // Technical wait-cut badge visible from just before the cut through answer inspection
  const badgeOpacity = interpolate(
    frame,
    [cutFrame - 12, cutFrame + 8, durationInFrames - 28, durationInFrames - 8],
    [0, 1, 1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const badgeTranslateY = interpolate(frame, [cutFrame - 12, cutFrame + 8], [10, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // Gentle focus zoom slightly into the lower chat answer zone after cut
  const postCutScale = interpolate(
    frame,
    [cutFrame, cutFrame + 36, durationInFrames - 75, durationInFrames - 25],
    [1.0, 1.045, 1.045, 1.0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg, overflow: "hidden" }}>
      <Sequence from={0} durationInFrames={cutFrame}>
        <AbsoluteFill>
          <OffthreadVideo
            src={staticFile(`clips/${meta.file}`)}
            startFrom={part1SourceStartFrame}
            muted
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        </AbsoluteFill>
      </Sequence>

      <Sequence from={cutFrame} durationInFrames={part2Duration}>
        <AbsoluteFill
          style={{
            transform: `scale(${postCutScale.toFixed(4)})`,
            transformOrigin: "62% 52%",
          }}
        >
          <OffthreadVideo
            src={staticFile(`clips/${meta.file}`)}
            startFrom={part2SourceStartFrame}
            muted
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        </AbsoluteFill>
      </Sequence>

      {seamFlash > 0.005 ? (
        <AbsoluteFill
          style={{
            backgroundColor: COLORS.bg,
            opacity: seamFlash,
            pointerEvents: "none",
          }}
        />
      ) : null}

      {/* Crisp bottom technical pill — positioned safely above the subtitle rail */}
      {badgeOpacity > 0.01 ? (
        <div
          style={{
            position: "absolute",
            right: 48,
            bottom: 118,
            display: "flex",
            alignItems: "center",
            gap: 12,
            padding: "10px 16px",
            backgroundColor: "rgba(9, 9, 11, 0.90)",
            border: `1px solid ${COLORS.darkLine}`,
            borderLeft: `3px solid ${COLORS.darkAccent}`,
            borderRadius: 6,
            opacity: badgeOpacity,
            transform: `translateY(${badgeTranslateY}px)`,
            fontFamily: FONTS.sans,
            color: COLORS.darkInk,
          }}
        >
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: 999,
              backgroundColor: COLORS.darkAccent,
              flexShrink: 0,
            }}
          />
          <span style={{ fontSize: 16, fontWeight: 600, letterSpacing: "-0.01em" }}>
            {badgeText}
          </span>
          {waitSec > 0.4 ? (
            <span
              style={{
                fontFamily: FONTS.mono,
                fontSize: 14,
                fontWeight: 600,
                color: COLORS.darkMuted,
                borderLeft: `1px solid ${COLORS.darkLine}`,
                paddingLeft: 10,
                fontVariantNumeric: "tabular-nums",
              }}
            >
              {waitSec.toFixed(1)} с → 0.3 с
            </span>
          ) : null}
          {langTag ? (
            <span
              style={{
                fontFamily: FONTS.mono,
                fontSize: 12,
                fontWeight: 700,
                color: COLORS.darkAccent,
                letterSpacing: "0.06em",
              }}
            >
              {langTag}
            </span>
          ) : null}
        </div>
      ) : null}
    </AbsoluteFill>
  );
};
