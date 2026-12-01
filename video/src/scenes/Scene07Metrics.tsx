import React from "react";
import {
  AbsoluteFill,
  Img,
  Sequence,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { CameraClip } from "../components/CameraClip";
import { CornerTitle } from "../components/OverlayChrome";
import { getClipMeta } from "../data/manifest";
import { CV_METRICS } from "../data/metrics";
import { SCENES, sec } from "../data/timeline";
import { COLORS, FONTS } from "../styles/theme";

const LIVE_MODAL_FRAMES = sec(10.8);

const MetricsInfographic: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headerIn = spring({
    frame,
    fps,
    config: { damping: 200, stiffness: 180, mass: 0.8 },
  });

  const chartOpacity = interpolate(frame, [18, 44], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const chartY = interpolate(frame, [18, 44], [14, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: COLORS.bg,
        padding: "46px 68px 116px",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        fontFamily: FONTS.sans,
        color: COLORS.ink,
      }}
    >
      {/* Top assertion header */}
      <div
        style={{
          borderBottom: `1px solid ${COLORS.hairline}`,
          paddingBottom: 18,
          opacity: headerIn,
          transform: `translateY(${(1 - headerIn) * 12}px)`,
        }}
      >
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            marginBottom: 8,
          }}
        >
          <span
            style={{
              fontFamily: FONTS.mono,
              fontSize: 13,
              fontWeight: 700,
              letterSpacing: "0.08em",
              color: COLORS.accent,
            }}
          >
            07 / ВАЛИДАЦИЯ МОДЕЛИ · {CV_METRICS.modelTag}
          </span>
          <span
            style={{
              fontFamily: FONTS.mono,
              fontSize: 13,
              color: COLORS.inkMuted,
            }}
          >
            {CV_METRICS.protocol}
          </span>
        </div>
        <h1
          style={{
            margin: 0,
            fontSize: 38,
            fontWeight: 800,
            letterSpacing: "-0.028em",
            lineHeight: 1.14,
          }}
        >
          0.87452 AP, 0.99185 Macro-F1 и всего 6 ошибок из 844 отказов
        </h1>
      </div>

      {/* 4-column KPI strip from artifacts/cv_summary.json */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, 1fr)",
          gap: 16,
          marginTop: 18,
        }}
      >
        {CV_METRICS.cards.map((card, idx) => {
          const cardProg = spring({
            frame: Math.max(0, frame - 8 - idx * 6),
            fps,
            config: { damping: 200, stiffness: 190, mass: 0.75 },
          });
          return (
            <div
              key={card.label}
              style={{
                backgroundColor: COLORS.surface,
                border: `1px solid ${card.accent ? COLORS.accentBorder : COLORS.hairline}`,
                borderTop: `3px solid ${card.accent ? COLORS.accent : COLORS.ink}`,
                borderRadius: 6,
                padding: "16px 20px",
                opacity: cardProg,
                transform: `translateY(${(1 - cardProg) * 12}px)`,
              }}
            >
              <div
                style={{
                  fontFamily: FONTS.mono,
                  fontSize: 12,
                  fontWeight: 600,
                  textTransform: "uppercase",
                  letterSpacing: "0.05em",
                  color: COLORS.inkMuted,
                  marginBottom: 8,
                }}
              >
                {card.label}
              </div>
              <div
                style={{
                  fontFamily: FONTS.mono,
                  fontSize: 38,
                  fontWeight: 700,
                  letterSpacing: "-0.03em",
                  fontVariantNumeric: "tabular-nums",
                  color: card.accent ? COLORS.accent : COLORS.ink,
                  lineHeight: 1.05,
                }}
              >
                {card.value}
              </div>
              <div
                style={{
                  marginTop: 7,
                  fontSize: 14,
                  fontWeight: 500,
                  color: COLORS.inkSecondary,
                }}
              >
                {card.detail}
              </div>
            </div>
          );
        })}
      </div>

      {/* Asymmetric lower ledger: Progression chart + compact OOF table */}
      <div
        style={{
          flex: 1,
          display: "grid",
          gridTemplateColumns: "1.45fr 0.65fr",
          gap: 20,
          marginTop: 18,
          minHeight: 0,
          opacity: chartOpacity,
          transform: `translateY(${chartY}px)`,
        }}
      >
        <div
          style={{
            backgroundColor: COLORS.surface,
            border: `1px solid ${COLORS.hairline}`,
            borderRadius: 6,
            padding: "14px 18px",
            display: "flex",
            flexDirection: "column",
            minHeight: 0,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 8,
            }}
          >
            <span
              style={{
                fontFamily: FONTS.mono,
                fontSize: 12,
                fontWeight: 700,
                color: COLORS.inkMuted,
                letterSpacing: "0.05em",
              }}
            >
              ПРОГРЕСС V4 → V8-GRAND (4-FOLD CAUSAL OOF)
            </span>
            <span style={{ fontFamily: FONTS.mono, fontSize: 12, color: COLORS.inkMuted }}>
              docs/charts/ml_progression.png
            </span>
          </div>
          <div
            style={{
              flex: 1,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              minHeight: 0,
            }}
          >
            <Img
              src={staticFile("charts/ml_progression.png")}
              style={{
                maxWidth: "100%",
                maxHeight: "100%",
                objectFit: "contain",
                display: "block",
              }}
            />
          </div>
        </div>

        <div
          style={{
            backgroundColor: COLORS.surface,
            border: `1px solid ${COLORS.hairline}`,
            borderRadius: 6,
            padding: "18px 20px",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
          }}
        >
          <div>
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 12,
                fontWeight: 700,
                color: COLORS.inkMuted,
                letterSpacing: "0.05em",
                marginBottom: 14,
              }}
            >
              СВОДКА CV_SUMMARY.JSON
            </div>
            <table
              style={{
                width: "100%",
                borderCollapse: "collapse",
                fontSize: 15,
              }}
            >
              <thead>
                <tr style={{ backgroundColor: COLORS.subtle }}>
                  <th style={thStyle("left")}>Модель</th>
                  <th style={thStyle("right")}>AP</th>
                  <th style={thStyle("right")}>F1</th>
                  <th style={thStyle("right")}>Ошибки</th>
                </tr>
              </thead>
              <tbody>
                {CV_METRICS.progression.map((row) => {
                  const isBest = "best" in row && row.best;
                  return (
                    <tr
                      key={row.version}
                      style={{
                        backgroundColor: isBest ? COLORS.accentSoft : COLORS.surface,
                        borderBottom: `1px solid ${COLORS.hairline}`,
                      }}
                    >
                      <td
                        style={{
                          padding: "13px 10px",
                          fontWeight: isBest ? 800 : 600,
                          color: isBest ? COLORS.accent : COLORS.ink,
                        }}
                      >
                        {row.version}
                      </td>
                      <td style={tdNumStyle(isBest)}>{row.ap}</td>
                      <td style={tdNumStyle(isBest)}>{row.f1}</td>
                      <td style={tdNumStyle(isBest)}>{row.errors}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div
            style={{
              paddingTop: 12,
              borderTop: `1px solid ${COLORS.hairline}`,
              fontFamily: FONTS.mono,
              fontSize: 12,
              color: COLORS.inkSecondary,
              lineHeight: 1.5,
            }}
          >
            4 из 7 классов отказов: F1 = 1.0000
            <br />
            Источник: artifacts/cv_summary.json
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};

function thStyle(align: "left" | "right"): React.CSSProperties {
  return {
    padding: "10px 10px",
    textAlign: align,
    fontFamily: FONTS.mono,
    fontSize: 11.5,
    fontWeight: 700,
    textTransform: "uppercase",
    letterSpacing: "0.05em",
    color: COLORS.inkMuted,
    borderBottom: `1px solid ${COLORS.hairline}`,
  };
}

function tdNumStyle(highlight: boolean): React.CSSProperties {
  return {
    padding: "13px 10px",
    textAlign: "right",
    fontFamily: FONTS.mono,
    fontVariantNumeric: "tabular-nums",
    fontWeight: highlight ? 700 : 500,
    color: highlight ? COLORS.accent : COLORS.ink,
  };
}

export const Scene07Metrics: React.FC = () => {
  const frame = useCurrentFrame();
  const meta = getClipMeta("clip_07_metrics");
  const dur = SCENES.s07Metrics.durationInFrames;

  const infoFadeIn = interpolate(
    frame,
    [LIVE_MODAL_FRAMES - 18, LIVE_MODAL_FRAMES + 10],
    [0, 1],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg }}>
      <Sequence from={0} durationInFrames={LIVE_MODAL_FRAMES + 12}>
        <AbsoluteFill>
          <CameraClip
            clipFile={meta.file}
            startFromSec={meta.ready_sec + 0.15}
            keyframes={[
              { frame: 0, scale: 1.0, focusX: 0.5, focusY: 0.5 },
              { frame: sec(3.0), scale: 1.07, focusX: 0.5, focusY: 0.46 },
              { frame: LIVE_MODAL_FRAMES, scale: 1.07, focusX: 0.5, focusY: 0.52 },
            ]}
          />
          <CornerTitle
            title="Метрики валидации в интерфейсе"
            subtitle="4-FOLD CAUSAL OOF · ARTIFACTS/CV_SUMMARY.JSON"
            position="bottom-left"
            variant="dark"
            durationInFrames={LIVE_MODAL_FRAMES}
          />
        </AbsoluteFill>
      </Sequence>

      <Sequence
        from={LIVE_MODAL_FRAMES - 18}
        durationInFrames={dur - (LIVE_MODAL_FRAMES - 18)}
      >
        <AbsoluteFill style={{ opacity: infoFadeIn }}>
          <MetricsInfographic />
        </AbsoluteFill>
      </Sequence>
    </AbsoluteFill>
  );
};
