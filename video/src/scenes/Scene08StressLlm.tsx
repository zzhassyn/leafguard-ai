import React from "react";
import {
  AbsoluteFill,
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";
import { LLM_AUDIT_METRICS, STRESS_TEST_METRICS } from "../data/metrics";
import { COLORS, FONTS } from "../styles/theme";

export const Scene08StressLlm: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const headIn = spring({
    frame,
    fps,
    config: { damping: 200, stiffness: 180, mass: 0.8 },
  });

  const leftIn = spring({
    frame: Math.max(0, frame - 10),
    fps,
    config: { damping: 200, stiffness: 170, mass: 0.85 },
  });

  const rightIn = spring({
    frame: Math.max(0, frame - 22),
    fps,
    config: { damping: 200, stiffness: 170, mass: 0.85 },
  });

  // Subtle focus emphasis transitions from stress test (0-8.5s) to LLM V2 audit (8.5-18s)
  const llmHighlight = interpolate(frame, [500, 540], [0, 1], {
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
      {/* Header */}
      <div
        style={{
          borderBottom: `1px solid ${COLORS.hairline}`,
          paddingBottom: 18,
          opacity: headIn,
          transform: `translateY(${(1 - headIn) * 10}px)`,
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
            08 / СТРЕСС-ТЕСТ УСТОЙЧИВОСТИ И АУДИТ LLM V2
          </span>
          <span style={{ fontFamily: FONTS.mono, fontSize: 13, color: COLORS.inkMuted }}>
            stress_test_report.md · llm_grounding_report.md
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
          30% пропусков датчиков: AP 0.781 → 0.659 · LLM V2: 40/40 RU/KZ и 0 fallback
        </h1>
      </div>

      {/* Main asymmetric 2-column grid */}
      <div
        style={{
          flex: 1,
          display: "grid",
          gridTemplateColumns: "1.26fr 0.84fr",
          gap: 24,
          marginTop: 20,
          minHeight: 0,
        }}
      >
        {/* Left: Stress test robustness chart + measured deltas */}
        <div
          style={{
            backgroundColor: COLORS.surface,
            border: `1px solid ${COLORS.hairline}`,
            borderRadius: 6,
            padding: "18px 22px",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            minHeight: 0,
            opacity: leftIn,
            transform: `translateY(${(1 - leftIn) * 14}px)`,
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "baseline",
              marginBottom: 10,
            }}
          >
            <span
              style={{
                fontSize: 17,
                fontWeight: 700,
                color: COLORS.ink,
                letterSpacing: "-0.015em",
              }}
            >
              {STRESS_TEST_METRICS.subtitle}
            </span>
            <span
              style={{
                fontFamily: FONTS.mono,
                fontSize: 13,
                fontWeight: 700,
                color: COLORS.critical,
                backgroundColor: COLORS.criticalSoft,
                padding: "4px 10px",
                borderRadius: 4,
              }}
            >
              30% пропусков: AP {STRESS_TEST_METRICS.headlineDelta.apFrom} →{" "}
              {STRESS_TEST_METRICS.headlineDelta.apTo}
            </span>
          </div>

          <div
            style={{
              flex: 1,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              minHeight: 0,
              paddingBlock: 4,
            }}
          >
            <Img
              src={staticFile("charts/stress_test_robustness.png")}
              style={{
                maxWidth: "100%",
                maxHeight: "100%",
                objectFit: "contain",
                display: "block",
              }}
            />
          </div>

          {/* Measured deltas table */}
          <div
            style={{
              marginTop: 12,
              paddingTop: 12,
              borderTop: `1px solid ${COLORS.hairline}`,
              display: "grid",
              gridTemplateColumns: "repeat(4, 1fr)",
              gap: 10,
            }}
          >
            {STRESS_TEST_METRICS.rows.map((row) => (
              <div
                key={row.scenario}
                style={{
                  backgroundColor: row.highlight ? COLORS.criticalSoft : COLORS.subtle,
                  border: `1px solid ${row.highlight ? "rgba(194,59,43,0.32)" : COLORS.hairline}`,
                  borderRadius: 5,
                  padding: "9px 11px",
                }}
              >
                <div
                  style={{
                    fontSize: 12,
                    fontWeight: 700,
                    color: row.highlight ? COLORS.critical : COLORS.inkSecondary,
                    marginBottom: 4,
                  }}
                >
                  {row.scenario}
                </div>
                <div
                  style={{
                    fontFamily: FONTS.mono,
                    fontSize: 13.5,
                    fontWeight: 700,
                    fontVariantNumeric: "tabular-nums",
                    color: COLORS.ink,
                  }}
                >
                  AP {row.ap}
                </div>
                <div
                  style={{
                    fontFamily: FONTS.mono,
                    fontSize: 12,
                    fontVariantNumeric: "tabular-nums",
                    color: COLORS.inkMuted,
                    marginTop: 2,
                  }}
                >
                  F1 {row.f1}
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right: V2 LLM Grounding Audit card */}
        <div
          style={{
            backgroundColor: COLORS.surface,
            border: `1px solid ${llmHighlight > 0.3 ? COLORS.accent : COLORS.hairline}`,
            borderTop: `4px solid ${COLORS.accent}`,
            borderRadius: 6,
            padding: "22px 24px",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            opacity: rightIn,
            transform: `translateY(${(1 - rightIn) * 14}px)`,
          }}
        >
          <div>
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 12,
                fontWeight: 700,
                color: COLORS.accent,
                letterSpacing: "0.06em",
                marginBottom: 6,
              }}
            >
              ЛОКАЛЬНАЯ LLM V2 · NUMERIC GUARDRAIL
            </div>
            <div
              style={{
                fontSize: 21,
                fontWeight: 800,
                letterSpacing: "-0.02em",
                color: COLORS.ink,
              }}
            >
              {LLM_AUDIT_METRICS.model}
            </div>
            <div
              style={{
                fontFamily: FONTS.mono,
                fontSize: 13,
                color: COLORS.inkMuted,
                marginTop: 5,
              }}
            >
              {LLM_AUDIT_METRICS.scope}
            </div>
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gap: 14,
              marginBlock: 18,
            }}
          >
            {LLM_AUDIT_METRICS.stats.map((st, idx) => {
              const sProg = spring({
                frame: Math.max(0, frame - 26 - idx * 6),
                fps,
                config: { damping: 200, stiffness: 190, mass: 0.75 },
              });
              return (
                <div
                  key={st.label}
                  style={{
                    backgroundColor: st.accent ? COLORS.accentSoft : COLORS.subtle,
                    border: `1px solid ${st.accent ? COLORS.accentBorder : COLORS.hairline}`,
                    borderRadius: 6,
                    padding: "16px 16px",
                    opacity: sProg,
                    transform: `translateY(${(1 - sProg) * 10}px)`,
                  }}
                >
                  <div
                    style={{
                      fontFamily: FONTS.mono,
                      fontSize: 11.5,
                      fontWeight: 600,
                      textTransform: "uppercase",
                      letterSpacing: "0.04em",
                      color: COLORS.inkMuted,
                      marginBottom: 8,
                    }}
                  >
                    {st.label}
                  </div>
                  <div
                    style={{
                      fontFamily: FONTS.mono,
                      fontSize: 36,
                      fontWeight: 700,
                      letterSpacing: "-0.03em",
                      fontVariantNumeric: "tabular-nums",
                      color: st.accent ? COLORS.accent : COLORS.ink,
                      lineHeight: 1.05,
                    }}
                  >
                    {st.value}
                  </div>
                  <div
                    style={{
                      marginTop: 6,
                      fontSize: 13,
                      fontWeight: 500,
                      color: COLORS.inkSecondary,
                    }}
                  >
                    {st.sub}
                  </div>
                </div>
              );
            })}
          </div>

          <div
            style={{
              padding: "12px 14px",
              backgroundColor: COLORS.subtle,
              borderLeft: `3px solid ${COLORS.ink}`,
              borderRadius: 4,
              fontSize: 13.5,
              fontWeight: 600,
              color: COLORS.inkSecondary,
              lineHeight: 1.45,
            }}
          >
            Числовая сверка проверяет каждое значение в ответе модели относительно Fact-JSON
            агрегата. Окончательное решение подтверждает инженер.
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
