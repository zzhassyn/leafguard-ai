import React from "react";
import { AbsoluteFill } from "remotion";
import { CameraClip, type CalloutHighlight, type CameraKeyframe } from "../components/CameraClip";
import { getClipMeta } from "../data/manifest";
import { SCENES, sec } from "../data/timeline";

export const Scene03SensorTabs: React.FC = () => {
  const meta = getClipMeta("clip_03_sensor_tabs");
  const dur = SCENES.s03SensorTabs.durationInFrames;

  const sensorBox = meta.focus_boxes?.sensor_chart ?? { x: 0.36, y: 0.25, w: 0.34, h: 0.28 };
  const devBox = meta.focus_boxes?.dev_table ?? { x: 0.7, y: 0.25, w: 0.25, h: 0.32 };
  const riskBox = meta.focus_boxes?.risk_trend ?? { x: 0.36, y: 0.56, w: 0.34, h: 0.18 };
  const shapBox = meta.focus_boxes?.shap_chart ?? { x: 0.36, y: 0.48, w: 0.34, h: 0.26 };
  const checkBox = meta.focus_boxes?.checklist ?? { x: 0.71, y: 0.22, w: 0.24, h: 0.46 };

  const keyframes: CameraKeyframe[] = [
    { frame: 0, scale: 1.0, focusX: 0.5, focusY: 0.5 },
    // 1. Sensor vs expected norm + deviation table
    { frame: sec(4.0), scale: 1.18, focusX: (sensorBox.x + devBox.x + devBox.w) / 2, focusY: sensorBox.y + sensorBox.h * 0.52 },
    { frame: sec(9.2), scale: 1.18, focusX: (sensorBox.x + devBox.x + devBox.w) / 2, focusY: sensorBox.y + sensorBox.h * 0.55 },
    // 2. 35-day risk history
    { frame: sec(11.0), scale: 1.24, focusX: riskBox.x + riskBox.w * 0.5, focusY: riskBox.y + riskBox.h * 0.5 },
    { frame: sec(13.4), scale: 1.02, focusX: 0.55, focusY: 0.5 },
    // 3. After scroll down -> SHAP risk factors
    { frame: sec(15.6), scale: 1.22, focusX: shapBox.x + shapBox.w * 0.5, focusY: shapBox.y + shapBox.h * 0.5 },
    { frame: sec(19.2), scale: 1.22, focusX: shapBox.x + shapBox.w * 0.5, focusY: shapBox.y + shapBox.h * 0.5 },
    // 4. Pan smoothly to crew inspection checklist
    { frame: sec(21.0), scale: 1.22, focusX: checkBox.x + checkBox.w * 0.5, focusY: checkBox.y + checkBox.h * 0.48 },
    { frame: sec(23.8), scale: 1.22, focusX: checkBox.x + checkBox.w * 0.5, focusY: checkBox.y + checkBox.h * 0.48 },
    { frame: dur, scale: 1.0, focusX: 0.5, focusY: 0.5 },
  ];

  const callouts: CalloutHighlight[] = [
    {
      startFrame: sec(4.4),
      endFrame: sec(9.2),
      label: "ФАКТ VS ОЖИДАЕМАЯ НОРМА",
      box: {
        x: sensorBox.x,
        y: Math.min(sensorBox.y, devBox.y),
        w: devBox.x + devBox.w - sensorBox.x,
        h: Math.max(sensorBox.h, devBox.h),
      },
    },
    {
      startFrame: sec(10.6),
      endFrame: sec(13.2),
      label: "ИСТОРИЯ 7-ДНЕВНОГО РИСКА",
      box: riskBox,
    },
    {
      startFrame: sec(15.8),
      endFrame: sec(19.4),
      label: "ФАКТОРЫ МОДЕЛИ (SHAP)",
      box: shapBox,
    },
    {
      startFrame: sec(20.6),
      endFrame: sec(24.2),
      label: "ЧЕК-ЛИСТ ДЛЯ БРИГАДЫ",
      box: checkBox,
    },
  ];

  return (
    <AbsoluteFill>
      <CameraClip
        clipFile={meta.file}
        startFromSec={meta.ready_sec + 0.15}
        keyframes={keyframes}
        callouts={callouts}
      />
    </AbsoluteFill>
  );
};
