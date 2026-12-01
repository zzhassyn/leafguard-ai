import React from "react";
import { AbsoluteFill } from "remotion";
import { CameraClip, type CalloutHighlight, type CameraKeyframe } from "../components/CameraClip";
import { getClipMeta } from "../data/manifest";
import { SCENES, sec } from "../data/timeline";

export const Scene02FilterCard: React.FC = () => {
  const meta = getClipMeta("clip_02_filter_card");
  const dur = SCENES.s02FilterCard.durationInFrames;

  const dateBox = meta.focus_boxes?.forecast_date ?? { x: 0.25, y: 0.44, w: 0.08, h: 0.04 };
  const repairBox = meta.focus_boxes?.repair_badge ?? { x: 0.56, y: 0.45, w: 0.14, h: 0.04 };
  const headerBox = meta.focus_boxes?.dossier_header ?? { x: 0.36, y: 0.43, w: 0.6, h: 0.11 };

  const midX = (dateBox.x + dateBox.w / 2 + repairBox.x + repairBox.w / 2) / 2;
  const midY = (dateBox.y + dateBox.h / 2 + repairBox.y + repairBox.h / 2) / 2;

  const keyframes: CameraKeyframe[] = [
    { frame: 0, scale: 1.0, focusX: 0.5, focusY: 0.5 },
    { frame: sec(2.0), scale: 1.06, focusX: 0.68, focusY: 0.32 },
    { frame: sec(6.5), scale: 1.04, focusX: 0.52, focusY: 0.38 },
    // Smooth accent zoom onto forecast date & time since last repair once top card opens
    { frame: sec(10.0), scale: 1.0, focusX: 0.5, focusY: 0.5 },
    { frame: sec(11.6), scale: 1.24, focusX: midX, focusY: midY },
    { frame: sec(15.4), scale: 1.24, focusX: headerBox.x + headerBox.w * 0.42, focusY: headerBox.y + headerBox.h * 0.5 },
    { frame: dur, scale: 1.02, focusX: 0.5, focusY: 0.5 },
  ];

  const callouts: CalloutHighlight[] = [
    {
      startFrame: sec(11.4),
      endFrame: sec(15.8),
      label: "ДАТА ПРОГНОЗА",
      box: dateBox,
    },
    {
      startFrame: sec(12.2),
      endFrame: sec(16.2),
      label: "ВРЕМЯ ПОСЛЕ РЕМОНТА",
      box: repairBox,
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
