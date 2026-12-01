import React from "react";
import { AbsoluteFill } from "remotion";
import { CameraClip } from "../components/CameraClip";
import { CornerTitle } from "../components/OverlayChrome";
import { getClipMeta } from "../data/manifest";
import { SCENES, sec } from "../data/timeline";

export const Scene01Overview: React.FC = () => {
  const meta = getClipMeta("clip_01_overview");
  const dur = SCENES.s01Overview.durationInFrames;

  return (
    <AbsoluteFill>
      <CameraClip
        clipFile={meta.file}
        startFromSec={meta.ready_sec + 0.15}
        keyframes={[
          { frame: 0, scale: 1.0, focusX: 0.5, focusY: 0.5 },
          { frame: sec(5.5), scale: 1.025, focusX: 0.48, focusY: 0.36 },
          { frame: sec(12.5), scale: 1.03, focusX: 0.34, focusY: 0.62 },
          { frame: dur, scale: 1.0, focusX: 0.5, focusY: 0.5 },
        ]}
      />
      <CornerTitle
        title="LeafGuard AI · Прогноз отказов на 7 дней"
        subtitle="V8-GRAND · 240 АГРЕГАТОВ · 5 ЦЕХОВ · 100% ЛОКАЛЬНО"
        position="bottom-left"
        variant="dark"
        durationInFrames={dur}
      />
    </AbsoluteFill>
  );
};
