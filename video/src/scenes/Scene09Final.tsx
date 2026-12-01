import React from "react";
import { AbsoluteFill } from "remotion";
import { CameraClip } from "../components/CameraClip";
import { CornerTitle } from "../components/OverlayChrome";
import { getClipMeta } from "../data/manifest";
import { SCENES } from "../data/timeline";

export const Scene09Final: React.FC = () => {
  const meta = getClipMeta("clip_08_final_checklist");
  const dur = SCENES.s09Final.durationInFrames;

  return (
    <AbsoluteFill>
      <CameraClip
        clipFile={meta.file}
        startFromSec={meta.ready_sec + 0.15}
        keyframes={[
          { frame: 0, scale: 1.0, focusX: 0.55, focusY: 0.45 },
          { frame: dur, scale: 1.04, focusX: 0.62, focusY: 0.42 },
        ]}
      />
      <CornerTitle
        title="Приоритет, обоснование и задание бригаде · Решение принимает инженер"
        subtitle="LEAFGUARD AI · V8-GRAND · PREDICTIVE MAINTENANCE"
        position="bottom-center"
        variant="dark"
        fadeInFrames={20}
        fadeOutStartFrame={dur + 10}
        durationInFrames={dur}
      />
    </AbsoluteFill>
  );
};
