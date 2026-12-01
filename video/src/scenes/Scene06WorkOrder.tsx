import React from "react";
import { AbsoluteFill } from "remotion";
import { CameraClip } from "../components/CameraClip";
import { CornerTitle } from "../components/OverlayChrome";
import { getClipMeta } from "../data/manifest";
import { SCENES, sec } from "../data/timeline";

export const Scene06WorkOrder: React.FC = () => {
  const meta = getClipMeta("clip_06_work_order");
  const dur = SCENES.s06WorkOrder.durationInFrames;

  return (
    <AbsoluteFill>
      <CameraClip
        clipFile={meta.file}
        startFromSec={meta.ready_sec + 0.15}
        keyframes={[
          { frame: 0, scale: 1.0, focusX: 0.5, focusY: 0.5 },
          { frame: sec(2.4), scale: 1.06, focusX: 0.78, focusY: 0.24 },
          { frame: sec(4.2), scale: 1.0, focusX: 0.5, focusY: 0.45 },
          { frame: sec(10.5), scale: 1.04, focusX: 0.5, focusY: 0.48 },
          { frame: dur, scale: 1.0, focusX: 0.5, focusY: 0.5 },
        ]}
      />
      <CornerTitle
        title="Наряд ТОиР · Формирование и предпросмотр PDF"
        subtitle="ЯЗЫК СМЕНЫ (RU / KZ) · ПОКАЗАНИЯ · РИСК · ЧЕК-ЛИСТ"
        position="bottom-left"
        variant="dark"
        durationInFrames={dur}
      />
    </AbsoluteFill>
  );
};
