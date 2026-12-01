import React from "react";
import { AbsoluteFill } from "remotion";
import { LlmSpliceClip } from "../components/LlmSpliceClip";
import { getClipMeta } from "../data/manifest";
import { SCENES } from "../data/timeline";

export const Scene05ChatKz: React.FC = () => {
  const meta = getClipMeta("clip_05_chat_kz");
  return (
    <AbsoluteFill>
      <LlmSpliceClip
        meta={meta}
        durationInFrames={SCENES.s05ChatKz.durationInFrames}
        holdAfterSubmitSec={1.45}
        badgeText="Ожидание локальной модели сокращено"
        langTag="KZ → RU"
      />
    </AbsoluteFill>
  );
};
