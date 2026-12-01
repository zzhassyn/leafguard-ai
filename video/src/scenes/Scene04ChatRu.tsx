import React from "react";
import { AbsoluteFill } from "remotion";
import { LlmSpliceClip } from "../components/LlmSpliceClip";
import { getClipMeta } from "../data/manifest";
import { SCENES } from "../data/timeline";

export const Scene04ChatRu: React.FC = () => {
  const meta = getClipMeta("clip_04_chat_ru");
  return (
    <AbsoluteFill>
      <LlmSpliceClip
        meta={meta}
        durationInFrames={SCENES.s04ChatRu.durationInFrames}
        holdAfterSubmitSec={0.85}
        badgeText="Ожидание локальной модели сокращено"
        langTag="RU · NUMERIC GUARDRAIL"
      />
    </AbsoluteFill>
  );
};
