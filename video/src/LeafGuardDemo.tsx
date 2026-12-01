import React from "react";
import { AbsoluteFill, Sequence } from "remotion";
import { z } from "zod";
import { ProgressRail, SubtitleLayer } from "./components/OverlayChrome";
import { SCENES } from "./data/timeline";
import { Scene01Overview } from "./scenes/Scene01Overview";
import { Scene02FilterCard } from "./scenes/Scene02FilterCard";
import { Scene03SensorTabs } from "./scenes/Scene03SensorTabs";
import { Scene04ChatRu } from "./scenes/Scene04ChatRu";
import { Scene05ChatKz } from "./scenes/Scene05ChatKz";
import { Scene06WorkOrder } from "./scenes/Scene06WorkOrder";
import { Scene07Metrics } from "./scenes/Scene07Metrics";
import { Scene08StressLlm } from "./scenes/Scene08StressLlm";
import { Scene09Final } from "./scenes/Scene09Final";
import { COLORS, ensureDemoFontsLoaded } from "./styles/theme";

export const demoSchema = z.object({
  showSubtitles: z.boolean().default(true),
  showProgressRail: z.boolean().default(true),
});

export type LeafGuardDemoProps = z.infer<typeof demoSchema>;

export const LeafGuardDemo: React.FC<LeafGuardDemoProps> = ({
  showSubtitles = true,
  showProgressRail = true,
}) => {
  ensureDemoFontsLoaded();

  return (
    <AbsoluteFill style={{ backgroundColor: COLORS.bg }}>
      <Sequence
        name={SCENES.s01Overview.label}
        from={SCENES.s01Overview.startFrame}
        durationInFrames={SCENES.s01Overview.durationInFrames}
      >
        <Scene01Overview />
      </Sequence>

      <Sequence
        name={SCENES.s02FilterCard.label}
        from={SCENES.s02FilterCard.startFrame}
        durationInFrames={SCENES.s02FilterCard.durationInFrames}
      >
        <Scene02FilterCard />
      </Sequence>

      <Sequence
        name={SCENES.s03SensorTabs.label}
        from={SCENES.s03SensorTabs.startFrame}
        durationInFrames={SCENES.s03SensorTabs.durationInFrames}
      >
        <Scene03SensorTabs />
      </Sequence>

      <Sequence
        name={SCENES.s04ChatRu.label}
        from={SCENES.s04ChatRu.startFrame}
        durationInFrames={SCENES.s04ChatRu.durationInFrames}
      >
        <Scene04ChatRu />
      </Sequence>

      <Sequence
        name={SCENES.s05ChatKz.label}
        from={SCENES.s05ChatKz.startFrame}
        durationInFrames={SCENES.s05ChatKz.durationInFrames}
      >
        <Scene05ChatKz />
      </Sequence>

      <Sequence
        name={SCENES.s06WorkOrder.label}
        from={SCENES.s06WorkOrder.startFrame}
        durationInFrames={SCENES.s06WorkOrder.durationInFrames}
      >
        <Scene06WorkOrder />
      </Sequence>

      <Sequence
        name={SCENES.s07Metrics.label}
        from={SCENES.s07Metrics.startFrame}
        durationInFrames={SCENES.s07Metrics.durationInFrames}
      >
        <Scene07Metrics />
      </Sequence>

      <Sequence
        name={SCENES.s08StressLlm.label}
        from={SCENES.s08StressLlm.startFrame}
        durationInFrames={SCENES.s08StressLlm.durationInFrames}
      >
        <Scene08StressLlm />
      </Sequence>

      <Sequence
        name={SCENES.s09Final.label}
        from={SCENES.s09Final.startFrame}
        durationInFrames={SCENES.s09Final.durationInFrames}
      >
        <Scene09Final />
      </Sequence>

      {showProgressRail ? <ProgressRail /> : null}
      <SubtitleLayer enabled={showSubtitles} />
    </AbsoluteFill>
  );
};
