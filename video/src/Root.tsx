import React from "react";
import { Composition } from "remotion";
import { LeafGuardDemo, demoSchema } from "./LeafGuardDemo";
import { FPS, HEIGHT, TOTAL_FRAMES, WIDTH } from "./data/timeline";

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="LeafGuardDemo"
      component={LeafGuardDemo}
      durationInFrames={TOTAL_FRAMES}
      fps={FPS}
      width={WIDTH}
      height={HEIGHT}
      schema={demoSchema}
      defaultProps={{
        showSubtitles: true,
        showProgressRail: true,
      }}
    />
  );
};
