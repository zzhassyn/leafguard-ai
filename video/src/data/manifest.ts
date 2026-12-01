import rawManifest from "./recordedManifest.json";

export interface FocusBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface ClipMeta {
  file: string;
  ready_sec: number;
  duration_sec: number;
  submit_sec?: number;
  answer_sec?: number;
  wait_sec?: number;
  source_badge?: string;
  focus_boxes?: Record<string, FocusBox | null>;
}

export type ManifestMap = Record<string, ClipMeta>;

export const CLIP_MANIFEST: ManifestMap = rawManifest as ManifestMap;

export function getClipMeta(key: string): ClipMeta {
  return (
    CLIP_MANIFEST[key] ?? {
      file: `${key}.webm`,
      ready_sec: 1.0,
      duration_sec: 20.0,
    }
  );
}
