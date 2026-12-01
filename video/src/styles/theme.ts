import { continueRender, delayRender, staticFile } from "remotion";

export const COLORS = {
  bg: "#FAFAFA",
  surface: "#FFFFFF",
  subtle: "#F4F4F5",
  hairline: "#E4E4E7",
  hairlineStrong: "#D4D4D8",
  ink: "#09090B",
  inkSecondary: "#52525B",
  inkMuted: "#71717A",
  accent: "#0F766E",
  accentSoft: "rgba(15, 118, 110, 0.08)",
  accentBorder: "rgba(15, 118, 110, 0.28)",
  critical: "#C23B2B",
  criticalSoft: "rgba(194, 59, 43, 0.08)",
  darkBg: "#09090B",
  darkSurface: "#141417",
  darkLine: "#27272A",
  darkInk: "#FAFAFA",
  darkMuted: "#A1A1AA",
  darkAccent: "#14B8A6",
} as const;

export const FONTS = {
  sans: '"Manrope", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
  mono: '"JetBrains Mono", "Cascadia Mono", "Consolas", monospace',
} as const;

let fontPromise: Promise<void> | null = null;

/** Load bundled Manrope TTF deterministically inside Remotion using delayRender. */
export function ensureDemoFontsLoaded(): void {
  if (typeof window === "undefined" || typeof FontFace === "undefined") {
    return;
  }
  if (fontPromise) {
    return;
  }
  const handle = delayRender("Loading Manrope font");
  const weights = ["400", "500", "600", "700", "800"];
  fontPromise = Promise.all(
    weights.map(async (weight) => {
      const face = new FontFace(
        "Manrope",
        `url(${staticFile("fonts/manrope.ttf")}) format("truetype")`,
        { weight }
      );
      const loaded = await face.load();
      (document.fonts as unknown as { add: (font: FontFace) => void }).add(loaded);
    })
  )
    .then(() => undefined)
    .catch(() => undefined)
    .finally(() => {
      continueRender(handle);
    });
}
