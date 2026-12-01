export const FPS = 60;
export const WIDTH = 1920;
export const HEIGHT = 1080;
export const TOTAL_SECONDS = 175;
export const TOTAL_FRAMES = TOTAL_SECONDS * FPS; // 10,500 frames = 2:55

export const sec = (seconds: number): number => Math.round(seconds * FPS);

export interface SceneWindow {
  id: string;
  label: string;
  startSec: number;
  endSec: number;
  startFrame: number;
  durationInFrames: number;
}

function makeScene(id: string, label: string, startSec: number, endSec: number): SceneWindow {
  return {
    id,
    label,
    startSec,
    endSec,
    startFrame: sec(startSec),
    durationInFrames: sec(endSec - startSec),
  };
}

export const SCENES = {
  s01Overview: makeScene("s01_overview", "01 · Обзор смены и Топ-10", 0, 17),
  s02FilterCard: makeScene("s02_filter_card", "02 · Фильтр цехов и карточка", 17, 34),
  s03SensorTabs: makeScene("s03_sensor_tabs", "03 · Датчик, норма, риск, SHAP и чек-лист", 34, 59),
  s04ChatRu: makeScene("s04_chat_ru", "04 · Локальный ассистент (RU)", 59, 80),
  s05ChatKz: makeScene("s05_chat_kz", "05 · Локальный ассистент (KZ -> RU)", 80, 101),
  s06WorkOrder: makeScene("s06_work_order", "06 · Наряд ТОиР и PDF", 101, 121),
  s07Metrics: makeScene("s07_metrics", "07 · Валидация V8-GRAND", 121, 149),
  s08StressLlm: makeScene("s08_stress_llm", "08 · Стресс-тест и аудит LLM V2", 149, 167),
  s09Final: makeScene("s09_final", "09 · Итог и задание бригаде", 167, 175),
} as const;

export const SCENE_LIST: readonly SceneWindow[] = Object.values(SCENES);
