/** Grounded metrics synchronized with artifacts/cv_summary.json,
 *  docs/stress_test_report.md, and docs/llm_grounding_report.md. */

export const CV_METRICS = {
  modelTag: "V8-GRAND",
  protocol: "4 временных фолда · embargo 7 дн. · 34,800 строк · 844 отказа",
  cards: [
    {
      label: "Risk AP (4 фолда)",
      value: "0.87452",
      detail: "known 0.87777 · Brier 0.00712",
      accent: true,
    },
    {
      label: "Новые агрегаты (Unseen)",
      value: "0.86168",
      detail: "20% удержанных агрегатов",
      accent: false,
    },
    {
      label: "Насосы (Pump AP)",
      value: "0.84022",
      detail: "гидравлический контур",
      accent: false,
    },
    {
      label: "Macro-F1 (7 классов)",
      value: "0.99185",
      detail: "всего 6 ошибок из 844 отказов",
      accent: true,
    },
  ],
  progression: [
    { version: "Baseline", ap: "0.71626", f1: "0.56487", errors: "—" },
    { version: "V6-GRAND", ap: "0.87372", f1: "0.98123", errors: "14 / 844" },
    { version: "V7-GRAND", ap: "0.87372", f1: "0.98780", errors: "9 / 844" },
    { version: "V8-GRAND", ap: "0.87452", f1: "0.99185", errors: "6 / 844", best: true },
  ],
} as const;

export const STRESS_TEST_METRICS = {
  subtitle: "LightGBM + Tri-Fault CPU, четыре фолда",
  headlineDelta: {
    scenario: "Пропуск 30% датчиков",
    apFrom: "0.781",
    apTo: "0.659",
    f1From: "0.956",
    f1To: "0.863",
  },
  rows: [
    { scenario: "Нет 15% датчиков", ap: "0.781 → 0.729", f1: "0.956 → 0.916", highlight: false },
    { scenario: "Нет 30% датчиков", ap: "0.781 → 0.659", f1: "0.956 → 0.863", highlight: true },
    { scenario: "+10 °C среды", ap: "0.781 → 0.772", f1: "0.956 → 0.947", highlight: false },
    { scenario: "Новый цех и ID", ap: "0.781 → 0.663", f1: "0.956 → 0.949", highlight: false },
  ],
} as const;

export const LLM_AUDIT_METRICS = {
  model: "Qwen2.5-3B-Instruct V2 · GGUF Q4_K_M",
  scope: "10 топ-агрегатов V8 · 30 вызовов (GPU offload)",
  stats: [
    { label: "Проверки RU / KZ", value: "40 / 40", sub: "100.0% сверка чисел", accent: true },
    { label: "Медиана ответа", value: "6.9 с", sub: "6,897 мс на RTX 3050", accent: false },
    { label: "Шаблонные fallback", value: "0", sub: "0.0% · 1 авто-retry", accent: true },
    { label: "Проход с 1-й попытки", value: "96.7%", sub: "0 ошибок генерации", accent: false },
  ],
} as const;
