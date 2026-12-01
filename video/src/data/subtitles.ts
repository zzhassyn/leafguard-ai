export interface SubtitleCue {
  id: number;
  startSec: number;
  endSec: number;
  lang: "ru" | "kk";
  text: string;
}

/** Exact voiceover cues synchronized 1:1 with video/subtitles.srt and docs/demo_script_3min_ru.md */
export const SUBTITLE_CUES: readonly SubtitleCue[] = [
  // 0:00–0:17 (Overview)
  {
    id: 1,
    startSec: 0.6,
    endSec: 8.6,
    lang: "ru",
    text: "LeafGuard помогает мастеру определить, какие агрегаты осмотреть первыми.",
  },
  {
    id: 2,
    startSec: 8.9,
    endSec: 16.5,
    lang: "ru",
    text: "Мы оцениваем риск отказа на семь дней и вероятный тип неисправности.",
  },

  // 0:17–0:34 (Workshop filter + top asset card)
  {
    id: 3,
    startSec: 17.6,
    endSec: 24.4,
    lang: "ru",
    text: "Фильтр показывает приоритеты конкретного цеха.",
  },
  {
    id: 4,
    startSec: 24.8,
    endSec: 33.4,
    lang: "ru",
    text: "В карточке видно, на какую дату сделан прогноз и сколько времени прошло после ремонта.",
  },

  // 0:34–0:59 (Sensor tab, norm, risk history, SHAP, checklist)
  {
    id: 5,
    startSec: 34.6,
    endSec: 42.4,
    lang: "ru",
    text: "Сравниваем датчик с нормой для текущего режима.",
  },
  {
    id: 6,
    startSec: 42.8,
    endSec: 51.4,
    lang: "ru",
    text: "Видим величину отклонения, историю семидневного риска и факторы модели.",
  },
  {
    id: 7,
    startSec: 51.8,
    endSec: 58.4,
    lang: "ru",
    text: "Из этих данных формируется список проверок.",
  },

  // 0:59–1:20 (RU Chat + Numeric Guardrail)
  {
    id: 8,
    startSec: 59.8,
    endSec: 69.2,
    lang: "ru",
    text: "Локальный помощник отвечает по выбранному агрегату.",
  },
  {
    id: 9,
    startSec: 69.6,
    endSec: 79.4,
    lang: "ru",
    text: "Числа ответа сверяются с его измерениями и расчётами.",
  },

  // 1:20–1:41 (KZ Chat + return to RU)
  {
    id: 10,
    startSec: 81.0,
    endSec: 90.4,
    lang: "kk",
    text: "Тексеру тізімі қазақ тілінде де қолжетімді.",
  },
  {
    id: 11,
    startSec: 90.8,
    endSec: 100.2,
    lang: "kk",
    text: "Бригада тапсырманы өз тілінде оқи алады.",
  },

  // 1:41–2:01 (Work order + PDF preview)
  {
    id: 12,
    startSec: 101.8,
    endSec: 111.4,
    lang: "ru",
    text: "Из карточки получаем наряд на текущем языке интерфейса",
  },
  {
    id: 13,
    startSec: 111.7,
    endSec: 120.2,
    lang: "ru",
    text: "с показаниями датчиков, уровнем риска и перечнем проверок.",
  },

  // 2:01–2:29 (Validation metrics + ml_progression.png)
  {
    id: 14,
    startSec: 121.8,
    endSec: 130.6,
    lang: "ru",
    text: "На четырёх временных фолдах V8-GRAND получил AP 0,87452.",
  },
  {
    id: 15,
    startSec: 131.0,
    endSec: 139.8,
    lang: "ru",
    text: "Для новых агрегатов AP 0,86168, по насосам — 0,84022.",
  },
  {
    id: 16,
    startSec: 140.2,
    endSec: 148.4,
    lang: "ru",
    text: "Macro-F1 по семи классам на строках с отказом — 0,99185, всего 6 ошибок из 844.",
  },

  // 2:29–2:47 (Stress test + LLM V2 audit)
  {
    id: 17,
    startSec: 149.6,
    endSec: 157.8,
    lang: "ru",
    text: "При пропуске 30% показаний AP контрольной модели снизился с 0,781 до 0,659.",
  },
  {
    id: 18,
    startSec: 158.2,
    endSec: 166.5,
    lang: "ru",
    text: "Локальная LLM V2 на десяти агрегатах V8 прошла 40 из 40 проверок RU/KZ при медиане 6,9 с и нуле fallback.",
  },

  // 2:47–2:55 (Final checklist)
  {
    id: 19,
    startSec: 167.5,
    endSec: 174.5,
    lang: "ru",
    text: "Мастер получает приоритет, обоснование и задание бригаде. Решение об осмотре принимает инженер.",
  },
] as const;
