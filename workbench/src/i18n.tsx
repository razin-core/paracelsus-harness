import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type Locale = "en" | "uk" | "ru";

const LOCALE_STORAGE_KEY = "paracelsus_ui_locale_v1";

export const LOCALES: readonly { code: Locale; label: string }[] = [
  { code: "en", label: "EN" },
  { code: "uk", label: "UK" },
  { code: "ru", label: "RU" },
];

const CALCULATOR_NAMES: Record<string, Record<Locale, string>> = {
  cockcroft_gault_crcl: {
    en: "Creatinine Clearance (Cockcroft-Gault)",
    uk: "Кліренс креатиніну (Кокрофта–Голта)",
    ru: "Клиренс креатинина (Кокрофта–Голта)",
  },
  ckd_epi_2021_cr: {
    en: "CKD-EPI 2021 eGFR (Creatinine)",
    uk: "ШКФ за CKD-EPI 2021 (креатинін)",
    ru: "СКФ по CKD-EPI 2021 (креатинин)",
  },
  cha2ds2_vasc: {
    en: "CHA2DS2-VASc Stroke Risk Score",
    uk: "Шкала CHA2DS2-VASc (ризик інсульту при ФП)",
    ru: "Шкала CHA2DS2-VASc (риск инсульта при ФП)",
  },
  map: {
    en: "Mean Arterial Pressure (MAP)",
    uk: "Середній артеріальний тиск (САТ / MAP)",
    ru: "Среднее артериальное давление (САД / MAP)",
  },
  bmi: {
    en: "Body Mass Index (BMI)",
    uk: "Індекс маси тіла (ІМТ / BMI)",
    ru: "Индекс массы тела (ИМТ / BMI)",
  },
  corrected_calcium: {
    en: "Corrected Calcium (Hypoalbuminemia)",
    uk: "Коригований кальцій (за альбуміном)",
    ru: "Скорректированный кальций (по альбумину)",
  },
  wells_pe: {
    en: "Wells' Criteria for Pulmonary Embolism",
    uk: "Шкала Веллса для ТЕЛА (Wells PE)",
    ru: "Шкала Уэллса для ТЭЛА (Wells PE)",
  },
  qtc_bazett: {
    en: "QTc Interval (Bazett Formula)",
    uk: "Інтервал QTc (формула Базетта)",
    ru: "Интервал QTc (формула Базетта)",
  },
  wells_dvt: {
    en: "Wells' Criteria for DVT",
    uk: "Шкала Веллса для ТГВ (Wells DVT)",
    ru: "Шкала Уэллса для ТГВ (Wells DVT)",
  },
  heart_score: {
    en: "HEART Score for Major Cardiac Events",
    uk: "Шкала HEART (ризик MACE при болю в грудях)",
    ru: "Шкала HEART (риск MACE при боли в груди)",
  },
  meld_na_2016: {
    en: "MELD-Na Score (UNOS/OPTN 2016)",
    uk: "Шкала MELD-Na (UNOS/OPTN 2016)",
    ru: "Шкала MELD-Na (UNOS/OPTN 2016)",
  },
  has_bled: {
    en: "HAS-BLED Bleeding Risk Score",
    uk: "Шкала HAS-BLED (ризик кровотечі)",
    ru: "Шкала HAS-BLED (риск кровотечения)",
  },
  corrected_sodium: {
    en: "Corrected Sodium (Katz Hyperglycemia)",
    uk: "Коригований натрій при гіперглікемії (Катц)",
    ru: "Скорректированный натрий при гипергликемии (Катц)",
  },
  serum_osmolality: {
    en: "Calculated Serum Osmolality",
    uk: "Розрахункова осмоляльність сироватки",
    ru: "Расчётная осмоляльность сыворотки",
  },
  anion_gap: {
    en: "Serum Anion Gap",
    uk: "Аніонна різниця сироватки (Anion Gap)",
    ru: "Анионный интервал сыворотки (Anion Gap)",
  },
  fena: {
    en: "Fractional Excretion of Sodium (FENa)",
    uk: "Фракційна екскреція натрію (FENa)",
    ru: "Фракционная экскреция натрия (FENa)",
  },
  ldl_friedewald: {
    en: "LDL Cholesterol (Friedewald)",
    uk: "ХС ЛПНЩ за Фрідевальдом (LDL)",
    ru: "ХС ЛПНП по Фридевальду (LDL)",
  },
  curb_65: {
    en: "CURB-65 Pneumonia Severity Score",
    uk: "Шкала CURB-65 (тяжкість пневмонії)",
    ru: "Шкала CURB-65 (тяжесть пневмонии)",
  },
  qtc_fridericia: {
    en: "QTc Interval (Fridericia Formula)",
    uk: "Інтервал QTc (формула Фрідерічіа)",
    ru: "Интервал QTc (формула Фридеричиа)",
  },
  bsa_mosteller: {
    en: "Body Surface Area (Mosteller)",
    uk: "Площа поверхні тіла (Мостеллер / BSA)",
    ru: "Площадь поверхности тела (Мостеллер / BSA)",
  },
};

const TRANSLATIONS = {
  en: {
    // Modal
    modalTitle: "Clinician-Operator Verification Notice",
    modalSubtitle: "HAI-DEF Research & Evaluation Harness · Non-Diagnostic",
    modalDisclaimerFallback:
      "NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF): Not for clinical decision-making; outputs may be interpreted only by a qualified, trained clinician-operator.",
    modalRule1Lead: "Outputs are intended strictly for ",
    modalRule1Strong: "trained clinician-operators and clinical AI researchers",
    modalRule1Tail: " auditing extraction provenance, unit normalization, and gate behavior.",
    modalRule2Strong: "Not a medical device (SaMD):",
    modalRule2Tail: " never use unverified outputs for autonomous diagnosis, triage, or treatment decisions.",
    modalRule3Prefix: "All ",
    modalRule3Mid: " intervals and ",
    modalRule3Tail: " overrides remain the responsibility of the reviewing clinician.",
    modalCheckbox:
      "I confirm that I am a trained clinician-operator or researcher and understand that Paracelsus is a non-diagnostic audit workbench.",
    modalDismissHint: "Confirmation is required before entering the Evidence Workbench.",
    modalConfirmBtn: "Acknowledge & Enter Workbench",

    // Topbar & Modes
    modeReplay: "Replay",
    modeLive: "Live",
    selectRunPlaceholder: "Select replay run",
    researchReplayBadge: "RESEARCH ONLY · REPLAY",
    researchLiveBadge: "RESEARCH ONLY · LIVE",
    researchShortBadge: "RESEARCH ONLY",
    prevCase: "Previous case (k)",
    nextCase: "Next case (j)",
    casesBtn: "Cases",
    closeCases: "Close case list",
    mobileTabNote: "Clinical Note",
    mobileTabResult: "Verification",

    // Filter bar & Rail
    filterAll: "All",
    filterErrors: "Errors",
    filterRepaired: "Repaired",
    filterWarnings: "Warnings",
    filterSearchPlaceholder: "Filter case ID or slug...",
    railLoading: "Loading cases…",
    railEmpty: "No cases match active filters.",
    loadingTrace: "Loading verification trace…",
    selectCasePrompt: "Select a case to inspect.",
    apiErrorTitle: "Unable to reach Paracelsus UI API",

    // Command Palette
    palettePlaceholder: "Jump to run, case ID, or calculator...",
    paletteEmpty: "No matching runs, cases, or calculators.",
    paletteGroupRuns: "Runs",
    paletteGroupCases: "Cases",
    paletteGroupCalcs: "Calculators",
    paletteAllCalcs: "All Calculators (clear filter)",
    paletteRegistered: "registered",

    // Note Viewer
    noteTitle: "Source Clinical Note",
    legendExtracted: "extracted",
    legendAbsent: "absent",
    legendWarning: "warning",
    legendViolation: "violation",
    notePromptLabel: "Prompt",
    noteRedactedBanner:
      "Local MedCalc-Bench CSV not found — displaying verified verbatim quotes from the trace only.",
    noteFooterSpans: "verified spans",
    noteFooterChars: "chars",
    noteFooterTemporal: "temporal",

    // Outcome & Verification
    outcomeAnswered: "ANSWERED",
    outcomePartial: "PARTIAL",
    outcomeAbstain: "ABSTAIN",
    unmentionedSuffix: "unmentioned",
    supersededPrefix: "superseded →",
    resetReplay: "Reset Replay",
    provisionalLabel: "Provisional",
    boundsLabel: "Bounds",
    abstainFallbackMsg: "Verification gates blocked calculation; no numeric answer emitted.",

    // Partial Resume Drawer
    resumeTitle: "Complete Unmentioned Criteria",
    resumeBadge: "0 ms · 0 LLM calls · Gates 2–3",
    absentFalse: "Absent (False)",
    presentTrue: "Present (True)",
    valuePlaceholder: "Value",
    resumeBtnIdle: "Verify & Promote to ANSWERED",
    resumeBtnBusy: "Recomputing...",
    resumeNeedOneError: "Provide at least one clinician-verified value to resume.",
    resumeInvalidNum: "Invalid numeric value for",

    // Parameters Table
    paramsTitle: "Extracted Parameters & Provenance",
    paramsHint: "Hover or click row to locate span · Click Edit for 0ms operator override",
    colParameter: "Parameter",
    colProvenance: "Provenance",
    colRawQuote: "Raw Quote",
    colNormalized: "Normalized",
    colOverride: "Override",
    btnEdit: "Edit",
    btnSave: "Apply 0ms override",
    btnCancel: "Cancel",
    editInvalidNumber: "Enter a valid number.",
    prov_extracted: "extracted",
    prov_default_zero_fill: "zero_fill",
    prov_operator_supplied: "operator_supplied",
    prov_missing: "missing",

    // Harness Trace
    traceTitle: "Harness Trace",
    traceRepair: "Repair",
    traceOperator: "+Operator",
    traceFreezeBlocked: "freeze-blocked",
    traceTurnInitial: "Initial Extraction",
    traceTurnRepair: "Targeted Repair",
    traceTurnOperator: "Operator Resume (0 LLM)",
    traceNormalized: "normalized",
    traceSpans: "spans",
    traceUnmentioned: "unmentioned",
    tracePartialFreezeBlocked: "Partial Freeze blocked",
    traceUnfroze: "unfroze",
    traceQuote: "quote",
    traceFeedbackSummary: "Repair feedback sent to model",

    // Live Mode
    liveResultBanner: "Live Extraction Result",
    liveEditNote: "Edit Note",
    liveRerun: "Re-run",
    liveRunning: "Running…",
    liveNoteTitle: "Live Patient Note",
    liveServerReady: "llama-server ready",
    liveServerOffline: "server offline",
    liveLitertReady: "LiteRT-LM ready",
    liveLitertMissing: "LiteRT-LM not installed",
    livePresetsLabel: "Synthetic OOD presets (1-click)",
    liveCalculatorLabel: "Calculator",
    liveOperatingPresetLabel: "Operating Preset",
    livePresetSafety: "Safety (M2, K=0)",
    livePresetCoverage: "Coverage (M3, K=2)",
    liveBackendLabel: "Local Backend",
    liveEndpointLabel: "Local Endpoint (loopback)",
    liveDeviceLabel: "Device",
    liveModelIdLabel: "Model Identifier",
    liveLitertPathLabel: "Local .litertlm Model Path",
    liveOfflineLlamaLead: "No local llama-server detected at",
    liveOfflineLlamaCmd: "Start one with",
    liveOfflineLlamaTail: "or inspect saved traces offline.",
    liveOfflineLitert: "Optional litert-lm extra is not installed. Run",
    liveOfflineLitertTail: "or switch to Replay Mode.",
    liveSwitchReplay: "Switch to Replay Mode →",
    liveNoteLabel: "Clinical Note (synthetic / de-identified)",
    liveCmdEnter: "Cmd+Enter to run",
    liveTextareaPlaceholder: "Paste a synthetic or de-identified clinical note...",
    liveAbstainLabel: "(route PARTIAL → ABSTAIN)",
    liveBackToSpans: "Back to Spans",
    liveRunBtn: "Run Verification",
    liveRunBusy: "Running Gates 1–3…",
    liveEmptyTitle: "Live Verification Ready",
    liveEmptyBody:
      "Select a calculator and synthetic note, then run Gates 1–3 locally. Results support instant 0ms operator overrides and interactive PARTIAL completion.",
    liveSuggestedLabel: "Suggested",
    liveAutoBadge: "Auto",
    liveSaveToReplay: "Save to Replay",
    liveSavedBadge: "Saved",
    liveHistoryTitle: "Session History",
    liveHistoryClear: "Clear",
    deleteCaseBtn: "Delete",
    calcPickerPlaceholder: "Search 20 calculators or domains...",
    calcPickerClose: "Close",
    domain_cardiology: "Cardiology",
    domain_nephrology: "Nephrology",
    domain_critical_care: "Critical Care",
    domain_hepatology: "Hepatology",
    domain_hematology: "Hematology",
  },
  uk: {
    modalTitle: "Підтвердження лікаря-оператора",
    modalSubtitle: "Дослідницький верифікаційний харнес HAI-DEF · Не є медвиробом",
    modalDisclaimerFallback:
      "НЕ ДЛЯ ДІАГНОСТИКИ / ЛИШЕ ДЛЯ ДОСЛІДЖЕНЬ (HAI-DEF): не призначено для прийняття клінічних рішень; результати може інтерпретувати лише кваліфікований лікар-оператор.",
    modalRule1Lead: "Результати призначені виключно для ",
    modalRule1Strong: "навчених лікарів-операторів і дослідників клінічного ШІ",
    modalRule1Tail: " для аудиту доказовості цитат, нормалізації одиниць і роботи гейтів.",
    modalRule2Strong: "Не є медичним виробом (SaMD):",
    modalRule2Tail: " заборонено використовувати неперевірені результати для автономної діагностики, тріажу чи лікування.",
    modalRule3Prefix: "Усі інтервали ",
    modalRule3Mid: " та ручні правки ",
    modalRule3Tail: " залишаються під відповідальністю лікаря-оператора.",
    modalCheckbox:
      "Я підтверджую, що є навченим лікарем-оператором або дослідником і розумію, що Paracelsus — недіагностичний аудиторський інструмент.",
    modalDismissHint: "Для входу в Evidence Workbench необхідне підтвердження.",
    modalConfirmBtn: "Підтвердити та увійти",

    modeReplay: "Реплей",
    modeLive: "Наживо",
    selectRunPlaceholder: "Обрати прогін",
    researchReplayBadge: "ЛИШЕ ДОСЛІДЖЕННЯ · РЕПЛЕЙ",
    researchLiveBadge: "ЛИШЕ ДОСЛІДЖЕННЯ · НАЖИВО",
    researchShortBadge: "ДОСЛІДЖЕННЯ",
    prevCase: "Попередній кейс (k)",
    nextCase: "Наступний кейс (j)",
    casesBtn: "Кейси",
    closeCases: "Закрити список кейсів",
    mobileTabNote: "Виписка",
    mobileTabResult: "Результат",

    filterAll: "Усі",
    filterErrors: "Помилки",
    filterRepaired: "Відновлені",
    filterWarnings: "Попередження",
    filterSearchPlaceholder: "Пошук ID кейса або шкали...",
    railLoading: "Завантаження кейсів…",
    railEmpty: "Немає кейсів за активними фільтрами.",
    loadingTrace: "Завантаження траси верифікації…",
    selectCasePrompt: "Оберіть кейс для перегляду.",
    apiErrorTitle: "Немає з'єднання з API Paracelsus UI",

    palettePlaceholder: "Перейти до прогону, ID кейса або калькулятора...",
    paletteEmpty: "Збігів серед прогонів, кейсів і калькуляторів не знайдено.",
    paletteGroupRuns: "Прогони",
    paletteGroupCases: "Кейси",
    paletteGroupCalcs: "Калькулятори",
    paletteAllCalcs: "Усі калькулятори (скинути фільтр)",
    paletteRegistered: "зареєстровано",

    noteTitle: "Вихідна клінічна виписка",
    legendExtracted: "вилучено",
    legendAbsent: "відсутнє",
    legendWarning: "попередження",
    legendViolation: "порушення",
    notePromptLabel: "Запит",
    noteRedactedBanner:
      "Локальний CSV MedCalc-Bench не знайдено — показано лише верифіковані дослівні цитати з траси.",
    noteFooterSpans: "вериф. спанів",
    noteFooterChars: "симв.",
    noteFooterTemporal: "часовий режим",

    outcomeAnswered: "ВІДПОВІДЬ",
    outcomePartial: "ЧАСТКОВО",
    outcomeAbstain: "ВІДМОВА",
    unmentionedSuffix: "не згадано",
    supersededPrefix: "замінено на →",
    resetReplay: "Скинути правки",
    provisionalLabel: "Попередньо",
    boundsLabel: "Межі",
    abstainFallbackMsg: "Гейти верифікації заблокували розрахунок; числову відповідь не видано.",

    resumeTitle: "Дозаповнити незгадані критерії",
    resumeBadge: "0 мс · 0 викликів LLM · Гейти 2–3",
    absentFalse: "Відсутній (Ні)",
    presentTrue: "Наявний (Так)",
    valuePlaceholder: "Значення",
    resumeBtnIdle: "Верифікувати й перерахувати",
    resumeBtnBusy: "Перерахунок...",
    resumeNeedOneError: "Вкажіть хоча б одне підтверджене лікарем значення.",
    resumeInvalidNum: "Некоректне число для",

    paramsTitle: "Вилучені параметри та походження",
    paramsHint: "Наведіть або клікніть рядок для підсвітки цитати · Змінити — перерахунок за 0 мс",
    colParameter: "Параметр",
    colProvenance: "Джерело",
    colRawQuote: "Дослівна цитата",
    colNormalized: "Нормалізовано",
    colOverride: "Правка",
    btnEdit: "Змін.",
    btnSave: "Застосувати (0 мс)",
    btnCancel: "Скасувати",
    editInvalidNumber: "Введіть коректне число.",
    prov_extracted: "вилучено",
    prov_default_zero_fill: "нуль-заповн.",
    prov_operator_supplied: "лікар-оператор",
    prov_missing: "відсутнє",

    traceTitle: "Траса верифікації",
    traceRepair: "Ремонт",
    traceOperator: "+Оператор",
    traceFreezeBlocked: "забл. заморозкою",
    traceTurnInitial: "Первинне вилучення",
    traceTurnRepair: "Точковий ремонт",
    traceTurnOperator: "Доповнення лікаря (0 LLM)",
    traceNormalized: "нормалізовано",
    traceSpans: "спанів",
    traceUnmentioned: "не згадано",
    tracePartialFreezeBlocked: "Partial Freeze заблокував",
    traceUnfroze: "розморожено",
    traceQuote: "цитата",
    traceFeedbackSummary: "Фідбек ремонту, надісланий моделі",

    liveResultBanner: "Результат живого запуску",
    liveEditNote: "Редагувати виписку",
    liveRerun: "Повторити",
    liveRunning: "Виконання…",
    liveNoteTitle: "Клінічна виписка (Наживо)",
    liveServerReady: "llama-server готовий",
    liveServerOffline: "сервер офлайн",
    liveLitertReady: "LiteRT-LM готовий",
    liveLitertMissing: "LiteRT-LM не встановлено",
    livePresetsLabel: "Синтетичні OOD-пресети (1 клік)",
    liveCalculatorLabel: "Калькулятор",
    liveOperatingPresetLabel: "Профіль роботи",
    livePresetSafety: "Безпека (M2, K=0)",
    livePresetCoverage: "Покриття (M3, K=2)",
    liveBackendLabel: "Локальний бекенд",
    liveEndpointLabel: "Локальний URL (loopback)",
    liveDeviceLabel: "Пристрій",
    liveModelIdLabel: "Ідентифікатор моделі",
    liveLitertPathLabel: "Шлях до .litertlm моделі",
    liveOfflineLlamaLead: "Локальний llama-server не знайдено на",
    liveOfflineLlamaCmd: "Запустіть його командою",
    liveOfflineLlamaTail: "або перегляньте збережені траси офлайн.",
    liveOfflineLitert: "Додатковий пакет litert-lm не встановлено. Виконайте",
    liveOfflineLitertTail: "або перейдіть у режим Реплей.",
    liveSwitchReplay: "Перейти в режим Реплей →",
    liveNoteLabel: "Клінічна виписка (синтетична / знеособлена)",
    liveCmdEnter: "Cmd+Enter для запуску",
    liveTextareaPlaceholder: "Вставте синтетичну або знеособлену клінічну виписку...",
    liveAbstainLabel: "(переводити PARTIAL → ABSTAIN)",
    liveBackToSpans: "До підсвітки спанів",
    liveRunBtn: "Запустити верифікацію",
    liveRunBusy: "Перевірка гейтів 1–3…",
    liveEmptyTitle: "Жива верифікація готова",
    liveEmptyBody:
      "Оберіть калькулятор і синтетичну виписку, після чого запустіть гейти 1–3 локально. Доступні миттєві правки за 0 мс та інтерактивне дозаповнення PARTIAL.",
    liveSuggestedLabel: "Рекомендовано",
    liveAutoBadge: "Авто",
    liveSaveToReplay: "Зберегти в Реплей",
    liveSavedBadge: "Збережено",
    liveHistoryTitle: "Історія сесії",
    liveHistoryClear: "Очистити",
    deleteCaseBtn: "Видалити",
    calcPickerPlaceholder: "Пошук серед 20 калькуляторів...",
    calcPickerClose: "Закрити",
    domain_cardiology: "Кардіологія",
    domain_nephrology: "Нефрологія",
    domain_critical_care: "Інтенсивна терапія",
    domain_hepatology: "Гепатологія",
    domain_hematology: "Гематологія",
  },
  ru: {
    modalTitle: "Подтверждение врача-оператора",
    modalSubtitle: "Исследовательский верификационный харнес HAI-DEF · Не медизделие",
    modalDisclaimerFallback:
      "НЕ ДЛЯ ДИАГНОСТИКИ / ТОЛЬКО ДЛЯ ИССЛЕДОВАНИЙ (HAI-DEF): не предназначено для принятия клинических решений; результаты может интерпретировать только обученный врач-оператор.",
    modalRule1Lead: "Результаты предназначены строго для ",
    modalRule1Strong: "обученных врачей-операторов и исследователей клинического ИИ",
    modalRule1Tail: " для аудита доказательности цитат, нормализации единиц и работы гейтов.",
    modalRule2Strong: "Не является медицинским изделием (SaMD):",
    modalRule2Tail: " запрещено использовать непроверенные результаты для автономной диагностики, триажа или лечения.",
    modalRule3Prefix: "Все интервалы ",
    modalRule3Mid: " и ручные правки ",
    modalRule3Tail: " остаются под ответственностью проверяющего врача.",
    modalCheckbox:
      "Я подтверждаю, что являюсь обученным врачом-оператором или исследователем и понимаю, что Paracelsus — недиагностический аудиторский инструмент.",
    modalDismissHint: "Для входа в Evidence Workbench необходимо подтверждение.",
    modalConfirmBtn: "Подтвердить и войти",

    modeReplay: "Реплей",
    modeLive: "Вживую",
    selectRunPlaceholder: "Выбрать прогон",
    researchReplayBadge: "ТОЛЬКО ИССЛЕДОВАНИЯ · РЕПЛЕЙ",
    researchLiveBadge: "ТОЛЬКО ИССЛЕДОВАНИЯ · ВЖИВУЮ",
    researchShortBadge: "ИССЛЕДОВАНИЯ",
    prevCase: "Предыдущий кейс (k)",
    nextCase: "Следующий кейс (j)",
    casesBtn: "Кейсы",
    closeCases: "Закрыть список кейсов",
    mobileTabNote: "Выписка",
    mobileTabResult: "Результат",

    filterAll: "Все",
    filterErrors: "Ошибки",
    filterRepaired: "Починённые",
    filterWarnings: "Предупреждения",
    filterSearchPlaceholder: "Поиск ID кейса или шкалы...",
    railLoading: "Загрузка кейсов…",
    railEmpty: "Нет кейсов по активным фильтрам.",
    loadingTrace: "Загрузка трассы верификации…",
    selectCasePrompt: "Выберите кейс для просмотра.",
    apiErrorTitle: "Нет соединения с API Paracelsus UI",

    palettePlaceholder: "Перейти к прогону, ID кейса или калькулятору...",
    paletteEmpty: "Совпадений среди прогонов, кейсов и калькуляторов не найдено.",
    paletteGroupRuns: "Прогоны",
    paletteGroupCases: "Кейсы",
    paletteGroupCalcs: "Калькуляторы",
    paletteAllCalcs: "Все калькуляторы (сбросить фильтр)",
    paletteRegistered: "зарегистрировано",

    noteTitle: "Исходная клиническая выписка",
    legendExtracted: "извлечено",
    legendAbsent: "отсутствует",
    legendWarning: "предупреждение",
    legendViolation: "нарушение",
    notePromptLabel: "Запрос",
    noteRedactedBanner:
      "Локальный CSV MedCalc-Bench не найден — показаны только верифицированные дословные цитаты из трассы.",
    noteFooterSpans: "вериф. спанов",
    noteFooterChars: "симв.",
    noteFooterTemporal: "временной режим",

    outcomeAnswered: "ОТВЕТ",
    outcomePartial: "ЧАСТИЧНО",
    outcomeAbstain: "ОТКАЗ",
    unmentionedSuffix: "не упомянуто",
    supersededPrefix: "заменён на →",
    resetReplay: "Сбросить правки",
    provisionalLabel: "Предварительно",
    boundsLabel: "Границы",
    abstainFallbackMsg: "Гейты верификации заблокировали расчёт; числовой ответ не выдан.",

    resumeTitle: "Дозаполнить неупомянутые критерии",
    resumeBadge: "0 мс · 0 вызовов LLM · Гейты 2–3",
    absentFalse: "Отсутствует (Нет)",
    presentTrue: "Присутствует (Да)",
    valuePlaceholder: "Значение",
    resumeBtnIdle: "Верифицировать и пересчитать",
    resumeBtnBusy: "Пересчёт...",
    resumeNeedOneError: "Укажите хотя бы одно подтверждённое врачом значение.",
    resumeInvalidNum: "Некорректное число для",

    paramsTitle: "Извлечённые параметры и происхождение",
    paramsHint: "Наведите или кликните строку для подсветки цитаты · Правка — пересчёт за 0 мс",
    colParameter: "Параметр",
    colProvenance: "Источник",
    colRawQuote: "Дословная цитата",
    colNormalized: "Нормализовано",
    colOverride: "Правка",
    btnEdit: "Изм.",
    btnSave: "Применить (0 мс)",
    btnCancel: "Отмена",
    editInvalidNumber: "Введите корректное число.",
    prov_extracted: "извлечено",
    prov_default_zero_fill: "ноль-заполн.",
    prov_operator_supplied: "врач-оператор",
    prov_missing: "отсутствует",

    traceTitle: "Трасса верификации",
    traceRepair: "Ремонт",
    traceOperator: "+Оператор",
    traceFreezeBlocked: "забл. заморозкой",
    traceTurnInitial: "Первичное извлечение",
    traceTurnRepair: "Точечный ремонт",
    traceTurnOperator: "Дополнение врача (0 LLM)",
    traceNormalized: "нормализовано",
    traceSpans: "спанов",
    traceUnmentioned: "не упомянуто",
    tracePartialFreezeBlocked: "Partial Freeze заблокировал",
    traceUnfroze: "разморожено",
    traceQuote: "цитата",
    traceFeedbackSummary: "Фидбек ремонта, отправленный модели",

    liveResultBanner: "Результат живого запуска",
    liveEditNote: "Редактировать выписку",
    liveRerun: "Повторить",
    liveRunning: "Выполнение…",
    liveNoteTitle: "Клиническая выписка (Вживую)",
    liveServerReady: "llama-server готов",
    liveServerOffline: "сервер офлайн",
    liveLitertReady: "LiteRT-LM готов",
    liveLitertMissing: "LiteRT-LM не установлен",
    livePresetsLabel: "Синтетические OOD-пресеты (1 клик)",
    liveCalculatorLabel: "Калькулятор",
    liveOperatingPresetLabel: "Профиль работы",
    livePresetSafety: "Безопасность (M2, K=0)",
    livePresetCoverage: "Покрытие (M3, K=2)",
    liveBackendLabel: "Локальный бэкенд",
    liveEndpointLabel: "Локальный URL (loopback)",
    liveDeviceLabel: "Устройство",
    liveModelIdLabel: "Идентификатор модели",
    liveLitertPathLabel: "Путь к .litertlm модели",
    liveOfflineLlamaLead: "Локальный llama-server не найден на",
    liveOfflineLlamaCmd: "Запустите его командой",
    liveOfflineLlamaTail: "или откройте сохранённые трассы офлайн.",
    liveOfflineLitert: "Дополнительный пакет litert-lm не установлен. Выполните",
    liveOfflineLitertTail: "или переключитесь в режим Реплей.",
    liveSwitchReplay: "Перейти в режим Реплей →",
    liveNoteLabel: "Клиническая выписка (синтетическая / обезличенная)",
    liveCmdEnter: "Cmd+Enter для запуска",
    liveTextareaPlaceholder: "Вставьте синтетическую или обезличенную клиническую выписку...",
    liveAbstainLabel: "(переводить PARTIAL → ABSTAIN)",
    liveBackToSpans: "К подсветке спанов",
    liveRunBtn: "Запустить верификацию",
    liveRunBusy: "Проверка гейтов 1–3…",
    liveEmptyTitle: "Живая верификация готова",
    liveEmptyBody:
      "Выберите калькулятор и синтетическую выписку, затем запустите гейты 1–3 локально. Доступны мгновенные правки за 0 мс и интерактивное дозаполнение PARTIAL.",
    liveSuggestedLabel: "Подходящие",
    liveAutoBadge: "Авто",
    liveSaveToReplay: "Сохранить в Реплей",
    liveSavedBadge: "Сохранено",
    liveHistoryTitle: "История сессии",
    liveHistoryClear: "Очистить",
    deleteCaseBtn: "Удалить",
    calcPickerPlaceholder: "Поиск среди 20 калькуляторов...",
    calcPickerClose: "Закрыть",
    domain_cardiology: "Кардиология",
    domain_nephrology: "Нефрология",
    domain_critical_care: "Интенсивная терапия",
    domain_hepatology: "Гепатология",
    domain_hematology: "Гематология",
  },
} as const;

export type TranslationKey = keyof typeof TRANSLATIONS.en;

interface I18nContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  t: (key: TranslationKey) => string;
  calcName: (slug: string, fallback?: string) => string;
}

const I18nContext = createContext<I18nContextValue | null>(null);

function readInitialLocale(): Locale {
  try {
    const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved === "en" || saved === "uk" || saved === "ru") {
      return saved;
    }
  } catch {
    // ignore storage errors
  }
  return "en";
}

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(readInitialLocale);

  useEffect(() => {
    document.documentElement.lang = locale;
    try {
      window.localStorage.setItem(LOCALE_STORAGE_KEY, locale);
    } catch {
      // ignore storage errors
    }
  }, [locale]);

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
  }, []);

  const t = useCallback(
    (key: TranslationKey): string => TRANSLATIONS[locale][key] ?? TRANSLATIONS.en[key],
    [locale]
  );

  const calcName = useCallback(
    (slug: string, fallback?: string): string =>
      CALCULATOR_NAMES[slug]?.[locale] ?? fallback ?? slug,
    [locale]
  );

  const value = useMemo<I18nContextValue>(
    () => ({ locale, setLocale, t, calcName }),
    [locale, setLocale, t, calcName]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error("useI18n must be used within I18nProvider");
  }
  return ctx;
}
