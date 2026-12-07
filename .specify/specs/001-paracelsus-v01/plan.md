# Paracelsus (`paracelsus-harness`) v0.1 — Пофазный план реализации (`plan.md`)

- **Официальный нейминг:** бренд/UI — `Paracelsus` | PyPI/GitHub — `paracelsus-harness` | Python — `paracelsus_harness` | CLI — `paracelsus`
- **Базовый SDD-источник:** `spec.md` + `clinical_specs.md`
- **Интеграция со Spec Kit:** проект инициализируется командой `specify init . --integration agy`, после чего файлы `spec.md`, `clinical_specs.md`, `plan.md` и `tasks.md` размещаются в спецификационном контуре репозитория как единственный источник истины для реализации Фаз `0 → 3`.

---

## 1. Целевая файловая архитектура репозитория v0.1

```text
paracelsus-harness/
├── LICENSE                         # Apache-2.0
├── README.md                       # HAI-DEF дисклеймер, матрица профилей железа, финальные таблицы M0..M3
├── SECURITY.md                     # Запрет PHI в Colab + честная модель угроз недоверенного Patient Note
├── ROADMAP.md                      # v0.2: Synthea RO Text-to-SQL; побочное: KrokFlow; будущее: Android edge
├── pyproject.toml                  # Python >=3.11, pydantic>=2.7, httpx, typer/click, pytest, ruff, mypy
├── specs/                          # Языконезависимые декларативные данные (0 исполняемого DSL!)
│   ├── units.json                  # (analyte_id, unit_from, unit_to), scale/offset, алиасы единиц
│   ├── physiology_bounds.json      # hard_impossible_bounds vs critical_clinical_flags (adult/pediatric/all_ages)
│   └── conformance_tests.json      # >=60 золотых тест-векторов для Python и будущих Kotlin/Rust портов
├── paracelsus_harness/             # Чистое ядро (0 зависимостей от Google Colab / SSH)
│   ├── __init__.py                 # Версии ядра, калькуляторов, гейтов и промптов для ProvenanceMeta
│   ├── models.py                   # Pydantic v2: 3 типа полей, CriterionStatus, GuardResult, TurnTrace, EvalMetrics
│   ├── schemas.py                  # GBNF JSON Schema (без field_kind; extraction_notes -> params -> z_model_calculated_answer)
│   ├── prompts.py                  # Побайтово детерминированные системные промпты и компактный дифф Repair
│   ├── adapters/
│   │   ├── base.py                 # Protocol ModelAdapter
│   │   ├── openai_compat.py        # llama-server / Ollama / vLLM (enable_thinking=False, cache_prompt=True)
│   │   └── replay.py               # Офлайн ReplayAdapter для регрессионных тестов и пересчёта M2 из M1
│   ├── calculators/                # 12 чистых типизированных версионированных Python-функций Tier-1
│   │   ├── registry.py             # Маппинг Calculator ID <-> версионированный slug + FieldPolicy каждой шкалы
│   │   ├── formula_scales.py       # ID=2, 3, 6, 7, 23, 39, 60
│   │   └── score_scales.py         # ID=4, 8, 16, 18, 45
│   ├── guards/
│   │   ├── grounding.py            # Гейт №1: normalize_for_grounding, Python-оффсеты, temporal_mode, allow_family_history
│   │   ├── units.py                # Гейт №2: (analyte_id, unit_from, unit_to), compound ft/in, BUN vs Urea
│   │   └── physiology.py           # Гейт №3: двухконтурные границы + population_warning (age < 18)
│   ├── eval/
│   │   ├── dataset.py              # Загрузчик dev (train_data.csv, 36 строк) и prompt-blind holdout (test_data.csv, 240 строк)
│   │   ├── grader.py               # Грейдер LL == UL vs LL < UL (игнорирует битый Output Type)
│   │   └── metrics.py              # Склеенный расчёт M0..M3, 95% Wilson CI, Repair Recovery & Regression Count
│   ├── engine.py                   # Цикл Infer -> Verify -> Targeted Repair (K=2) -> ABSTAIN + JSONL Provenance
│   └── cli.py                      # paracelsus run | eval | doctor
├── runners/
│   └── colab_l4.py                 # Изолированный resumable раннер для Colab L4 (синк каждые 25 кейсов + trap EXIT)
└── tests/                          # 100+ офлайн-тестов на VPS (0 GPU): parity 240/240, prefix stability, prompt injection
```

---

## 2. Предусловия и политика безопасности до запуска GPU (Gate Pre-2)
1. **Юридический контур `HAI-DEF`:** до старта Фазы 2 принять условия лицензии `Health AI Developer Foundations` на официальных карточках `google/medgemma-2-*` на Hugging Face и подготовить `HF_TOKEN` (несмотря на технический `gated=False` у GGUF-зеркал `unsloth`/`ggml-org`, соблюдение `HAI-DEF` обязательно).
2. **Контур `Zero-PHI` и честная модель угроз (`SECURITY.md`):** жёсткий запрет на передачу любых реальных историй болезни или персональных медицинских данных (`PHI`) в Google Colab (обрабатываются только открытые деидентифицированные датасеты). Модель угроз фиксирует честно: харнесс исключает произвольный `code-exec` и подделку арифметики поверх извлечённых чисел, но не защищает от атак умолчания (`not_mentioned`) и правдоподобных сфабрикованных клинических фактов внутри недоверенного `Patient Note`.
3. **Разделение `dev` vs `prompt-blind holdout`:** любые итерации промптов, формулировок `extraction_notes`, темпорального фильтра и шаблонов `Targeted Repair` проводятся **исключительно на малом `dev`-срезе из `train_data.csv` (`36` кейсов = `3 × 12`)**. Срез `240` кейсов `test_data.csv` заморожен по SHA-256 как **`prompt-blind holdout`** (нулевая экспозиция текстов `Patient Note` и промптов до Фазы 3; структурированные `Relevant Entities` использовались офлайн строго для `spec_parity` формул и проверки границ `physiology_bounds.json`).

---

## 3. Пофазный маршрут реализации и измеримые критерии приёмки

### Фаза 0 — Инициализация SDD, контракты данных и фиксация датасета (VPS, `0 GPU`)
- **Содержание работ:**
  1. Инициализация репозитория через `specify init . --integration agy`, настройка `pyproject.toml`, `LICENSE` (`Apache-2.0`), `SECURITY.md` (запрет PHI в Colab) и `README.md` с `HAI-DEF` дисклеймером.
  2. Реализация `paracelsus_harness/models.py` (3 типа полей с 4-значным `CriterionStatus`, `VerifiedEvidenceSpan`, `GuardResult`, `ProvenanceMeta`, `TurnTrace`, `EngineOutput`, `EvalMetrics` с `95% Wilson CI` и `repair_regression_count`) и генератора GBNF JSON Schema `paracelsus_harness/schemas.py`.
  3. Фиксация манифестов `nsk7153/MedCalc-Bench-Verified` (SHA `58fc3de568bfc53a68f32327e58f60dc6eaa17f8`): выделение `dev`-среза (`36` строк из `train_data.csv`) и контрольного хеша `holdout`-среза (`240` строк из `test_data.csv`), реализация `grader.py` (`LL == UL` vs `LL < UL`) и функции Уилсона `wilson_ci95`.
- **Измеримый гейт приёмки (Gate 0):**
  - `mypy --strict paracelsus_harness` и `ruff check .` — `0` ошибок;
  - JSON Schema не выводит служебный `field_kind`, для `mode="run"` физически не содержит `z_model_calculated_answer`, а для `mode="eval"` ставит `extraction_notes` первым и `z_model_calculated_answer` гарантированно последним (даже при алфавитной сортировке ключей);
  - Unit-тесты грейдера корректно принимают `1.5` и `4.5` на `ID=8` (`Output Type = integer` игнорируется) и `2, 3, 4` на `ID=16`.

### Фаза 1 — Клинические справочники, 12 калькуляторов, 3 гейта и движок (VPS, `0 GPU`)
- **Содержание работ:**
  1. Создание `specs/units.json`, `specs/physiology_bounds.json` и `specs/conformance_tests.json` (`>= 60` векторов) строго по таблицам `clinical_specs.md`.
  2. Реализация всех 12 типизированных калькуляторов (`formula_scales.py`, `score_scales.py`, `registry.py`) и автономного теста паритета `tests/test_spec_parity.py` по словарям `Relevant Entities` из `test_data.csv` (без чтения `Patient Note`).
  3. Реализация `Grounding Guard` (нормализация `5'10"` и `µ`/`μ`/`mc`/`u`, чек `unit_not_in_quote`, `unit="ft_in"` при `value=None`, расчёт `start_offset`/`end_offset` в Python, упрощённый `temporal_mode`, per-field `allow_family_history`, `CriterionStatus` + `missing_criterion_policy`), `Analyte Unit Guard` (привязка `urea` к `bun`) и `Two-Tier Physiology Guard` (`calcium min_hard = 4.0 mg/dL`, `population_warning` для `age < 18`).
  4. Реализация `engine.py` (`Infer → Verify → Targeted Repair K=2 → ABSTAIN` + запись `ProvenanceMeta` в каждую строку JSONL), адаптеров `OpenAICompatibleAdapter` / `ReplayAdapter` и CLI `paracelsus run | eval | doctor`.
  5. Написание `100+` офлайн-тестов, включая `test_prefix_stability` и `tests/test_prompt_injection.py` (проверка детерминированных инвариантов гейтов и калькуляторов на враждебных строках в рамках модели угроз `SECURITY.md`).
- **Измеримый гейт приёмки (Gate 1 — блокирующий перед любым запуском GPU):**
  - **`100.0% spec_parity` (`240/240` совпадений с `Ground Truth Answer` и `[LL, UL]`)** на всех 12 шкалах Tier-1;
  - `pytest` зелёный на `>= 100` офлайн-тестах (включая `>= 60` conformance-векторов, `test_prefix_stability` на 100 вызовах и `test_prompt_injection`);
  - Ни один из реальных экстремальных кейсов датасета (`Cr = 10.48 / 11.3 mg/dL`, `Ca = 23.3 mg/dL`, `Na = 172 mEq/L`, `weight = 8.4 kg`, `height = 74 cm`, `age = 17 yr`) не блокируется `hard_impossible_bounds` в режиме `benchmark_zero_fill`.

### Фаза 2 — Smoke-верификация на Colab `L4` и калибровка на `dev`-срезе (~15–25 мин GPU)
- **Содержание работ:**
  1. Написание изолированного раннера `runners/colab_l4.py`: загрузка `unsloth/*-UD-Q4_K_XL.gguf` по строго прибитым commit SHA (`medgemma-2-E4B`: `2b6419abdd5464520b48c3e62415c9f18e5dd2c2`, `medgemma-2-26B-A4B`: `355d36e82e0e1758b3c956f283d9352ea75d6d15`, `gemma-4-E4B`: `bfc15c382204943c3a8fff0c750b94ae2364d7a3`, `gemma-4-26B-A4B`: `c099eb48e663fd284577b04978a94ffccb261841`) с `HF_HUB_ENABLE_HF_TRANSFER=1` (без `drivemount` и без `mmproj-*.gguf`), гарантированный `trap 'colab stop -s "$SESSION_ID"' EXIT INT TERM`.
  2. Поднятие `llama-server` с параметрами `-c 8192 -ctk q8_0 -ctv q8_0 --parallel 1 --reasoning-budget 0` и отправка запросов с `chat_template_kwargs={"enable_thinking": false}` и `cache_prompt=true`.
  3. Прогон **строго на `dev`-срезе из `train_data.csv`** (`12` кейсов для замера `E4B` vs `26B-A4B` + проверка упрощённого `temporal_mode` на всех `36` `dev`-кейсах; `prompt-blind holdout` `test_data.csv` не открывается!), живой тест `Targeted Repair (Turn 1..2)` и сравнение `decode_tok_s` с `maxLength` в GBNF и без него.
- **Измеримый гейт приёмки (Gate 2):**
  - `0` вхождений `<|channel>thought` в сырых ответах, `100%` валидный GBNF JSON и явный `assert` порядка ключей (`extraction_notes` → `parameters` → `z_model_calculated_answer`) в сыром ответе;
  - Подтверждённый KV-хит `cache_prompt`: на втором подряд кейсе одной шкалы `cached_tokens > 0` и `prefill_ms` снижается минимум в `2×`;
  - Зафиксированы `peak_vram_mb` (`< 22 GB` на `L4` для `26B-A4B`) и `decode_tok_s` (`maxLength` в GBNF vs промпт-лимит); проверено отсутствие ложных срабатываний `temporal_mode` на `36` `dev`-кейсах.

### Фаза 3 — Resumable Holdout-абляция `M0..M3` на Colab `L4` (~2–3 ч GPU)
- **Содержание работ:**
  1. Однократный чистовой прогон `prompt-blind holdout`-среза (`240` кейсов `test_data.csv`, `temperature=0.0`) по 4 моделям `unsloth` `UD-Q4_K_XL` с прибитыми commit SHA:
     - `unsloth/gemma-4-E4B-it-GGUF` (`bfc15c38...`, `4.77 GB`) vs `unsloth/medgemma-2-E4B-it-GGUF` (`2b6419ab...`, `4.77 GB`);
     - `unsloth/gemma-4-26B-A4B-it-GGUF` (`c099eb48...`, `15.84 GB`) vs `unsloth/medgemma-2-26B-A4B-it-GGUF` (`355d36e8...`, `15.84 GB`).
  2. Склеенное выполнение для каждой модели: прогон `M1` (`240` кейсов) → мгновенный локальный пересчёт `M2` (`0 ms` GPU) → догон `M3` (`Targeted Repair K=2`) только на красных кейсах `M2` → отдельный прогон `M0` (`240` кейсов с форматом `Answer: <number>`, fallback-парсером финальной строки и метрикой `m0_unparsed_pct`).
  3. Отказоустойчивость: построчный `flush` + `fsync` в append-only JSONL с полным `ProvenanceMeta`, флаг `--resume` (пропуск уже записанных `(model_id, mode, case_id)`), **автоматическая синхронизация JSONL-чекпоинта на VPS каждые `25` кейсов**, автогашение GPU-сессии по завершении.
  4. Сборка воспроизводимого отчёта `EvalMetrics` в `README.md` и оформление `ROADMAP.md`.
- **Измеримый гейт приёмки (Gate 3 — релиз v0.1):**
  - В JSONL-логах присутствуют все `4 модели × 240 кейсов` без пропусков и дублей, каждая запись валидируется схемой `EngineOutput` (`research_only: true`);
  - Сгенерирована итоговая таблица `M0..M3` с `Overall Accuracy (95% Wilson CI)`, `Coverage`, `Accuracy-on-Answered`, `False-Answer Rate (95% Wilson CI)`, `Repair Recovery Rate`, `Repair Regression Count`, `p50/p95 latency`;
  - Доказано снижение `False-Answer Rate` на переходе `M0/M1 → M2/M3` и задокументирован честный вывод по гипотезе `Gemma 4` vs `MedGemma 2`.
