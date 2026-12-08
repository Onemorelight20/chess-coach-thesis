# Метод підбору тренувальних задач на основі інтерпретації прогнозу шахового рейтингу

Explainable ML-метод, що оцінює рейтинг Elo шахіста за його партіями (без доступу
до реального рейтингу), інтерпретує цей прогноз і за відхиленням внесків ознак від
типових для гравців того самого рівня визначає напрями тренування — виключно на
основі аналізу рушієм Stockfish, без нейромереж (Maia тощо) чи сторонніх моделей
людської гри.

**Онлайн-версія.** Застосунок розгорнуто на Hugging Face Spaces, він доступний за
адресою https://bohdanboretskyi-chess-coach.hf.space/

```
PGN → Stockfish (MultiPV) → вектор із 29 ознак → XGBoost (Elo) → SHAP, нормований
за рівнем гравця → 3 напрями тренування → Streamlit (задачі Lichess)
```

## Зміст
- [Конвеєр](#конвеєр)
- [Структура репозиторію](#структура-репозиторію)
- [Дані](#дані)
- [Ознаки (29)](#ознаки-29)
- [Моделі та метрики](#моделі-та-метрики)
- [Відтворення результатів](#відтворення-результатів)
- [Ключові наукові знахідки](#ключові-наукові-знахідки)
- [Зовнішня валідація: Chess.com](#зовнішня-валідація-chesscom)
- [Відомі обмеження](#відомі-обмеження)
- [Встановлення та запуск](#встановлення-та-запуск)

## Конвеєр

1. **Збір даних** (`src/data_layer/collector.py`) — стратифікована по рейтингу
   вибірка партій з Lichess Open Database, окремо на кожен пул часового
   контролю (bullet/blitz/rapid/classical), оскільки Elo і ACPL не порівнювані
   між пулами.
2. **Аналіз рушієм** (`src/engine/analyzer.py`) — Stockfish з MultiPV=5 оцінює
   кожну позицію партії: втрату центіпішаків відносно найкращого ходу, ранг
   зіграного ходу серед кандидатів рушія, критичність позиції.
3. **Вилучення ознак** (`src/features/extractor.py`) — 29 ознак на партію:
   точність по фазах, ситуативна точність, win-probability-зважена точність,
   тактико-позиційні сигнали, керування часом, engine-agreement.
4. **Агрегація** (`src/features/aggregate.py`) — усереднення вектора ознак по N
   партіях гравця (single game — зашумлений зріз навички, див.
   [aggregation curve](#ключові-наукові-знахідки)). Модель навчається на
   **змішаному наборі** (`src/ml/mixed_training.py`): усі одиничні партії плюс по
   дві випадкові серії з N ∈ {2, 3, 5, 8} партій на гравця (ціль — середній рейтинг
   серії), тож усереднений вектор будь-якої довжини 1..8 на інференсі є для моделі
   «своїм» входом (знахідка 12).
5. **ML-прогноз** (`src/ml/model.py`) — окрема модель XGBoost на кожен пул
   передбачає Elo з агрегованого вектора.
6. **XAI** (SHAP, `src/ml/model.py`) — розкладає прогноз на внески ознак, після
   чого визначає напрями тренування. Це **не** сирий `argmin`: внески спершу
   нормуються на їхнє типове значення для гравців того самого прогнозованого
   рівня (`build_shap_reference.py`), а кандидатами є лише ознаки, яким
   відповідає тренувальна тема (17 із 29) **і** для яких модель пов'язує ознаку з
   прогнозом у педагогічному напрямі (критерій знака, `candidate_signs.sign_test`,
   рахується окремо для кожного пулу при побудові довідника: 11 кандидатів у
   blitz, 10 у rapid, 9 у bullet, 12 у classical; список лежить у
   `shap_reference_<pool>.pkl`). Повертається шортліст із k = 3 напрямів і відрив
   між першим і другим (`weakest_margin`) як індикатор надійності.
   Обґрунтування трьох поправок і виміряна ціна — знахідка 4 нижче.
7. **Рекомендація** (`src/ml/recommender.py::get_plan`) — по задачі Lichess на
   кожен напрям, з рейтингом, близьким до прогнозованого Elo; повторювані теми
   схлопуються, бо кілька ознак можуть вести на ту саму тему.
8. **Інтерфейс** (`app.py`) — Streamlit: завантаження PGN або пошук партій за
   ніком (Lichess/Chess.com), вибір партій, аналіз, візуалізація SHAP,
   рекомендація.

## Структура репозиторію

```
app.py                        Streamlit-застосунок
requirements.txt
data/                          Датасети ознак (parquet) + індекс пазлів
  dataset_{pool}_2k.parquet    Основні стратифіковані датасети (400-2800 Elo)
  legacy/                      Старі, зміщені по активності датасети (для порівняння калібрування)
  crossplatform/               Chess.com-семпли трьох пулів для зовнішньої валідації
                               (discovery.json + parquet + списки seed-акаунтів)
  puzzles.parquet              Локальний індекс пазлів Lichess (для точного підбору за рейтингом)
src/
  data_layer/
    collector.py               Збір датасету (стратифікований, резюмований)
    collect_crossplatform.py    Збір Chess.com-семплу через публічний API (без bulk-дампу)
    seed_by_rating.py           Цільовий відбір seed-акаунтів у порожні рейтинг-біни
    pool_population.py          Розподіл рейтингів тих, хто взагалі грає даний пул
    fetch_games.py              Фетчинг партій з Lichess/Chess.com за ніком
    fetch_puzzles.py            Завантаження бази пазлів Lichess
    ingestion.py                Валідація PGN
  engine/analyzer.py            Обгортка Stockfish (MultiPV аналіз)
  features/
    extractor.py                 29 ознак + FEATURE_ORIENTATION + DISPLAY_NAMES
    aggregate.py                  Агрегація N партій в один вектор
  ml/
    train.py                      Тренування XGBoost-моделі на пул (змішаний набір)
    mixed_training.py             Змішаний навчальний набір: одиничні партії + серії N∈{2,3,5,8}
    model.py                      Завантаження моделі + SHAP-прогноз
    recommender.py                 напрями тренування → теми пазлів Lichess
    evaluate.py                    Основний евалюаційний харнес (Розділ "Експерименти")
    calibration.py                  Каліброваційне дослідження (стара vs стратиф. вибірка)
    aggregation_methods.py          Порівняння стратегій агрегації (mean/median/...)
    aggregation_curve.py            R²/MAE як функція N ігор на гравця
    learning_curve.py               R²/MAE як функція кількості гравців
    validate_xai.py                 Валідність і надійність детектора (--rule raw|trainable|standardised)
    validate_oof.py                 Те саме без витоку: GroupKFold(5) за гравцями
    oof_reversed_share.py           Частка зворотних порад до/після критерію знака без витоку
    improve_rule.py                 П'ять спроб підняти надійність + стеля еталона
    reliability_vs_n_oof.py         κ проти кількості партій на наборі з 16 партій
    feature_reproducibility.py      Відтворюваність самих ознак і що лишається без рівня гри
    build_shap_reference.py         Довідник внесків за рейтинговими діапазонами (для інференсу)
    detector_order.py               Тест-ретест: агрегування перед SHAP vs модальне голосування
    xai_deep.py                     Поглиблений аналіз SHAP (профілі по рейтингу, залежності)
    synthetic_validation.py         Контрольований експеримент: штучно внесена слабкість
    synthetic_aggregate.py          Та сама ін'єкція: пооб'єктна vs агрегована атрибуція
    synthetic_specificity.py        Чи локальне погіршення: матриця «внесено × зсунулося»
    external_validation.py          Зовнішня валідація: held-out Lichess vs Chess.com + рекалібрування
    production_bias.py              Поза-фолдове зміщення поточної продакшн-моделі за діапазонами Elo
    eval_clip_stats.py              Обґрунтування клипу оцінки ±1000 cp (частка позицій понад 2000 cp)
    models/                        Треновані моделі (xgboost_elo_<pool>.json + метрики)
      chesscom_recalibration_<pool>.pkl  Калібрувальна функція Lichess-scale -> Chess.com-scale
      shap_reference_<pool>.pkl          Середнє й σ внеску кожної ознаки за 8 діапазонами рейтингу
    plotstyle.py                    Єдиний стиль усіх фігур
scripts/collect_2k.sh           Резюмований запуск збору всіх 4 пулів
tests/test_features.py          Швидкі unit-тести (без Stockfish, <1с)
results/                         Усі таблиці (.csv/.json) і фігури (.png), що цитуються нижче
```

## Дані

Партії — з публічного дампу Lichess (`lichess_db_standard_rated_2026-01.pgn`).
Наївний збір (найактивніші гравці) дає вибірку, зміщену до середнього рейтингу:
у старому датасеті (`data/legacy/`) лише **1.4%** партій належали гравцям з
рейтингом <900. Це напряму спричиняло помилкове передбачення: гравець з
реальним рейтингом ~700 отримував прогноз ~1600 (докладніше —
[Каліброваційна знахідка](#ключові-наукові-знахідки)).

Виправлення — стратифікований збір (`collector.py --stratified`): гравці
вибираються рівномірно по бінах рейтингу 200 Elo в діапазоні **400–2800**, а не
за активністю. Основні датасети (`scripts/collect_2k.sh`, ~2000
гравців/пул, до 8 партій/гравця):

| пул | рядків | гравців | діапазон Elo |
|---|---|---|---|
| bullet | 16 413 | 2056 | 400–3016 |
| blitz | 17 234 | 2160 | 400–2806 |
| rapid | 15 949 | 1998 | 400–2932 |
| classical | 10 112 | 1270 | 531–2795 |

Збір **резюмований**: `src/data_layer/collector.py` пише чекпойнт кожні 200
партій (`<output>.parquet.partial`); перерваний запуск `bash
scripts/collect_2k.sh` продовжується з чекпойнта, а не з нуля.

## Ознаки (29)

`src/features/extractor.py::FEATURE_NAMES`, три групи:

1. **Базові (21)** — точність (ACPL, inaccuracy/mistake/blunder rate), точність
   по фазах (opening/middlegame/endgame), ситуативна точність
   (conversion/defense ACPL), стиль (engine-match rate, capture/check rate),
   тактико-позиційні сигнали (hanging pieces, king danger, mobility, center
   control, material volatility, pins), керування часом (think-time
   consistency/avg/time-pressure).
2. **Win-probability (3, `wp_*`)** — втрата ймовірності виграшу за хід
   (логістична модель Лічесс/Maia **застосована до оцінки Stockfish** — формула,
   не нейромережа), частка "блондерів" за критерієм ≥10% втрати ймовірності,
   консистентність втрат (`cpl_std`).
3. **Engine agreement (5, MultiPV)** — частка ходів, що збігаються з
   найкращим/топ-3 ходом рушія (`top1_agree`, `top3_agree`), середній ранг
   зіграного ходу (`avg_move_rank`), точність і збіг з найкращим ходом саме в
   "критичних" позиціях, де є єдиний явно найкращий хід (`acpl_critical`,
   `critical_agree`).

Кожна ознака має записану **орієнтацію** (`FEATURE_ORIENTATION`: чи "більше" —
це "гірше" чи "краще"), що критично для коректного визначення слабкості на
основі сирих значень ознак (див. [нижче](#ключові-наукові-знахідки)).

## Моделі та метрики

Player-grouped 5-fold CV (гравець ніколи не потрапляє одночасно в train і
test), XGBoost (`n_estimators=300, max_depth=5, learning_rate=0.05`), окрема
модель на пул (`results/pool_summary.csv`, `src/ml/models/*_metrics.json`):

| пул | MAE (Elo) | RMSE | R² |
|---|---|---|---|
| bullet | 278.5 | 357.2 | 0.694 |
| **blitz** | **277.3** | **355.9** | **0.718** |
| rapid | 267.5 | 345.2 | 0.689 |
| classical | 210.6 | 269.1 | 0.571 |

Таблиця вище — модель на одиничних партіях (порівняння алгоритмів, табл. 3.3/3.6). Розгорнута
модель навчається на змішаному наборі (`train.py` → `mixed_training.py`); її позаблокова
точність за довжиною серії (`*_metrics.json`, поле `by_n_games`; ціль серії — середній рейтинг її партій):

| пул | MAE, N=1 | R², N=1 | MAE, N=8 | R², N=8 |
|---|---|---|---|---|
| bullet | 280.1 | 0.690 | 181.1 | 0.870 |
| blitz | 278.8 | 0.714 | 166.3 | 0.897 |
| rapid | 269.0 | 0.684 | 163.8 | 0.877 |
| classical | 212.2 | 0.565 | 135.4 | 0.813 |

Порівняно з baseline-моделлю, що завжди передбачає середній Elo вибірки: MAE
583.8, R² ≈ 0 (`results/model_comparison.csv`).

## Відтворення результатів

Кожен артефакт у `results/` відтворюється однією командою (запускати з
активованим `.venv`):

| Команда | Артефакти |
|---|---|
| `python -m src.ml.evaluate data/dataset_blitz_2k.parquet --outdir results` | `feature_signal.csv`, `leakage_comparison.csv`, `model_comparison.csv` + `fig_model_comparison.png`, `vif.csv` + `fig_corr.png`, `ablation.csv`, `ablation_additive.csv` + `fig_feature_groups.png`, `aggregation_curve.csv` + `fig_aggregation.png`, `feature_importance.csv` + `fig_shap_global.png`, `fig_dataset_distribution.png`, `summary.json` |
| `python -m src.ml.evaluate --pools data/dataset_bullet_2k.parquet,data/dataset_blitz_2k.parquet,data/dataset_rapid_2k.parquet,data/dataset_classical_2k.parquet --outdir results` | `pool_summary.csv` + `fig_pool_summary.png` |
| `python -m src.ml.calibration --outdir results` | **Архівний рядок, не виконується.** Вхідний `data/legacy/dataset_blitz_1600p.parquet` втрачено безповоротно (старий екстрактор мав лише 21 спільну ознаку, тому цей набір не можна ні відновити, ні перезібрати поточним конвеєром). Збережені результати попереднього запуску — `calibration_by_band.csv`, `calibration_summary.json`, `fig_calibration.png` — лишаються в `results/` як є й не видалені; для поточної, чинної продакшн-моделі те саме питання (зміщення прогнозу за діапазонами) закриває рядок `production_bias.py` нижче. |
| `python -m src.ml.aggregation_methods data/dataset_blitz_2k.parquet --outdir results` | `aggregation_methods.json` |
| `python -m src.ml.aggregation_curve data/dataset_blitz_2k.parquet --outdir results` | `aggregation_curve.json` + `fig_aggregation_curve.png` (модель навчається на агрегованих рядках — стеля для N-партійного вектора) |
| `python -m src.ml.aggregation_curve data/dataset_blitz_2k.parquet --mixed --levels 1,2,3,5,8 --outdir results` | `aggregation_mixed.json` + `fig_aggregation_curve.png` (**конфігурація застосунку**: змішане навчання проти моделі на одиничних партіях на тих самих тестових векторах, GroupKFold(5), 3 повтори; таблиця 3.4, рис. 3.2) |
| `python -m src.ml.aggregation_curve --pools data/dataset_bullet_2k.parquet,data/dataset_blitz_2k.parquet,data/dataset_rapid_2k.parquet,data/dataset_classical_2k.parquet --mixed --levels 1,2,3,5,8 --outdir results` | `aggregation_mixed_by_pool.json` + `fig_aggregation_by_pool.png` (змішана модель за пулами; стовпці N=8 таблиці 3.6, рис. 3.3б) |
| `python -m src.ml.aggregation_curve data/dataset_blitz_2k.parquet --deployed --levels 1,2,3,5,8 --outdir results` | `aggregation_deployed.json` (попередня конфігурація: модель на одиничних партіях + усереднений вектор на вході, GroupKFold(5), 3 повтори; R² 0.827 / MAE 216 при N=8 проти 0.888 / 172 за навчання на агрегатах; усереднення прогнозів дало б 0.868 / 202) |
| `python -m src.ml.aggregation_curve --pools data/dataset_bullet_2k.parquet,data/dataset_blitz_2k.parquet,data/dataset_rapid_2k.parquet,data/dataset_classical_2k.parquet --outdir results` | `aggregation_curve_by_pool.json` + `fig_aggregation_by_pool.png` (та сама mean-агрегація, окремо на кожен з 4 пулів) |
| `python -m src.ml.production_bias --outdir results` | `oof_bias_by_band.json`, `oof_bias_by_band.csv` (поза-фолдові прогнози повної 29-ознакової продакшн-моделі, GroupKFold(5), зміщення за діапазонами рейтингу) |
| `python -m src.ml.eval_clip_stats lichess_db_standard_rated_2026-01.pgn --games 120 --event blitz --outdir results` | `eval_clip_justification.json` (частка позицій понад ±2000 cp і максимальна оцінка на вибірці послідовних партій; обґрунтування обмеження оцінки ±1000 cp, ~5-10 хв) |
| `drawio --export --format png --scale 2 --output results/fig_pipeline_train.png results/fig_pipeline_train.drawio` (і те саме для `fig_pipeline_run`) | `fig_pipeline_train.png`, `fig_pipeline_run.png` (схеми конвеєрів навчання та роботи системи, рисунки 2.1 і 2.2). Єдиний артефакт не з Python: джерело — `.drawio` у `results/`, редагується в draw.io, експорт — CLI застосунку draw.io Desktop (на macOS: `/Applications/draw.io.app/Contents/MacOS/draw.io`) |
| `python -m src.ml.learning_curve data/dataset_blitz_2k.parquet --outdir results` | `learning_curve.json` + `fig_learning_curve.png` |
| `python -m src.ml.validate_oof --pool <pool> --outdir results/rules` | **`table_311_<pool>_oof.json`** — ОСНОВНИЙ протокол таблиці 3.11: усі п'ять варіантів правила (наївне, кандидати, +нормування, правило (2.7), сирі ознаки) за GroupKFold(5) по гравцях; модель, довідники, критерій знака й популяція еталона — лише на навчальних гравцях блоку; κ з кластерним бутстрепом, модальний порядок, узгодженість із сирим правилом (~2 хв на пул) |
| `python -m src.ml.improve_rule_oof --pool blitz --outdir results` | `rule_improvements_oof.json` — позаблоковий аналог `improve_rule.py` (таблиця 3.18, стеля правила відхилень, abstain-крива → `MARGIN_QUANTILES` у `model.py`) |
| `python -m src.ml.correction_steps --pool blitz --outdir results/rules` | `table_311_blitz.json` + `xai_validation_blitz_{raw,themed,standardised17,standardised}.json`/`.csv`/`.png` — ті самі чотири варіанти на ОДНІЙ моделі, навченій на всіх партіях (у вибірці; тепер лише контрольна примітка в 3.3.2); збіг подано і з «власним» еталоном, і з фіксованим 17-класовим (~15 хв) |
| `python -m src.ml.validate_oof` | `results/rules/xai_validation_blitz_oof.json` (детектор без витоку за гравцями, включно з відбором кандидатів за знаком у кожному блоці; κ 0.071 vs 0.058 в-вибірці, збіг 0.425 vs 0.444, за 17-класовим еталоном 0.274 vs 0.278; у 4 блоках із 5 перелік збігається з повним, у п'ятому додатково проходить `material_volatility`) |
| `python -m src.ml.oof_reversed_share --pool <pool> --outdir results/rules` | `reversed_share_<pool>_oof.json` — частка зворотних порад за протоколом без витоку для кроків 1–3 (той самий протокол і функції, що в `validate_oof`, але довідник медіан сирих значень для всіх 17 ознак: у `validate_oof` ознаки поза переліком після критерію знака не зараховувалися, тож крок 2 там занижений до 2.8%) і чутливість до орієнтації спірних ознак; контроль — крок 3 збігається з `validate_oof` до 6 знаків (~10 с на пул). Саме ці значення стоять у роботі |
| `python -m src.ml.candidate_signs --pool all --outdir results` | `candidate_signs_<pool>.json`, `candidate_signs_all.json` (таблиця знаків 17 ознак × 4 пули — таблиця 3.17; частка зворотних порад до/після фільтра — у вибірці, у роботі замінена значеннями без витоку з `oof_reversed_share`; чутливість до орієнтації `material_volatility`/`king_danger`; часткова кореляція з Elo за фіксованого `acpl`) |
| `python -m src.ml.monotone_analysis --pool blitz` | `results/monotone_analysis_blitz.json` (причина інверсії лежить у моделі: інтервенційний SHAP знака не змінює; R² 0.713 → 0.691 за партією – позаблоково; κ і збіг тут у вибірці (κ 0.051 → 0.042), у роботі замінені значеннями без витоку з `oof_monotone`; обидві моделі на змішаному наборі) |
| `python -m src.ml.oof_monotone --pool blitz --outdir results/rules` | `results/rules/monotone_blitz_oof.json` — монотонна модель за протоколом без витоку (GroupKFold(5); обидві моделі, норми внесків 17 ознак і популяція правила відхилень — лише на навчальних гравцях блоку): κ 0.050 [0.041; 0.059] проти 0.059 у звичайної моделі на тих самих 17 кандидатах (парна різниця −0.009 [−0.020; +0.001], н/з) і 0.071 у (2.7); збіг з 17-класовим еталоном 0.216 → 0.412; повертає всі 6 виключених категорій; контроль — звичайна модель = крок 2 `validate_oof` до 6 знаків. Саме ці значення в 3.3.5 |
| `python -m src.ml.raw_deviation_baseline --pool <pool> --outdir results/rules` | `raw_baseline_<pool>.json` (базовий варіант без SHAP: правило (2.7) на сирих значеннях ознак, нормованих на гравців того самого прогнозованого рівня; тест-ретест, збіг з еталоном, узгодженість з SHAP-правилом; ~3 хв на пул) |
| `python -m src.ml.worked_examples --outdir results` | `worked_examples.csv` (таблиця 3.25: три гравці blitz, 8 партій, три напрями за (2.7) і реальні задачі з локального індексу) |
| `python -m src.ml.improve_rule` | `results/rule_improvements.json` (голосування за підвибірками, групування, фіксований r̂, без opening_acpl, крива утримання, стеля еталонного правила) |
| `python -m src.ml.collector lichess_db_standard_rated_2026-01.pgn data/dataset_blitz_16g.parquet --event blitz --games-per-player 16 --players 400 --max-scan 6000000 --stratified --rating-min 400 --bin-width 200 --per-bin 34` | `dataset_blitz_16g.parquet` (398 гравців по 16 партій; ~50 хв на 9 воркерах) |
| `python -m src.ml.feature_reproducibility --outdir results` | `feature_reproducibility.json` (кореляція ознаки між половинами: 0.11–0.74 за 4 партіями; після вилучення рівня гри середня падає 0.55→0.38, і падіння майже все припадає на ознаки точності) |
| `python -m src.ml.reliability_vs_n_oof` | `results/reliability_vs_n_oof.json` (κ проти n партій у половині, модель навчена без цих гравців) |
| `python -m src.ml.build_shap_reference data/dataset_<pool>_2k.parquet --pool <pool>` | `src/ml/models/shap_reference_<pool>.pkl` (потрібен для інференсу; без нього `model.py` мовчки відкочується на сирий `argmin` і повідомляє про це полем `weakness_rule`) |
| `python -m src.ml.validate_xai data/dataset_<pool>_2k.parquet --rule <raw\|trainable\|standardised> --suffix _<pool>_<rule> --outdir results/rules` | `xai_validation*.json`, `xai_groundtruth_vs_pred*.csv` + `fig_xai_confusion*.png` (~2–4 хв на прогін) |
| `python -m src.ml.detector_order --pool blitz --boot 1000` | `detector_order.json` (порівняння порядку операцій у детекторі слабкості; ~5–8 хв) |
| `python -m src.ml.xai_deep data/dataset_blitz_2k.parquet --outdir results` | `shap_band_profiles.csv` + `fig_shap_bands.png`, `fig_shap_dependence.png`, `xai_reliability_vs_n.csv` + `fig_xai_reliability.png` (у вибірці: модель на всіх гравцях), `xai_deep_summary.json` |
| `python -m src.ml.xai_reliability_oof --outdir results/noleak` | `results/noleak/xai_reliability_vs_n_oof.csv` + `fig_3_9.png` — табл. 3.10 і рис. 3.9 без витоку (GroupKFold(5): імпутація, модель і популяційні статистики правила відхилень лише на навчальних гравцях блоку); SHAP 0.041/0.036/0.038/0.038, правило відхилень 0.106/0.132/0.154/0.175 при N = 1–4; контроль — з моделлю на всіх гравцях відтворює `xai_reliability_vs_n.csv` до 1e-16 і рис. 3.9 попіксельно. Саме ці значення в роботі |
| `python -m src.ml.node_budget --pools blitz rapid bullet classical --games 156` | `results/node_budget/` — підбір фіксованого бюджету вузлів рушія для застосунку замість ліміту 0.05 с: 611 навчальних партій (за `game_id` = зміщенням у дампі, гравець і рейтинг звірено) перераховано тим самим кодом, що й у колекторі (9 процесів, 0.05 с), і з 15/25/40/60/90 тис. вузлів на очищеному хеші; порівняння зі збереженими ознаками й прогнозом моделі формату. 60 000 вузлів — найближче до навчальних даних (розкид ознак 0.136σ проти 0.145σ у повторного прогону з тим самим лімітом часу, |зсув прогнозу партії| 59 проти 63 Elo, середній зсув −2.0 [−8.7; +4.4] Elo; у кожному форматі ДІ містить нуль). Застосунок з 14.10.2026 — `EngineAnalyzer(nodes=60_000)`: ті самі партії дають той самий прогноз (перевірено: 3 прогони, зокрема у зворотному порядку, — однакові ознаки, прогноз і напрями); ~35 хв |
| `python -m src.ml.synthetic_validation lichess_db_standard_rated_2026-01.pgn --games 80 --elo-bands "1000-1400,1400-1800,1800-2200,2200-3000" --depth 12 --event blitz --outdir results --tag _bands` | `synthetic_validation_bands.json` + `fig_synth_confusion_bands.png` + **`synthetic_features_bands.json`** — кеш рушія (чисті й погіршені вектори ознак, не залежить від моделі; ~1,5–2 год; для тиші термінала — `nohup … & caffeinate -is -w <pid>`) |
| `python -m src.ml.synthetic_validation --from-cache results/synthetic_features_bands.json --rule standardised --event blitz --outdir results --tag _bands_std` | `synthetic_validation_bands_std.json` — той самий експеримент під виправленим правилом або новою моделлю **без Stockfish** (секунди); так само `--from-cache results/synthetic_features_highdose.json --tag _highdose` |
| `python -m src.ml.synthetic_aggregate lichess_db_standard_rated_2026-01.pgn --players 20 --per-player 4 --elo-bands "1000-1400,1400-1800,1800-2200,2200-3000" --depth 12 --outdir results --tag _wide` | `synthetic_aggregate_wide.json` + `synthetic_aggregate_features_wide.json` (кеш рушія; ~1,5 год); повторна оцінка: `--from-cache results/synthetic_aggregate_features_wide.json --rule standardised --reference src/ml/models/shap_reference_blitz_nosign.pkl --tag _wide_std` (збережений `_wide_std` рахувався саме з довідником усіх 17 ознак) |
| `python -m src.ml.synthetic_noleak --outdir results/noleak` | уся синтетична перевірка 3.3.4 **без витоку**: модель (`train.train_model`) і три довідники (з критерієм знака, усіх 17 ознак, сирих значень) побудовано без цільових гравців синтетичних партій — самі партії в навчальному наборі відсутні (0 за `game_id`), але `yasinhema` і `Uradsahonot` мали там по 8 інших партій (`results/rules/synthetic_games_players.csv`; набір «wide» — ті самі 80 партій); прогони з кешу рушія тими самими скриптами → `results/noleak/synthetic_validation_{bands,bands_std,bands_signfilter,rawfeat,highdose}.json`, `synthetic_aggregate_wide{,_std}.json`, `rules_synthetic_comparison.json`, `fig_3_10.png`; `summary_noleak.json`, `comparison_old_vs_noleak.txt`. Контроль у `results/noleak/control/`: модель на повному наборі = розгорнута (різниця прогнозів 0), довідники = збережені `.pkl`, усі 8 прогонів = збережені `results/*.json`, рис. 3.10 попіксельно. Критерій знака без двох гравців вилучає ті самі 6 ознак. Саме ці значення в 3.3.4 (~2 хв) |
| `python -m src.ml.synthetic_specificity lichess_db_standard_rated_2026-01.pgn --games 20 --elo-bands "1000-1400,1400-1800,1800-2200,2200-3000" --depth 12` | `synthetic_specificity.json` (~25 хв) |
| `python -m src.data_layer.seed_by_rating --pool all --bins 400-600,600-800,…,2600-2800 --per-bin 10 --countries default --out data/crossplatform/seeds_all.txt` | `seeds_all_{bullet,blitz,rapid}.txt` (один прохід на всі три пули, ~15 хв) |
| `python -m src.data_layer.collect_crossplatform discover --seeds <зі seeds_all_*.txt> --pool <pool> --per-bin 9 --out data/crossplatform/chesscom_<pool>_discovery.json` (резюмований) → `… analyze <discovery.json> --out data/crossplatform/dataset_chesscom_<pool>.parquet` | `dataset_chesscom_<pool>.parquet`, 108 гравців (~30–60 хв мережі + ~30 хв рушієм на пул) |
| `python -m src.ml.external_validation --pool <bullet\|blitz\|rapid> --per-bin 5 --outdir results/<pool>` | `external_validation_bias.csv`, `external_validation_summary.json` (з `part_a.rating_adjusted`), `data/crossplatform/heldout_lichess_<pool>.parquet` (кеш ознак контрольних гравців Lichess: повторний прогін з новою моделлю не потребує рушія; `--refresh-heldout` для повного перескану) + `fig_external_validation_bias.png`, `fig_external_validation_recalibration.png`, `src/ml/models/chesscom_recalibration_<pool>.pkl` (~40 хв на пул) |
| `python -m src.data_layer.pool_population --pool classical --max-scan 400000` | розподіл рейтингів гравців пулу без фільтрації (~5 хв) |
| `python -m src.ml.train data/dataset_<pool>_2k.parquet --out src/ml/models/xgboost_elo_<pool>.json` | Модель на **змішаному наборі** (`mixed_training.py`: одиничні партії + серії N ∈ {2,3,5,8}, по 2 на гравця, seed 0) + `*_features.pkl` + `*_metrics.json` (позаблокова точність за довжиною серії); після тренування перебудувати довідник `build_shap_reference` |
| `bash scripts/collect_2k.sh` | `data/dataset_{bullet,blitz,rapid,classical}_2k.parquet` (резюмований) |
| `pytest -q` | — (модульні тести ознак, <1с) |

Усі скрипти використовують `src/ml/plotstyle.py` для єдиного вигляду фігур.

## Ключові наукові знахідки

**1. Зміщення прогнозу "700 → 1600" та його виправлення калібруванням.**
Модель, натренована на зміщеній (найактивніші гравці) вибірці, регресує
передбачення до середнього: гравець з реальним Elo ≈678 отримував прогноз
**1337.7** (bias +659.8); гравець ≈2403 — заниження до 1956.6. Стратифікований
збір скорочує це зміщення (≈678→**913.6**), а подальше ізотонічне калібрування
(fit виключно на train-фолдах CV, leakage-free) — додатково (≈678→**876.0**).
Сумарно MAE на нижньому кінці рейтингу (<1100 Elo) впало **529.6 → 276.2
(−48%; сама стратифікація дає −43%, 529.6 → 301.1)**. Див. `results/fig_calibration.png`, `results/calibration_by_band.csv`.

**2. Ознаки engine-agreement (MultiPV) несуть основний сигнал.**
Адитивна абляція: базові 21 ознака → R²=0.691, MAE=291.1; +win-probability (3
ознаки, разом із `cpl_std`) → R²=0.695, MAE=289.0 (майже нейтрально); **+engine
agreement (5 ознак) → R²=0.718, MAE=277.3** — крок MultiPV дає Δ=-11.7 MAE
(289.0 → 277.3), обидві нові групи разом -13.8 (291.1 → 277.3). Найсильніші за кореляцією з Elo:
`opening_acpl` (ρ=-0.61), `avg_move_rank` (ρ=-0.57), `acpl` (ρ=-0.56),
`top3_agree` (ρ=+0.54). `results/ablation_additive.csv`,
`results/fig_feature_groups.png`.

**3. Крива навчання вирівнялась — система signal-limited, не data-limited.**
R² зростає з 0.573 (100 гравців) до 0.718 (2160 гравців), але нахил хвоста
становить лише +0.010 R² на +1000 гравців (`results/learning_curve.json`,
вердикт `"FLATTENED … signal-limited, not data-limited"`). Це означає:
подальше нарощування вибірки дає спадну віддачу — пріоритет варто віддавати
новим ознакам, а не новим гравцям.

**4. Наївний `argmin` по SHAP дає відтворювану, але непридатну відповідь — і чому.**
Правило "слабкість = ознака з найбільшим від'ємним внеском" **відтворюване**:
split-half згода 0.415 проти випадкової 0.147, κ=0.314 [0.297; 0.330] (кластерний
бутстреп по гравцях, 21 590 розбиттів). Але **неінформативне**: збіг із
розрахунком за відхиленнями лише 0.056 при тривіальному орієнтирі "завжди називай
найпоширенішу категорію" 0.105 — тобто **вдвічі гірше за нетреноване правило**,
κ=0.010. Причина видна в розподілі відповідей: `avg_think_time` отримує 25%
усіх, `opening_acpl` 23%, `think_time_consistency` 11% — чотири ознаки збирають
майже 69%.

Дві причини встановлено кількісно:

1. **Внески не зіставні за амплітудою.** `opening_acpl` має найбільший `xgb_gain`
   (0.298), тож її внески систематично найбільші за модулем — `argmin` знаходить
   найгучнішу ознаку, а не найгіршу.
2. **Внесок вимірюється відносно середнього гравця всієї вибірки.** Гравець рівня
   900 від'ємний майже за всіма ознаками, тож мінімум указує на ту саму ознаку для
   всього рівня.

3. **Знак внеску для частини ознак протилежний педагогічному.** Для шести
   кандидатів ρ(значення, внесок) додатна, хоча ρ(значення, Elo) від'ємна: за
   фіксованої загальної точності високий ACPL саме в ендшпілі означає, що
   помилки зроблено не в дебюті, а так грають сильніші. `argmin` тоді вказує на
   гравця з незвично **добрим** значенням. Це давало 32.4% зворотних порад у blitz (без витоку, `oof_reversed_share`).

**Виправлення (`--rule standardised`, воно ж у продакшні):** кандидати обмежено
ознаками, яким відповідає тренувальна тема **і** для яких перевірено напрям
зв'язку на навчальній вибірці пулу (11 у blitz); кожен внесок нормовано на його
типове значення для гравців того самого прогнозованого рівня. Внесок кожного з
трьох виправлень окремо, blitz, 2160 гравців, **протокол без витоку за гравцями** (GroupKFold(5): модель,
довідники, критерій знака й популяція еталона — лише на навчальних гравцях блоку; `results/rules/table_311_blitz_oof.json`,
`python -m src.ml.validate_oof`; зворотні поради — `results/rules/reversed_share_blitz_oof.json`, `python -m src.ml.oof_reversed_share`, той самий протокол):

| показник | наївне (29) | +кандидати (17) | +нормування (17) | +знак (11) |
|---|---|---|---|---|
| тривіальний орієнтир | 0.102 | 0.132 | 0.132 | 0.155 |
| κ тест-ретесту | 0.314 | 0.222 | 0.059 | **0.071** |
| перетин трійок (випадковий) | 0.872 (0.288) | 0.843 (0.465) | 0.611 (0.465) | 0.745 (0.661) |
| збіг із відхиленнями, власний перелік | 0.056 | 0.140 | 0.216 | **0.425** |
| той самий збіг серед трьох | 0.144 | 0.324 | 0.394 | **0.710** |
| κ збігу | 0.015 | 0.099 | 0.164 | **0.368** |
| **збіг із фіксованим 17-класовим еталоном** | 0.069 | 0.140 | 0.216 | **0.274** (орієнтир 0.132) |
| частка найчастішої відповіді | 0.246 | 0.406 | 0.090 | 0.136 |
| зворотних рекомендацій | — | 32.7% | 32.4% | **6.6%** |

Обмеження кандидатів саме по собі лише виводить механізм на рівень тривіального
орієнтира (0.140 проти 0.132). Нормування підвищує збіг до 0.216, але обвалює обидві
метрики відтворюваності. Фільтр знака піднімає «власний» збіг до 0.425, проте
**частина цього приросту конструктивна**: еталон будується над тим самим
переліком, і для 38.2% гравців, чия найслабша з 17 ознак випала з переліку,
«правильна відповідь» перевизначена. За незміненим 17-класовим еталоном збіг
зростає лише 0.216 → 0.274. Головний здобуток фільтра — не збіг, а зняття
зворотних порад (32.4% → 6.6%) і невелике повернення відтворюваності
(κ 0.059 → 0.071). Модель, навчена на всіх партіях (у вибірці, `correction_steps`), дає майже те саме:
κ 0.058, збіг 0.444 / 0.278 — механізм не виграє від того, що бачив гравця під час навчання.

**Причина інверсії знака — модель, не атрибуція**
(`python -m src.ml.monotone_analysis`). Інтервенційний SHAP замість умовного
знака не змінює (6 з 6 лишаються протилежними) — це і є доказ. Колінеарність
пояснює її лише частково: часткова кореляція значення з Elo за фіксованого `acpl`
змінює знак для `endgame_acpl` (−0.71 → +0.18), `defense_acpl` (−0.47 → +0.17) і
`king_danger` (+0.21), але близька до нуля для `conversion_acpl` і `hanging_rate` (+0.05, +0.04) — там знак визначає слабкий залишковий сигнал; для `material_volatility` оголошена орієнтація «більше = гірше» суперечить даним (ρ з Elo +0.20), і модель відтворює саме напрям даних
(`candidate_signs_blitz.json`, поле `rho_elo_given_acpl`). Монотонна модель за
побудовою не має протилежних знаків, тому доказом бути не може. Вона зберігає
всі 17 кандидатів і повертає всі 6 виключених категорій (без витоку, `oof_monotone`: збіг із 17-класовим
еталоном 0.216 → 0.412 — вище за 0.274 у фільтра знака; `defense_acpl` 0.000 → 0.541, `material_volatility` 0.108 → 0.448, `hanging_rate` 0.000 → 0.362, `conversion_acpl` 0.000 → 0.117, `endgame_acpl` 0.000 → 0.115, `king_danger` 0.000 → 0.103)
ціною R² 0.713 → 0.691 за партією (0.896 → 0.885 за 8) і відтворюваності: κ 0.050 [0.041; 0.059] проти 0.071 у (2.7);
від звичайної моделі на тих самих 17 кандидатах (0.059) різниця −0.009 [−0.020; +0.001] незначуща. Обмеження
нав'язують орієнтацію двом ознакам, для яких дані її не підтверджують. (У вибірці, `monotone_analysis`, було
κ 0.042 проти 0.051, збіг 0.417, `king_danger` 0.041 — у роботі не вживається.)
Тому в роботі зафіксовано фільтр знака.

**Критерій знака залежить від пулу** і рахується для кожного окремо
(`candidate_signs --pool all`, таблиця 3.17): у blitz не проходять 6 ознак
(`endgame_acpl`, `conversion_acpl`, `defense_acpl`, `hanging_rate`, `king_danger`, `material_volatility`), у rapid — ті самі 6 плюс `acpl_critical` (10 кандидатів), у bullet — плюс `inaccuracy_rate` і `pin_exposure` (9), у classical — 5, бо `hanging_rate` там проходить (12). Зворотних порад до/після фільтра без витоку (`oof_reversed_share`): bullet 41.4% → 8.0%, blitz 32.4% → 6.6%, rapid 32.9% → 4.5%, classical 26.6% → 9.3%. **Чутливість до
орієнтації:** критерій звіряє знак SHAP з `FEATURE_ORIENTATION`, а не з даними;
для `material_volatility` (ρ з Elo +0.20 при «більше = гірше») і `king_danger`
(+0.04) орієнтація спірна — із знаком за даними (ρ з Elo навчальних гравців блоку) зворотних порад у blitz серед 17 кандидатів 22.0% замість 32.4%; після фільтра 6.8% замість 6.6%, бо `material_volatility` проходить критерій в одному блоці з п'яти (без витоку, `oof_reversed_share`).

Реплікується на всіх 4 пулах (7 484 гравці; `table_311_<pool>_oof.json`): збіг за власним переліком
0.405–0.497 при орієнтирі 0.155–0.193, за 17-класовим еталоном
0.267–0.296 при 0.112–0.137 (**2.1–2.5× вище** орієнтира). Наївне
правило поступається орієнтиру в трьох пулах із чотирьох за власним еталоном і в усіх чотирьох за
17-класовим. κ відтворюваності розгорнутого правила —
0.049–0.096 за пулами.

**Компроміс справжній, не артефакт.** Перевірено дві альтернативні причини падіння
відтворюваності, обидві відкинуто: (а) дискретність рейтингових діапазонів —
половини партій одного гравця потрапляють у різні біни в 57% випадків, але заміна
на неперервну інтерполяцію κ практично не змінює; (б) нестабільність самих
ознак — кандидати відтворюються між половинами з кореляцією 0.14–0.74 за 4
партіями (`feature_reproducibility.json`), тобто нестійкий і сам вхід, і крок
атрибуції. Часткова стандартизація
(α між 0 і 1) дає монотонну криву без оптимуму — проміжної точки, кращої за обидва
краї, немає.

**Чому шортліст із 3, а не 1.** Дисперсія зосереджена в **порядку** близьких
кандидатів, а не в тому, які області взагалі потрапляють угору: half-split дає
той самий набір проблем, переставляючи сусідів. Тому `predict_and_explain(k=3)`
і `get_plan()`. Збіг зростає 0.425→0.710 при орієнтирі 0.155 (за 17-класовим
еталоном 0.274→0.440). Перетин трійок зростає 0.162→0.745, але метрика тут
інша (хоч одна спільна ознака з трьох, а не точний збіг однієї), і для 11
кандидатів такий перетин випадково трапляється у 0.661 — приріст лише +0.09.
Обмеження кандидатів без нормування дає 0.843, тобто відтворюваність переліку
руйнує саме нормування.

**Застереження до числа 0.425 / 0.274.** Еталон — це правило за відхиленнями значень
ознак, а SHAP для ансамблів дерев приблизно монотонний за цими значеннями. Тобто
частину приросту дає зближення механізму з еталоном, а не покращення виявлення.
Незалежна перевірка — синтетична ін'єкція (знахідка 6), де правильна відповідь
задана наперед, — виграшу не показує: обидва правила виявляють першою відповіддю ті самі 2
категорії з 7 і ту саму третю (blunder) лише у трійці (знахідка 6). Реальні здобутки
виправлення — два: змістовність рекомендації, бо серед кандидатів більше немає
ознак без тренувальної теми, і зняті зворотні поради. До виправлення з трьох
реальних гравців рівнів 838, 1468 і 2316 двоє отримували «середній час на хід» (тема
`long`), третій — «стабільність часу» (`intermezzo`); після — «точність у критичних
позиціях», «частка неточностей», «точність у міттельшпілі» з реальними задачами відповідного рейтингу
(`python -m src.ml.worked_examples`, `results/worked_examples.csv`, таблиця 3.25).

**5. Розглянута, але не прийнята альтернатива агрегації.**
`aggregation_methods.py` показує, що `mean+std` (58 вимірів: середнє + std на
ознаку) дає дещо кращий R² (0.896 проти 0.889 для звичайного `mean`), але
подвоює розмірність вектора для приросту ~0.007 R² і не визначений для серії з
однієї партії (std одного значення), тоді як застосунок має працювати від N = 1.
Тому застосунок залишає `mean`; сама модель відтепер навчається й на агрегованих
рядках (знахідка 12), отже аргумент «інша архітектура» більше не стосується цього вибору.

**6. Чутливість синтетичної перевірки треба читати проти базового рівня.**
`synthetic_validation.py` (80 партій, по 20 у діапазонах 1000–1400/1400–1800/
1800–2200/2200–3000 Elo, глибина 12, критерій ін'єкції — падіння ймовірності
виграшу ≥10%; модель і довідники без цільових гравців — `synthetic_noleak.py`, `results/noleak/`)
псує одну категорію й перевіряє, чи назве її SHAP. Сама по собі
чутливість оманлива: детектор має власну схильність називати певні ознаки й на
НЕПОГІРШЕНИХ партіях. Порівняння з цим рівнем змінює картину:

| категорія | чисті | після погіршення | приріст |
|---|---|---|---|
| Opening ACPL | 0.28 | **0.90** | **+0.62** |
| Middlegame ACPL | 0.14 | **0.51** | **+0.38** |
| Defensive ACPL | 0.31 | 0.28 | **-0.04** |
| Hanging-Piece | 0.20 | 0.01 | **-0.19** |
| Endgame ACPL | 0.01 | 0.03 | +0.01 |
| Blunder Rate | 0.05 | 0.00 | **-0.05** |
| Advantage Conversion | 0.01 | 0.01 | +0.00 |

Тобто **Defensive 0.28 означає нульове виявлення**: на чистих партіях
детектор називає захист навіть частіше (0.31). Реальний приріст мають лише дві
категорії з семи. Загальна чутливість 0.25 при chance 0.14, але її 95% CI
(0.05–0.52) отримано ресемплінгом КАТЕГОРІЙ, тож ширина міряє розкид між ними,
а не точність середнього. Між діапазонами Elo картина не змінюється (0.21–0.29),
тож обмеження властиве механізму.
`results/noleak/synthetic_validation_bands.json` (у вибірці — `results/synthetic_validation_bands.json`).

Той самий експеримент під виправленим правилом без критерію знака (`--rule standardised
--reference shap_reference_blitz_nosign.pkl` — довідник усіх 17 тематичних ознак,
`build_shap_reference --all-themed --out …`; без витоку — `results/noleak/synthetic_validation_bands_std.json`)
виявлення **не покращує**:

| категорія | наївне (приріст @1) | виправлене (@1) | наївне @3 | виправлене @3 |
|---|---|---|---|---|
| Opening ACPL | +0.62 | +0.41 | +0.62 | +0.51 |
| Middlegame ACPL | +0.38 | +0.38 | +0.45 | +0.41 |
| Blunder Rate | -0.05 | -0.10 | +0.56 | +0.41 |
| Endgame / Conversion / Defensive / Hanging | ≤ +0.01 | ≤ +0.01 | < 0 | < 0 |

Обидва правила виявляють першою відповіддю ті самі дві категорії (у виправленого приріст для opening менший,
для middlegame такий самий), а `blunder_rate` обидва знаходять лише серед трьох найслабших (+0.41 проти +0.56). З моделлю на одиничних партіях
виправлене правило давало для blunder +0.41 уже першою відповіддю — зі змішаною моделлю цього ефекту немає (див. знахідку 12).
Що змінюється — розподіл відповідей на чистих партіях: opening 0.28 → 0.10, defense 0.31 → 0.50
(ознака з інвертованим знаком), і 95% CI загальної чутливості звужується з [0.052; 0.516] до
[0.070; 0.359] при чутливості 0.20 проти 0.25. Здобутки виправлення — змістовність кандидатів і зняття
зворотних порад (знахідка 4); синтетика їх не вимірює.

**Чутливість РОЗГОРНУТОГО правила (2.7)** — з робочим 11-кандидатним довідником
(`--from-cache results/synthetic_features_bands.json --rule standardised`, без
`--reference`; без витоку — `results/noleak/synthetic_validation_bands_signfilter.json`): з трьох
injectable-категорій, що лишаються в T, opening +0.38 (0.81 проти 0.44 на чистих),
middlegame +0.29 (0.62 проти 0.34), blunder -0.19 (0.04 проти 0.23);
загальна 0.21 проти 0.25 у наївного. Решта чотирьох категорій поза T,
тож приріст для них не визначений (coverage@3 тут вироджена: три кандидати з
семи завжди займають перші три місця). Це стовпець «Правило (2.7)» таблиці 3.14.

**Контрольне правило на тих самих 80 партіях** (`compare_rules_synthetic.py`, парний бутстреп по
партіях, 5000 повторів; без витоку — `results/noleak/rules_synthetic_comparison.json` і
`synthetic_validation_rawfeat.json`; таблиця 3.14). Те саме нормування на рівень на сирих значеннях ознак:
приріст по семи категоріях 0.129 [0.093; 0.164] проти 0.054 [0.025; 0.082] у правила без критерію знака
(різниця +0.075 [0.032; 0.118]) і 0.105 у базового; абсолютна чутливість 0.27 / 0.20 / 0.25. Додатний
приріст у контрольного — 6 категорій із 7, від'ємного немає; у правила без критерію знака додатних 4 (endgame і
conversion — по одній партії з 80), від'ємних 3. На трьох категоріях T правила не розрізняються (+0.171
проти +0.229, різниця −0.058 [−0.133; +0.017]); уся перевага — на чотирьох виключених (+0.097 проти −0.078,
різниця +0.175 [0.122; 0.231]). Контрольне мінус базове по семи +0.023 [−0.023; +0.070], н/з. Захист — рівно 0
(8/80 погіршених і 8/80 чистих), висячі фігури +0.11 [−0.01; +0.24]; грубі помилки значуще краще в контрольного
(+0.23 [0.11; 0.35]), міттельшпіль — у правила без критерію знака (−0.29 [−0.42; −0.15]). (У вибірці було
0.130 проти 0.037, +0.093 [0.048; 0.138], +0.181 — у роботі не вживається.)

**7. Ін'єкція не локальна — це занижує чутливість для blunder_rate.**
`synthetic_specificity.py` (20 партій) міряє, як після погіршення однієї
категорії зсуваються всі сім ознак, у стандартних відхиленнях пулу. Цільова
ознака **ніде не домінує чисто**: найкраще відношення власного зсуву до
найбільшого супутнього — 1.9 (opening), а в трьох випадках із семи супутній
зсув більший. Найгірший випадок — `blunder_rate`: за побудовою (`_eligible`
завжди True) підміна псує ходи в усіх фазах, тож endgame_acpl зсувається на
2.61 SD проти 2.32 у самого blunder_rate. Наслідок: мітка "blunder" не є єдиною
правильною відповіддю, тому 0.01 занижує чутливість. Але атрактор це не
пояснює: детектор назвав opening_acpl (зсув 1.35 SD), а не найсильніше зсунутий
endgame_acpl (2.61 SD). Протилежна проблема в `defense_acpl`: власний зсув лише
0.11 SD — маніпуляція там надто слабка.
`results/synthetic_specificity.json`.

**8. Нулі не пояснюються слабкою ін'єкцією (дозовий контроль).**
Погіршення посилено втричі (`--rate 1.0 --wp-lo 0.30`, 20 партій Elo ≥ 2000, 5 категорій
без приросту). Ін'єкція справді стала сильнішою (endgame_acpl +102.6 сп проти
+90.9; 36 підмінених півходів для blunder проти 26), але приріст над базовим рівнем лишився
нульовим у всіх п'яти: Defensive 0.30 при базі 0.30, Endgame 0.10 при 0.10, Hanging 0.00 при 0.20,
Conversion/Blunder 0.00 при 0.00.
`results/synthetic_validation_highdose.json`.

**9. Три шари обмеження: coverage@k.**
Замість однієї названої ознаки розглянуто k найслабших, із тим самим порівнянням
проти чистих партій (у дужках — приріст):

| категорія | @1 | @2 | @3 |
|---|---|---|---|
| Opening ACPL | 0.90 (+0.62) | 0.90 (+0.61) | 0.91 (+0.62) |
| Middlegame ACPL | 0.51 (+0.38) | 0.84 (+0.44) | 0.95 (+0.45) |
| Blunder Rate | 0.00 (-0.05) | 0.14 (-0.01) | 0.84 (+0.56) |
| Endgame ACPL | 0.03 (+0.01) | 0.16 (-0.01) | 0.39 (-0.04) |
| Defensive ACPL | 0.28 (-0.04) | 0.34 (-0.14) | 0.38 (-0.17) |
| Advantage Conversion | 0.01 (+0.00) | 0.06 (-0.03) | 0.28 (-0.17) |
| Hanging-Piece | 0.01 (-0.19) | 0.01 (-0.41) | 0.10 (-0.41) |

(Без витоку, `results/noleak/`; значення з точних часток від 80 партій.)

**Шум — у вимірюванні ознак, не в атрибуції.** Кореляція ознаки між двома
половинами партій одного гравця становить 0.14–0.74 за 4 партіями
(середня 0.40 для 11 кандидатів; 9 з 11 не досягають 0.55). Якщо додатково зняти
лінійний вплив рейтингу — те саме, що робить нормування у (2.7), — середня на
наборі з 16 партій падає 0.58→0.40, і
падіння майже все припадає на ознаки точності (`mistake_rate` 0.66→0.29,
`middlegame_acpl` 0.57→0.25), тоді як позиційні майже не втрачають (`mobility_avg`
0.57→0.54, `capture_rate` 0.53→0.51). Ознаки точності кодують рівень гри;
індивідуальну структуру несуть позиційні — а саме в них найслабші відображення в
теми задач. Це архітектурне обмеження вектора ознак, а не правила.

**Надійність не лагодиться зміною правила.** `improve_rule_oof.py` (протокол без витоку) перевіряє чотири
зміни на тих самих розбиттях: голосування за leave-one-out підвибірками (κ
0.071→0.066), групування 11 ознак у 5 тем (0.113, але збіг 0.468 при
орієнтирі 0.295 — 1.6× над вгадуванням проти 2.8× у правила), фіксований `r̂` (0.063) і виключення
`opening_acpl` (0.072). Причину показує стеля: те саме правило відхилень, що
слугує еталоном, на половинах дає κ = 0.074 — тобто за 4 партіями найслабша
ознака не визначається стійко нічим. `reliability_vs_n_oof.py` на окремому
наборі з 16 партій (модель навчена без цих гравців) дає криву κ = 0.037 / 0.061
/ 0.103 при n = 2 / 4 / 8, і механізм скрізь іде близько до стелі (0.041 / 0.070
/ 0.117). Межа — в кількості партій, і відступає повільно. Відрив між першим і
другим нормованим внеском (`weakest_margin`) — єдиний індивідуальний індикатор:
κ зростає з 0.071 до 0.153 на 10% гравців із найбільшим відривом; застосунок
показує, у яку частку гравців за відривом потрапляє відповідь.

**`blunder_rate` — не невиявлювана категорія**: на третьому місці приріст +0.56, лише трохи менший,
ніж в opening на першому (+0.62). Сигнал є у SHAP-значеннях, його викидає правило
`argmin`. Отже межі детектора тришарові: opening і middlegame виявляються вже
першою відповіддю (+0.62 і +0.38); blunder — лише серед трьох найслабших;
endgame, conversion, hanging і defense не виявляються на жодній із перевірених
глибин.

**10. Порядок атрибуції змінює якість у межах зони, але не її ширину.**
`synthetic_aggregate.py` (20 умовних гравців по 4 партії близького рейтингу, та
сама слабкість внесена в усі 4) порівнює пооб'єктний і агрегований порядок на
однакових оброблених партіях, кожен — проти власного рівня на чистих партіях:

| категорія | пооб'єктно (чисті) | агреговано (чисті) |
|---|---|---|
| Opening ACPL | 0.84 (0.25) **+0.59** | 1.00 (0.20) **+0.80** |
| Middlegame ACPL | 0.49 (0.14) **+0.35** | 0.75 (0.20) **+0.55** |
| Defensive ACPL | 0.31 (0.35) -0.04 | 0.15 (0.15) +0.00 |
| Endgame ACPL | 0.03 (0.01) +0.01 | 0.00 (0.15) -0.15 |
| Advantage Conversion | 0.00 (0.00) +0.00 | 0.00 (0.00) +0.00 |
| Blunder Rate | 0.01 (0.05) -0.04 | 0.00 (0.15) -0.15 |
| Hanging-Piece | 0.00 (0.20) -0.20 | 0.00 (0.15) -0.15 |

Агрегування **помітно підсилює виявлення там, де воно є** (opening +0.59→+0.80,
middlegame +0.35→+0.55), але **не створює його там, де його немає**: чотири
категорії лишаються на нулі за обох порядків. Загальна чутливість майже не
рухається (0.24→0.27) саме тому, що п'ять із семи категорій не додають нічого.
Увага: без порівняння з чистими партіями це читалося б інакше — "Defensive падає
0.31→0.15" виглядає втратою здатності, хоча приріст там від'ємний в обох
порядках, тобто виявлення не було з самого початку.
`results/noleak/synthetic_aggregate_wide.json` (у вибірці — `results/synthetic_aggregate_wide.json`).

**11. Базовий варіант без SHAP: крок пояснення не робить вибір напряму точнішим.**
`validate_oof.py` (стовпець `rawfeat`; протокол без витоку) застосовує те саме правило (2.7) — той самий перелік T і
те саме нормування на гравців того самого прогнозованого рівня — не до внесків
SHAP, а до сирих значень ознак з урахуванням орієнтації (модель потрібна лише для
r̂). На blitz сире правило дещо менш відтворюване (κ 0.056 проти
0.071, Δ = +0.014 [+0.004; +0.024]); правила називають ту саму
першу ознаку для 51% гравців, а їхні трійки перетинаються у 0.991 випадків.
Збіг сирого правила з популяційним правилом відхилень вищий (0.483 проти 0.274
за 17-класовим еталоном), але це конструктивно: обидва побудовані на тих самих
значеннях ознак. Рекомендацій протилежного напряму сире правило майже не дає
(0.3% проти 6.6%).

| пул | κ SHAP-правило | κ сирі ознаки | Δκ [95% ДІ] | спільна перша ознака | збіг з 17-кл. еталоном, SHAP | збіг з 17-кл. еталоном, сирі |
|---|---|---|---|---|---|---|
| bullet | 0.096 | 0.085 | +0.012 [+0.000; +0.024] | 0.55 | 0.267 | 0.419 |
| blitz | 0.071 | 0.056 | +0.014 [+0.004; +0.024] | 0.51 | 0.274 | 0.483 |
| rapid | 0.068 | 0.075 | -0.007 [-0.017; +0.003] | 0.59 | 0.296 | 0.439 |
| classical | 0.049 | 0.048 | +0.001 [-0.011; +0.012] | 0.49 | 0.296 | 0.505 |

Висновок для тексту (3.3.2, 3.6.3, 3.7): внесок методу Шеплі — узгодженість
пояснення й рекомендації з прогнозом та зваження відхилень за впливом на рейтинг,
а не точніше визначення напряму. Синтетичну перевірку контрольного правила проведено (знахідка 6,
`rules_synthetic_comparison.json`); розбіжностей двох правил на реальних гравцях вона не розсуджує, бо вибірка інша.

**12. Змішане навчання: модель бачить на навчанні ті самі усереднені вектори, що й на інференсі (2026-09-19).**
До цього продакшн-модель навчалася на одиничних партіях, а `app.py` подавав їй
середній вектор N партій: усереднення стискає розкид ознак ≈ у √N разів, тож
модель бачила «незнайомі» вузькі вектори й тягнула прогноз до середнього
(R² 0.827 при N=8 проти стелі 0.888 у моделі, навченій саме на 8-партійних
векторах). Модель на фіксованому N, навпаки, провалюється на інших N (0.678 при
N=1). `mixed_training.py` будує навчальний набір з усіх одиничних партій плюс по
дві випадкові серії N ∈ {2, 3, 5, 8} на гравця (ціль серії — середній рейтинг її
партій; серії гравця лишаються в його блоці GroupKFold). Blitz, GroupKFold(5),
y = медіанний рейтинг гравця, 3 повтори добору (`aggregation_mixed.json`):

| N | fixed-N (стеля, окрема модель на N) | одиничні партії → середній вектор (було) | змішане навчання (застосунок) |
|---|---|---|---|
| 1 | 0.676 / 299.4 | 0.721 / 275.9 | **0.716 / 278.2** |
| 2 | 0.768 / 250.8 | 0.783 / 241.5 | **0.800 / 231.5** |
| 3 | 0.816 / 221.2 | 0.801 / 232.7 | **0.836 / 209.1** |
| 5 | 0.859 / 193.4 | 0.816 / 223.0 | **0.872 / 184.0** |
| 8 | 0.888 / 172.4 | 0.827 / 216.2 | **0.895 / 166.7** |

Кількість партій як 30-та ознака додавала лише ~0.005 R² і не варта ускладнення
опису (29 ознак лишаються). Наслідки для решти результатів (усі перераховано з
новою моделлю): критерій знака у blitz тепер відсіює `material_volatility` замість
`acpl_critical` (T той самий за розміром — 11; rapid 10, bullet 9, classical 12);
κ тест-ретесту правила (2.7) 0.056 → 0.071 (основний протокол відтепер — без витоку, `validate_oof`; у вибірці 0.058); збіг з 17-класовим
еталоном 0.375 → 0.274 при орієнтирі 0.132 (за власним переліком 0.508 → 0.425 при
0.155); зворотних порад після фільтра 3.8% → 6.6%; правило на сирих ознаках
збігається з (2.7) у 51% замість 60%; стеля правила відхилень 0.074; κ проти n на
16-партійному наборі 0.037 / 0.061 / 0.103 при стелі 0.041 / 0.070 / 0.117.
Зміщення за інтервалами (`oof_bias_by_band.csv`) подано і для N=1 (нахил 0.718), і для
N=8 (нахил 0.870). Старі результати одиничної моделі — `results/_single_model_backup/`.

## Зовнішня валідація: Chess.com

Мотивація: користувач, що тестував систему на власному профілі Chess.com,
повідомив про стабільно завищений прогноз. Оскільки модель тренована виключно
на Lichess, потрібно було кількісно відокремити (A) відоме залишкове зміщення
моделі від (B) різниці рейтингових шкал платформ — і, якщо можливо, виправити
другу причину.

**Методологія збору Chess.com-семплу.** Chess.com не публікує bulk-дамп партій
(на відміну від Lichess), тому `collect_crossplatform.py` збирає дані через
публічний API: кожна отримана партія містить нік і рейтинг суперника, тож BFS
по суперниках від кількох seed-акаунтів відкриває нових гравців без
завантаження повної бази. Гравці зберігаються лише коли потрапляють у
недозаповнений рейтинг-бін (стратифікація 400–2800, крок 200, по 9 гравців на
бін). Зібрано три пули: bullet, blitz, rapid (classical на Chess.com немає).

**Знахідка методології — обхід по суперниках структурно не досягає країв
шкали.** Підбір суперників зводить близьких за рейтингом, тож пошук лишається
в діапазоні, з якого почався. У bullet це видно найчіткіше: за 3830 запитів
заповнено всі біни нижче 2000, але знайдено **лише одного** гравця вище 2200,
а 43% зустрінутих мали рейтинг нижче 400 (медіана 439).

Виправлено `seed_by_rating.py` — цільовим відбором seed-акаунтів. Публічні
списки титулованих гравців (`/pub/titled/{GM,IM,FM,NM,CM,W*}`) і гравців за
країнами (`/pub/country/{ISO}/players`) дають кандидатів поза досяжністю
обходу, а `/pub/player/{u}/stats` повертає поточний рейтинг — тобто кандидат
перевіряється **одним дешевим запитом**, без вивантаження партій. Один прохід
`--pool all` обслуговує всі три пули, бо `/stats` віддає рейтинг одразу для
кожного. За 3114 перевірок відібрано по 120 seed-акаунтів на пул, по 10 на бін;
після цього всі 12 бінів заповнено в кожному пулі.

**Застереження про склад верхнього біна rapid.** Сильних гравців у rapid
фізично мало, тому бін 2600–2800 добрано з публічного рейтингового списку
(`/pub/leaderboards`): 6 із 9 гравців у ньому належать до світової першої
півсотні за цим контролем. У решті бінів такого зміщення до професійного
рівня немає.

| пул | гравців | партій | діапазон Elo |
|---|---|---|---|
| bullet | 108 | 1 266 | 419–2751 |
| blitz | 108 | 1 259 | 432–2771 |
| rapid | 108 | 1 262 | 418–2796 |

**Частина A — наскільки завищено, і чому.** Порівняння зміщення (прогноз −
факт) на двох групах, обидві через *точно той самий* живий пайплайн
(`EngineAnalyzer(time_limit=0.05)`, заморожена модель відповідного пулу).
Контрольна група Lichess набрана тією ж стратифікацією, по 5 гравців на бін
(`--per-bin 5` → 57/57/50 гравців; ознаки контрольних гравців кешуються в `data/crossplatform/heldout_lichess_<pool>.parquet`).

**Порівнювати середні по групах не можна.** Зміщення круто спадає з рейтингом
(регресія до середнього), а рейтинговий склад вибірок різний — у rapid семпл
Chess.com на 206 Elo сильніший за контрольну групу. Сильніша вибірка занижує
власне середнє й **маскує розрив**: сире порівняння дає для rapid лише +105
(p=0.044), хоча розрив там є. Тому `rating_adjusted_gap()` підганяє
`bias ~ platform * rating` і читає вертикальну відстань між прямими на
фіксованих рівнях. Взаємодія значуща в усіх пулах (p=0.007 / 0.019 / 0.022),
тобто розрив **залежить від рівня гри**:

| пул | сире середнє (L / CC) | @800 Elo | @1500 | @2200 |
|---|---|---|---|---|
| bullet | +22 / +279 | **+372** | +253 | +134 |
| blitz | +34 / +238 | **+303** | +210 | +118 |
| rapid | +82 / +187 | **+274** | +171 | +68 (н/з) |

Шкали розходяться найсильніше у слабких гравців і практично збігаються вгорі:
Chess.com дає **менше** пунктів за ту саму силу гри, і тим менше, чим слабший
гравець. `results/fig_external_validation_bias.png` (по пулах).

**Увага:** бік Lichess аналізується рушієм з часовим лімітом 0.05 с; між незалежними
прогонами (`--refresh-heldout`) прогноз окремого гравця коливається на 23–31 Elo у
середньому (до 135 на окремому гравці), тоді як групові середні тримаються в
межах 2 Elo — див. відомі обмеження. **Застосунок** (з 14.10.2026) цієї невизначеності не має: рушій обмежено фіксованими 60 000 вузлів на позицію (`node_budget.py`), за яких ознаки найкраще збігаються з навчальними, тож повторний аналіз тих самих партій дає той самий прогноз. Число для Chess.com додатково «стрибає» через ступінчасту ізотонічну функцію (рапід: сирий 1617–1712 → 1282, 1726–1877 → 1511). Зі змішаною моделлю зміщення контрольної групи Lichess
упало (bullet +135 → +22, blitz +154 → +34, rapid +222 → +82), бо модель менше тягне
усереднений вектор до середнього; розрив шкал натомість лишився й тепер значущий і при 2200 у bullet та blitz.

**Частина B — рекалібрування.** K-fold (5), leakage-free; калібрувальна функція
"сирий прогноз (шкала Lichess) → рейтинг Chess.com" підганяється виключно на
Chess.com-семплі, сама модель лишається замороженою:

| пул | сирий MAE | ізотонічна | лінійна | зниження | зміщення після |
|---|---|---|---|---|---|
| bullet | 403.8 | **301.9** | 292.4 | −25% | -4.9 |
| blitz | 328.1 | **258.6** | 247.1 | −21% | +0.1 |
| rapid | 320.6 | **251.0** | 242.6 | −22% | -4.7 |

**Ізотонічну зафіксовано для всіх пулів, а не обрано за меншим MAE.** Зі змішаною моделлю
лінійна підгонка дає менший MAE в усіх трьох пулах, але лише на 2–4% вихідної
похибки, і «переможець» слідує за розподілом гравців між блоками перехресної перевірки.
Натомість залишки лінійної підгонки зберігають систематичний вигин у blitz і rapid
(квадратичний член значущий, |t| ≈ 2.3; у bullet — не виражений, t = 0.7), тож припущення
лінійності формі зв'язку загалом не відповідає. Усереднено по пулах
MAE 270.5 (ізотонічна) проти 260.7 (лінійна) — ціна гнучкішого монотонного методу
невелика, а форма залежності ним не нав'язується.

Фінальні функції, підігнані на всіх 108 гравцях кожного пулу, збережені в
`src/ml/models/chesscom_recalibration_{bullet,blitz,rapid}.pkl` і
**автоматично застосовуються в `app.py`**, коли партії отримано з Chess.com.
Для classical функції немає — такого контролю на Chess.com не існує, тож
`app.py` показує прогноз у шкалі Lichess із дисклеймером.

## Відомі обмеження

- **Швидкість аналізу.** Навчальні ознаки пораховано при `time_limit=0.05с` на
  позицію (не фіксована глибина) — неглибокий і трохи шумний аналіз. `app.py`
  (з 14.10.2026) обмежує рушій фіксованими 60 000 вузлів на позицію на одному
  потоці з очищенням хешу перед кожною партією: аналіз детермінований, а бюджет
  підібрано `node_budget.py` так, щоб ознаки найкраще збігалися з навчальними
  (`results/node_budget/`). `synthetic_validation.py` натомість використовує
  фіксовану глибину 12 — глибший і відтворюваніший, але лише для контрольованого
  експерименту, не для продакшн-моделі.
- **Шкала рейтингу — лише Lichess.** Прогноз відповідає рейтинговій шкалі
  Lichess; рейтинги інших платформ систематично відрізняються. Кількісно
  підтверджено в [Зовнішній валідації](#зовнішня-валідація-chesscom) на 324
  гравцях Chess.com: розрив залежить від рівня гри й сягає +372/+303/+274 Elo
  (bullet/blitz/rapid) при 800 Elo, а при 2200 Elo лишається значущим у bullet
  і blitz (у rapid — н/з, p = 0.27). Виправлено калібрувальними функціями для
  трьох пулів (−21…−25% MAE); для classical такого контролю на Chess.com немає.
- **В експериментах час аналізу не фіксовано, тож окремий прогноз там не
  відтворюється точно.** Бюджет рушія для навчальних ознак і контрольної групи
  Lichess заданий часом (0.05 с/позиція), а не глибиною, тож за повторного
  аналізу тих самих партій прогноз коливається на 23–31 Elo у середньому (до 135
  на окремому гравці). Групові оцінки при цьому стійкі: середнє зміщення між
  прогонами змінюється не більш ніж на 2 Elo. Це ~10% від власної похибки моделі
  й пояснює, чому в контрольованих експериментах (`synthetic_*`) використано
  фіксовану глибину 12. Застосунок цієї невизначеності не має: фіксований бюджет
  у 60 000 вузлів дає на тих самих партіях той самий прогноз.
- **Тонкі хвости розподілу залишаються лише в classical.** У bullet, blitz і rapid
  стратифікація заповнює краї шкали: частка партій із рейтингом <800 становить
  11.6/16.5/17.1%, >2300 — 21.1/19.6/12.2% (236–432 гравці на кожен край за
  середнім рейтингом; `data/dataset_<pool>_2k.parquet`, перевірено 12.10.2026).
  У classical краї рідкісні навіть після стратифікації: <800 — 131 партія (1.3%,
  12 гравців), >2300 — 309 партій (3.1%, 38 гравців), тож калібрування на
  екстремумах найменш надійне саме там (магістерська, підрозділ 3.6.4). Це
  властивість самої популяції, яка проявляється ще до відбору: `pool_population.py`
  (скан 400 тис. партій, без жодної фільтрації) показує, що класику грають майже
  виключно гравці середнього рівня — нижче 1000 Elo припадає 2.6%, вище 2200 —
  1.6%, тоді як діапазон 1200–2000 охоплює 83%. Сама класика становить ~0.5% дампу.
- **Поріг «≥8 партій» відсікає більшість гравців.** Колектор бере лише тих, хто
  має щонайменше 8 партій у пулі за місяць. На скані 300 тис. партій це 13.6%
  гравців blitz, які, втім, дають 46.3% партій: кожен третій гравець за місяць
  зіграв рівно одну партію. Модель відтак калібрована на регулярних гравцях, а
  не на всій популяції платформи.
- **Змішаний навчальний набір — компроміс.** Модель тренується на одиничних партіях і
  серіях N ∈ {2, 3, 5, 8} (знахідка 12), тож розподіл входів на інференсі збігається з
  навчальним лише для 1–8 партій; серії одного гравця корельовані між собою
  (GroupKFold прибирає витік між блоками, але не кореляцію рядків усередині блоку).
- **Мультиколінеарність.** Кілька ACPL-похідних ознак сильно корелюють
  (VIF(`acpl`)=44.4, VIF(`avg_move_rank`)=30.8, `results/vif.csv`) — очікувано
  для дерев (XGBoost стійкий до цього для прогнозу), але ускладнює
  інтерпретацію ІНДИВІДУАЛЬНИХ SHAP-внесків корельованих ознак.
- **Правило вибору напряму — компроміс, а не оптимум.** Наївний `argmin`
  відтворюваний (κ=0.31), але не інформативніший за "завжди називай найпоширенішу
  категорію"; нормоване правило вдвічі перевершує цей орієнтир, але його κ падає до
0.06 на 4 партіях. Обрано друге (знахідка 4), бо стабільно повторювана
  неінформативна відповідь для рекомендації нічого не варта — але це вибір, а не
  перевага за всіма критеріями. Шортліст із 3 напрямів частково знімає компроміс.
- **Нормування потребує популяційного довідника.** Один гравець не дає статистик
  свого рівня, тому `shap_reference_<pool>.pkl` рахується наперед на навчальній
  вибірці. Без нього `model.py` відкочується на сирий `argmin` (поле
  `weakness_rule` це показує). Довідник треба перебудовувати після кожного
  перетренування моделі.
- **Детектор слабкості працює лише для частини категорій.** Знахідки 6–9
  дають тришарову картину: `opening_acpl` і `middlegame_acpl` виявляються вже
  першою відповіддю (приріст +0.68 і +0.34 над базовим рівнем); `blunder_rate`
  — лише якщо дивитися три найслабші ознаки (+0.65 при k=3);
  `endgame_acpl`, `conversion_acpl`, `hanging_rate` і `defense_acpl` не
  виявляються на жодній перевіреній глибині й за втричі сильнішого погіршення.
  Причина — домінування ознак за амплітудою внеску плюс колінеарність:
  `opening_acpl` має найбільший `xgb_gain` (0.298) і сильно корелює з рештою
  ACPL-похідних. У поєднанні з Experiment B (знахідка 4) це означає, що
  рекомендації пазлів обґрунтовані для позиційних категорій, а для тактичних
  потребують або показу кількох кандидатів, або ознак із меншим перекриттям.
- **Показники детектора не можна читати без базового рівня.** Детектор має
  власну схильність називати певні ознаки навіть на непогіршених партіях
  (`defense_acpl` — 0.35, `middlegame_acpl` — 0.29). Будь-яка "чутливість"
  без віднімання цього рівня завищена: приклад — Defensive 0.31, що виглядає
  частковим успіхом, а насправді нижче власного базового рівня.

## Встановлення та запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export STOCKFISH_PATH=/opt/homebrew/bin/stockfish   # або де встановлено Stockfish

streamlit run app.py
```

Треновані моделі (`src/ml/models/xgboost_elo_<pool>.json`) уже включені; для
перетренування на нових даних — див. таблицю відтворення результатів вище.

Без встановлення застосунок можна відкрити за адресою
https://bohdanboretskyi-chess-coach.hf.space/. Space збирається з `Dockerfile`
(Stockfish 18, залежності з `requirements-deploy.txt`) і оновлюється командою
`deploy/upload_space.sh bohdanboretskyi/chess-coach`.
