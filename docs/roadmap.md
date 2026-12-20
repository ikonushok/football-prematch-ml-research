# Roadmap полноценного исследования football-prematch-ml-research

> Архивная версия от 17 декабря 2026 года. Действующий документ — [дорожная карта v2](roadmap_v2.md).

## 0. Назначение, область и источники истины

Этот документ заменяет прежний линейный roadmap выполнения тестового задания. Цель — не просто получить модель лучше исходного baseline, а установить, какие источники информации, способы представления футбольного процесса, статистические модели и ML-архитектуры действительно улучшают прогноз четырёх условных математических ожиданий вне обучающей выборки.

Основания: предоставленный аудит E000–E009; предыдущая версия roadmap; [test_assignment.md](test_assignment.md), [data_dictionary.md](data_dictionary.md), [validation_protocol.md](validation_protocol.md), [leakage_audit.md](leakage_audit.md), [methodology.md](methodology.md), [research_report.md](research_report.md), [method_comparison.md](method_comparison.md), [реестр экспериментов](../experiments/experiment_log.csv), [гипотезы](../literature/research_hypotheses.md), [сводка метрик](../experiments/metrics_summary.md), обзоры в `literature/`, [AGENTS.md](../AGENTS.md). Оригинальные требования работодателя имеют приоритет. Обзоры сторонних работ — источник гипотез, а не воспроизведённых результатов на наших данных.

**Задача текущего изменения:** планирование, без изменения реализации и запуска моделей. Все новые ID и численные правила ниже являются предложением к предварительной регистрации, а не фактом выполнения. Исторические результаты сохраняются. Не следует переписывать старые артефакты, чтобы они соответствовали новой методологии.

### 0.1. Исследовательские вопросы

- RQ1. Какова дополнительная предсказательная ценность формы, силы команд и качества соперников по сравнению с агрегатами счёта?
- RQ2. Какой сигнал дают расширенная статистика матчей, календарный контекст и игровые профили, включая различия между голами и угловыми?
- RQ3. Дают ли события каждого из трёх провайдеров независимый устойчивый сигнал; в каких лигах, сезонах и режимах покрытия?
- RQ4. Улучшает ли явное моделирование общего темпа, распределения интенсивности по сторонам и условной дисперсии прогноз count expectations?
- RQ5. Что обусловливает изменение качества: данные, признаки, класс модели, likelihood, настройка, weighting или их взаимодействие?
- RQ6. Сохраняются ли преимущества при изменении временного окна, состава лиг, доступности источников, cold-start и вычислительного бюджета?
- RQ7. Добавляют ли разрешённые внешние данные и ансамблирование независимый сигнал после исследования внутренних данных?

### 0.2. Неподвижные ограничения

- Четыре outputs: `home_goals`, `away_goals`, `home_corners`, `away_corners` за основное время. Прогнозы — неотрицательные конечные ожидания, не округлённые counts и не медианы вместо ожиданий ради MAE.
- `core_matches` задаёт оценочную membership, `open_matches` — каноническая история; один `match_id`, без удвоения core/open. Отдельные валидные target masks; пропуски не нули.
- Для прогноза в `t`: только информация с доказанной или явно оговорённой availability `< t`. Для fit на cutoff T0: availability labels и обучающих данных `< T0`. Batch-before-update при равном kickoff; delayed matches обновляют state лишь после доступности.
- Estimator, preprocessing, параметры рейтингов/GAS, словарь событий, feature selection и ensemble weights заморожены в evaluation interval. Разрешено только детерминированное обновление state завершённых доступных матчей. Никаких `.fit`, `.partial_fit`, переоценки параметров или calibration на evaluation.
- Spring 2026 (01.03–31.05) исключена из разработки и выбора. Окончательный fit — до весеннего cutoff по договору работодателя (`< 2026-03-01 00:00 UTC` и availability gate; сверить оригинал). Spring results могут обновлять state только в разрешённой работодателем последовательной симуляции финального исполнения.
- Bookmaker odds запрещены в любой форме, включая производные и внешние наборы с odds. Same-match statistics/events, итоговые standings, будущие snapshots запрещены.
- CPU-only; финальный clean run ≤6 ч, ≤16 CPU, ≤64 GB RAM. Целевой инженерный запас — ≤3 ч и ориентир ≤48 GB RSS, измеряемые на сопоставимой среде; не выдавать оценку за измерение. Общий бюджет исследования отдельно от ограничения финального исполнения.
- Три ноутбука в локальном проекте — `notebooks/data_audit_v2.ipynb`, неизменяемый `notebooks/take_home.ipynb` и итоговый `notebooks/final_solution_v2.ipynb`. Все исследовательские запуски через `scripts/`, reusable logic — `src/`, тесты — `tests/`, configs — `configs/`. Не добавлять исследовательские notebooks; сохранённый EDA используется как evidence.
- Не менять оригинальные файлы работодателя, не выполнять чужие репозитории и не изучать их datasets. Без Git/push без отдельного разрешения. Финальный обязательный путь без сети; новые зависимости только с обоснованием.

## 1. Цикл I: baseline и исторические контрольные точки — завершён

Сохранить прежние этапы: постановка, обзоры 7 работ и 10 репозиториев, потоковый EDA, воспроизведение E000, создание point-in-time feature layer, baseline ladder и первые ablations. Не считать, что все ветки уже полноценно исследованы.

| ID | Роль | Фактический результат и ограничение |
|---|---|---|
| E000 | Оригинальный baseline работодателя | December воспроизведён; timing risk `shift(1)`, не leakage-safe reference |
| E001 | Единый league-prior reference | F1–F3; сценарий +3 ч |
| E002 / E002S24 | Shrunk expanding team rates | Выбран k=10; +24 ч sensitivity выполнена только для этой ветки |
| E003 | Poisson GLM | Улучшение baseline; совместная латентная attack/defence оценка не подтверждена |
| E004 | Venue/time decay | Выбран decay 90 дней; пространство вариантов ограничено |
| E005 | Poisson GBDT | 52 преимущественно score-based признака; две конфигурации |
| E006 | Первое event ablation | Feed1, top-20 neutral codes; не полный event research |
| E007 | Первая NB2-модель | Отклонена конкретная конфигурация; класс NB не опровергнут |
| E008 | Sequential vs cutoff-frozen state | Не новый кандидат; H09 поддержана сравнением с frozen state |
| E009 | Первый ensemble | Вес E006=0.75; лучший зарегистрированный кандидат цикла I; December проверен однократно |
| E010 | External data | Обязательная ветка отложена; `blocked_source`, не отменена |

По предоставленному аудиту: средний относительный выигрыш E009 против E001 на 10 метриках × 3 folds около 4.59%; E003 — около 4.00%. Это диагностический аргумент в пользу поиска новых источников сигнала, не доказательство предела предсказуемости. December E009 против E000 — около 5.72% среднего снижения 10 ошибок, сравнение с историческим оригиналом, не строгим reference. Источник точных значений — зарегистрированные JSON и CSV; новые метрики здесь не рассчитывались.

EDA зафиксировал 304 330 open matches, 71 724 core matches, 81 столбец open и 328 419 123 события трёх feeds. Это объём доступных данных в снимке, а не число валидных обучающих наблюдений. Ограничения coverage, семантики и publication availability сохраняются.

**Текущий статус:** baseline завершён; исследование продолжается; final notebook не выбран и не должен формироваться до финального gate. Реальные publication timestamps не подтверждены, verdict HOLD нельзя снять по одному улучшению метрик или синтетическим тестам.

## 2. Перерегистрация гипотез

Статус исполнения эксперимента и статус научной гипотезы — разные сущности. Не редактировать прежние результаты; обновить интерпретацию в `literature/research_hypotheses.md` и производных документах.

| ID | Состояние после цикла I | Продолжение / критерий проверки |
|---|---|---|
| H01 Shrinkage | Частично поддержана | E012: multi-horizon, сравнить raw/shrunk, cold-start |
| H02 Attack/defence | Частично проверена | E014–E015: совместная оценка параметров, OOS выигрыш против GLM |
| H03 Boosting | Частично проверена | E026–E027: фиксированные признаки, nested temporal comparison |
| H04 Time decay | Ограниченно проверена | E012: окна, EWMA, отсутствие decay |
| H05 Venue | Поддержана для данной реализации | E012/E014: venue ablation, partial pooling |
| H06 Event signal | Частично проверена | E019–E022: дополнительный сигнал каждого feed и представления |
| H07 Neutral vs semantic | Семантика не подтверждена | E019: проверены кандидаты по корреляциям, подтверждённого mapping нет |
| H08 NB | Неудача одного кандидата | E025: одинаковая модель/признаки, разные likelihoods |
| H09 Sequential state | Поддержана E008 для данной реализации | E011/E015: воспроизводимость, lag sensitivity, frozen parameters |
| H10 Bivariate | Не проверена | E025: independent vs dependent counts; опровергает H10 устойчивый выигрыш expectations/total metrics |
| H11 External data | Обязательная отложенная ветка; odds запрещены | E010: допустимый источник, timestamps, OOS ablation, fallback |
| H12 Ensemble | Частично проверена | E028: complementary OOF errors, выигрыш над лучшим компонентом |
| H13 Opponent adjustment / ratings | Новая | E013/E015: эффект рейтингов при прочих равных |
| H14 Extended match statistics | Новая | E016: xG/shots/style blocks, paired incremental gains |
| H15 Context | Частично проверена | E017: сезонный контекст дал небольшой выигрыш ниже порога |
| H16 Domain adaptation | Частично проверена | E018: open/core training selection и weighting |
| H17 Event structure | Новая | E020/E021: пространственно-временные и последовательностные признаки сверх частот |
| H18 Multi-provider | Новая | E022: дополнительный вклад каждого feed, robustness к missingness |
| H19 Corner mechanisms | Новая | E023/E024: атакующие/защитные факторы и total/share architecture |
| H20 Model/feature interactions | Новая | E026–E027: факторное сравнение feature sets × estimator |
| H21 Robustness and complementarity | Новая | E028–E030: leave-group-out, stability, runtime и итоговая ablation |

Для новых H13–H21 положительный вывод требует заранее определённого paired OOS эффекта на соответствующих метриках, устойчивости между окнами и отсутствия temporal violations. Отсутствие эффекта — не доказательство невозможности при иных данных/моделях. Для H10 направление исходной гипотезы отрицательное: не оправдывает сложность; отсутствие значимого gain не доказывает независимость counts.

## 3. E011 — обязательный диагностический фундамент (Gate G1)

**Приоритет P0.** До E012 запрещено начинать массовый model search. Сначала понять, что действительно делалось и где теряется качество. E011 — диагностический эксперимент, не новый кандидат.

| Подэтап | Действия | Обязательный результат |
|---|---|---|
| E011.A | Инвентаризировать реальный `src/`, `scripts/`, `tests/`, `configs/`, hashes, entrypoints и registry; сверить схемы признаков E003–E009 | Таблица feature lineage, карта «заявлено / реализовано / проверено / неизвестно» |
| E011.B | Проверить формулы и scale team rates/league priors; estimators и objective; E007 alpha vs dispersion; E009 endpoints w=0/w=1 | Unit fixtures, reconciliation report; доказанные исправления получают отдельный ID |
| E011.C | Восстановить per-match F1–F3 predictions для E001, E002, E003, E005, E006, E008 variants, E009 (E004/E007 при наличии runners — также) без retuning | OOF Parquet, hashes masks, сравнение со старыми metrics; при несовпадении объяснение, не перезаписывать оригинал |
| E011.D | Bias, calibration of means, residuals, paired deltas, segment metrics, residual dispersion, prediction compression | Диагностика 4 targets + sums; ranking error segments, confidence intervals |
| E011.E | Train-only coverage и semantics extended stats / feeds, проверка labels 90 min vs ET, missingness, state availability ledger | Матрица применимости каждого поля/источника, тесты L01–L18 по затронутым путям |
| E011.F | Зафиксировать новый протокол, nested folds, hypotheses, holdout eligibility, search budgets, критерии выбора, контрольные точки | Версионированный protocol/config, pre-registration до первого нового кандидата |

Диагностика: по лиге/стране/сезону, месяцу/round, числу исторических игр, cold-start, league transfer, силе соперника, availability/missingness, coverage каждого feed, квантили прогноза. Границы bucket определять на train, минимальный n раскрывать. Сегментация по фактическим результатам допустима только как post-hoc диагностика, не как feature или evaluation filtering. Для калибровки: среднее y vs mean prediction, reliability bins, intercept/slope, bias, variance и conditional deviance; оценка predictive distribution — отдельно от оценки mean.

E009 endpoints: на одних и тех же сохранённых component predictions веса 0/1 обязаны точно воспроизводить компоненты (предварительно фиксировать допуск машинной точности); различие между independent refit и saved prediction отдельно. E007: проверить, является ли alpha фиксированным, оценённым либо диагностическим. E003/E014: единицы измерения и normalization attack/defence rates, identification constraints. E000 не переписывать.

Для каждого feature source ledger: physical column, meaning/confidence, match-level scope, regular-time/ET, source timestamp, availability basis, permitted cutoff, lag, join keys, missing handling, owner/test, status. Факт `event_time` не является publication time. +3h/+24h — scenarios, не SLA. Не использовать неполный event summary из будущего: учитывать все составляющие, допустимую полноту и фактическую/консервативную availability, при невозможности — exclude либо явно scenario-only.

**G1:** OOF и diagnostics воспроизводимы либо невозможность зафиксирована с причиной и новой контрольной точкой; маски совпадают; все новые эксперименты имеют зарегистрированный протокол. Leakage reviewer выдаёт статус по каждому затронутому L01–L18; источник с HOLD не допускается в строгую ветку. Сценарные исследования разрешены только при явно маркированном предположении; решение работодателя/доказанная availability или согласованная консервативная политика требуется до включения. G1 не означает финальный PASS leakage.

### Результат E011

Replay F1–F3 и диагностика завершены. Маски совпали, GBDT имеет небольшие расхождения с историей из-за незафиксированного состояния RNG. Точная историческая последовательность RNG неизвестна. E009/E006 не показал устойчивого выигрыша. См. [выводы](research_report.md#e011--аудит-первого-цикла), [парные сравнения](../experiments/results/E011/paired_macro.json) и [протокол E012](../configs/e011_protocol.json). H2 не признан независимым, temporal HOLD сохраняется.

### Результат E012

Выполнено сравнение expanding GBDT и добавленных сглаженных EWMA 30/90/365 дней с внутренним временным выбором. Score 0,993584 при +3 ч и 0,993195 при +24 ч. Выбраны 90/90/30 дней. Оба сценария прошли зарегистрированный численный gate. См. [выводы](research_report.md) и [E012](../experiments/results/E012/run_status.json). Остальные варианты окон, venue и volatility из полного плана E012 не проверены. Контроль E012A со сглаженным expanding выполнен. EWMA выиграла, при этом decay меняет эффективную силу shrinkage.

### Результат E013

E012A отделил сглаженный expanding от EWMA. E013 проверил фиксированные Elo по исходу и разнице голов поверх EWMA90. Margin Elo дал score 0,997162, комбинация 0,997143. Дополнительный выигрыш комбинации не подтверждён парным сравнением. Для дальнейшей проверки выбран margin Elo. Pi/Berrar и перенос между лигами остаются открытыми. [Выводы](research_report.md).

### Результат E014

E014R1: статический структурный Poisson с ridge=20 не прошёл screening. Лучший decay 365 дал score 1,021900 к E013. Первый запуск E014 завершился на лимите итераций; масштабирование координат устранило проблему. Динамические эффекты остаются предметом E015. [Выводы](research_report.md).

### Результат E015

E015R1: лучший score GBDT со score-driven состояниями 0,997802 к E013. Порог 0,9975 не достигнут. Прямой динамический прогноз чувствителен к шагу обновления. Параметры не оценивались, полноценная state-space модель остаётся открытой. Следующая ветка E016 исследует расширенную статистику. [Выводы](research_report.md).

### Результат E016

E016R1 проверил истории xg, shots/sot и объединённый блок с poss/bigc при фиксированном EWMA90. Лучший объединённый блок дал 0,996554 к E013 и 0,997982 к контролю покрытия. Порог 0,9975 относительно обоих контролей не достигнут. Следующая ветка E017 исследует контекст. [Выводы](research_report.md).

### Результат E017

Календарь, сезонные показатели и личные встречи проверены отдельно и вместе. Лучший сезонный блок дал score 0,998130 к E013, порог 0,9975 не достигнут. Официальные таблицы и устойчивость по группам покрытия отдельно не проверены. Следующая ветка E018 сравнит обучение на core/open. [Выводы](research_report.md).

### Дополнение E017B

Проверены ранговый proxy, сила недавних соперников и сценарий номера тура. Лучший score 0,997579 к E013, порог 0,9975 не достигнут. Разрезы по лигам, истории и покрытию сохранены. Для новых команд выборка мала. Официальные таблицы, тип соревнования и перенос между лигами остаются неподтверждёнными. Следующая ветка E018 исследует обучение core/open. [Выводы](research_report.md).

### Результат E018

Открытая выборка точно воспроизвела E013. Core-only обучение и веса не улучшили общий результат. Смесь core/open с весами по лиге дала score 0,999569, порог 0,9975 не достигнут. Кривые обучения и ошибки по группам сохранены. E013 остаётся reference. Следующая ветка E019 изучит представления событий. [Выводы](research_report.md).

### Результат E019

Проверены нейтральные словари трёх feeds. Лучший вариант Feed1 с минимумом 500 матчей дал score 0,998073 к E013, порог 0,9975 не достигнут. Feed2 и Feed3 не имели истории для обучения на F1, использован E013. Значения кодов и время публикации не подтверждены. Следующая ветка E020 проверяет время и доступные зоны. [Выводы](research_report.md).

### Результат E020

Временные признаки Feed1 дали score 0,999395 к E013 и 0,999848 к частотному контролю. Зоны и взаимодействия порог не прошли. Feed2/3 проверены без зон. Следующая ветка E021 исследует последовательности с учётом временных ties. [Выводы](research_report.md).

### Результат E021

Лучший Feed1 bigrams дал score 0,999078 к E013 и 0,999683 к частотно-временному контролю. Порог не достигнут. Следующая ветка E022 проверит объединение провайдеров. [Выводы](research_report.md).

### Результат E022

Лучшее объединение — равное среднее доступных одиночных моделей. Score 0,999346 к E013 и 0,999951 к лучшему Feed1; порог не достигнут. Отключение Feed1 ухудшило score до 1,000598 к late fusion. Следующая ветка E023 исследует угловые. [Выводы](research_report.md).

### Результат E023

Поправка угловых на предматчевую силу соперника дала score 0,999167 к E013. Порог не достигнут. Следующая ветка E024 проверит total/share. [Выводы](research_report.md).

### Результат E024

Модель total/share с GBDT доли дала score 1,000693 к E013. Независимые модели сохранили преимущество. Следующая ветка E025 проверит распределения и зависимость. [Выводы](research_report.md).

### Результат E025

NB2 не прошёл порог по средним. Beta-binomial улучшил joint likelihood при фиксированных средних. Следующая ветка E026 сравнит семейства моделей. [Выводы](research_report.md).

### Результат E026 и E026B

Сравнение фиксированных конфигураций не выявило кандидата, прошедшего порог. Rich HistGBDT дал score 0,999949, GAM — 0,999753 к E013. Следующий этап E027 — временная оптимизация выбранных семейств. [Выводы](research_report.md).

### Результат E027

Временной поиск выбрал CatBoost на всех фолдах. Внешний score 1,000011 к E013, порог не достигнут. Следующая ветка E028 проверит остаточное обучение и ансамбли. [Выводы](research_report.md).

### Результат E028

Ансамбль с весами по целям дал score 0,998414 к E013. Порог 0,9975 не достигнут. Следующая обязательная ветка E010 проверит допустимость внешних данных до фиксации модели. [Выводы](research_report.md).

## 4. Протокол второго цикла: фиксированные сравнения и новая проверка

### 4.1. Временная схема (UTC, правая граница исключена)

| Область | Интервал | Роль во втором цикле |
|---|---|---|
| F1 | 2025-03-01 — 2025-06-01 | Development outer replay |
| F2 | 2025-06-01 — 2025-09-01 | Development outer replay |
| F3 | 2025-09-01 — 2025-12-01 | Development outer replay |
| December H | 2025-12-01 — 2026-01-01 | Уже раскрытый исторический benchmark E000/E009; не новый holdout, не tuning |
| H2, условно | 2026-01-01 — 2026-03-01 | Потенциальный новый locked holdout, только после проверки истории доступа и пригодности |
| Spring | 2026-03-01 — 2026-06-01 | Исключительно employer evaluation |

Для outer fold все fit, HPO, selection, imputation, mapping, weights, calibration производятся внутри его прошлого. Предлагаемые inner rolling validation windows: для F1 три месяца 2024-12, 2025-01, 2025-02; для F2 — 2025-03,04,05; для F3 — 2025-06,07,08. В каждом inner fold отдельный cutoff, expanding history, availability gate и frozen estimator. До фиксации проверить размеры, targets/coverage и chronology; если недостаточно — утвердить иной одинаковый алгоритм построения inner windows до просмотра новых метрик. В inner fit не допускаются данные outer validation. Исторический F1–F3 использовался многократно, поэтому outer metrics — development evidence, не независимое подтверждение. Для финальной настройки locked candidate после выбора архитектуры применять только утверждённые development окна; H2 никогда не используется для HPO или отбора.

**H2 eligibility:** январь–февраль упоминаются в EDA (структура, диапазоны), поэтому нельзя заявлять, что это полностью невидимые данные. E011 проверяет журналы, configs, код, notebook outputs и историю решений: не использовались ли outcome-derived diagnostics этих месяцев, predictions, ошибки и распределения targets для выбора методов. Если только структурный EDA не влиял на model choice, можно заранее документировать статус «locked для model evaluation» с оговоркой; если имел место label-informed выбор или происхождение данных неясно — H2 не признавать независимым. Не переносить выбор на spring. При отсутствии допустимого H2 — внешний валидный до-cutoff период только если реально существует и подтверждён; иначе честно зафиксировать отсутствие независимого holdout и оставить employer spring единственной внешней проверкой. Не выдумывать тестовые данные.

При допустимом H2: зафиксировать список единственного final candidate и заранее оговорённых контрольных references, code/config/feature schema/hyperparameters hashes, fit cutoff 2026-01-01, masks и report contract. Разрешено fit на доступной к cutoff December истории без оценочного tuning. В H2 один chronological replay с frozen parameters; предыдущие H2 outcomes лишь обновляют state. Результат вскрывается однократно после lock, без корректировки весов/архитектуры по score. Неудача — отчёт, не перебор на H2. Любая материальная смена после раскрытия требует новой регистрации и независимого периода, если он имеется. Финальный refit на всей разрешённой истории до весеннего cutoff — заранее предусмотренная процедура, не tuning по H2.

### 4.2. Метрики и контрольные точки

Официальные 10 метрик неизменны: 4 side MAE, 2 MAE сумм, 4 side Poisson deviance с общей epsilon 1e-9; clip events логировать. Суммы всегда из side expectations (E024 моделирует сумму внутренне, но outputs согласованы). Mask для каждой метрики — фиксированные valid core IDs, total = intersection side masks. Predict все core IDs, не удалять матчи по coverage или трудности. Сохранять n и SHA-256 отсортированных IDs. Сравнение на coverage-intersection допустимо только дополнительно, вместе с full-mask result.

- R0 = E001: общий reference для сопоставления всех branches. R1 = E003/E005: статистический/ML comparator для feature experiments (точная версия до запуска). R2 = E009: incumbent первого цикла. Если доказана ошибка реализации, зарегистрировать исправленный reference отдельным ID, переоценить affected comparisons на тех же masks; старую историю оставить.
- S(C,R) = mean по F1–F3 от mean по 10 метрикам отношения loss(C)/loss(R); равный вес folds и метрик. G=100×(1−S)%, положительное улучшение. Reference с нулевой loss требует заранее согласованного правила; не менять epsilon или weights по результату. Для goals-only/corners-only заранее фиксировать family score из 5 соответствующих метрик, а остальные outputs оставить контрольными; полные 10 метрик показывать всегда.
- Для feature ablation фиксировать estimator, preprocessing protocol, training sample и HPO budget. Для model ablation — features, data/masks и search budget. При необходимости сравнить взаимодействия factorial design; не приписывать весь эффект единственному компоненту при одновременной смене факторов.
- Дополнительно: signed bias, conditional residual dispersion, calibration of means, league/time/cold-start/coverage segmentation, data/learning curves, runtime/RSS, paired error correlation, feature group ablation. NLL/proper scoring/interval coverage для count distributions — вспомогательные, не заменяют employer metrics. MAE-оптимальный прогноз может быть медианой; такие варианты не выдавать за expectation без обоснования.

### 4.3. Критерии принятия (проектное предложение, утвердить в E011.F)

Не ретроспективно применять их к E000–E009. Для всех сравнений hard gates: корректный temporal contract, finite nonnegative outputs, одинаковые masks, reproducible config, no evaluation fit, отсутствие известной критической утечки.

| Уровень | Правило / решение |
|---|---|
| Screening | S<1 в целом, не менее 2/3 folds лучше reference, ухудшение любой отдельной метрики в fold не более 5%; соответствует первому циклу. Допустимо отправить на уточнение, не заявлять доказанный gain |
| Confirmatory development | Предлагаемый минимальный эффект: G≥0.25% на заранее указанном global/family score, не менее 2/3 folds лучше, paired block-bootstrap 95% CI улучшения выше 0; прежний 5% guardrail для всех fold metrics сохраняется |
| Small but stable | 0<G<0.25% при CI выше 0 — измеримый, но ниже практического ориентира; не включать автоматически. Допустимо как дешёвый компонент при заранее зарегистрированном интеграционном тесте |
| Inconclusive | CI пересекает 0 или нестабильный знак; нельзя объявлять гипотезу подтверждённой или окончательно опровергнутой |
| Reject candidate | Нет устойчивого gain, нарушены guardrails, complexity/runtime disproportionate; отвергается реализация, не весь метод |
| Blocked | Availability/schema/semantics/ресурсный контракт не выполнен, не сравнивать как отрицательный ML результат |

0.25%, 95% и bootstrap settings — предложенные исследовательские пороги, не требования работодателя и не эмпирически доказанная business utility. E011 может обосновать другие до запуска E012, затем заморозить. При прочих равных выбирать более простой и быстрый вариант. Для малых групп не делать сильных выводов: показывать n и интервалы, предлагать n≥200 для самостоятельного segment claim, мелкие группы объединять по заранее заданному правилу; больших ухудшений в крупных лигах не скрывать macro score. Если новое направление улучшает family score, но ухудшает другое, проверить независимую per-target интеграцию и guardrails, а не менять weights после просмотра.

### 4.4. Uncertainty, множественный поиск и reproducibility

Сохранять paired per-match losses (или y и mu для восстановления), а не только macro JSON. Bootstrap с совместным ресэмплированием матчей по календарным блокам внутри fold: проектный default 7 суток, sensitivity 14/28 суток, 2000 повторов, seed 42, без пересечения границ folds; альтернативно league/round cluster sensitivity. На каждой реплике заново вычислять ratios и macro score, сохраняя masks и pairing, не ресэмплировать home/away независимо. Если блоков мало — оговорить низкую точность; повторная встречаемость команд не полностью устраняется блоками, интервалы условные. Для небольшого заранее зарегистрированного набора confirmatory hypotheses применять Holm correction к соответствующим тестам либо simultaneous CI; exploratory grid и feature scans маркировать как exploratory. Отдельно раскрывать адаптивный selection bias F1–F3, даже при CI. Сильные утверждения требуют H2, если доступен.

Seeds: 42 основной, 7 и 123 для shortlisted stochastic models; не выбирать seed по score. Хранить git-independent hashes исходных файлов/configs, versions, dataset fingerprints, cutoff, masks, trial budget, stop rule, logs, peak RSS, wall time, CPU/thread cap, runner command. OOF rows: experiment/variant/fold/match_id/kickoff/league/season, y и mu по 4 targets, valid masks, baseline pairing key, coverage и диагностические buckets. Данные не публиковать, private holdout хранить отдельно. Регистрация любой попытки, включая неудачный запуск и отрицательный результат; пустые метрики ≠ ноль.

## 5. Цикл II — исследование источников сигнала и структуры моделей

Каждый ID ниже — отдельное семейство контролируемых экспериментов, а не одна модель или обязательное принятие кандидата. Варианты регистрировать под уникальными variant IDs (например, `E013.elo`, `E013.pi`); если существующий registry требует отдельных ID, согласовать суффиксы перед запуском. P0 — обязательный фундамент/контроль; P1 — высокий приоритет исследовательской проверки; P2 — исследование при выполненных prerequisites, не автоматическое включение в pipeline. Отрицательный первый вариант не закрывает всё семейство; остановка требует причины и границ сделанного вывода.

### 5.1. Ветка A: Team strength, динамика и opponent adjustment (E012–E015)

**RQ1; H01/H02/H04/H05/H09/H13.** Литературные основания: Dixon–Coles, Koopman–Lit, Hubáček, Yeung; `penaltyblog`. Проверить силу команды отдельно от сырых исторических результатов.

| ID | Проверяемые альтернативы | Контроль и evidence |
|---|---|---|
| E012 (P1) Multi-horizon form | Expanding, последние 3/5/10/20 матчей, окна 30/90/180/365 дней, EWMA half-life 30/60/90/180/365, for/against, venue, league shrinkage, volatility, trends, sample sizes, history age | E002/E004 и E005 с одинаковым learner; raw vs shrunk, one vs multi-horizon, no-venue/no-decay; fold/target gain и cold-start |
| E013 (P1) Dynamic ratings | Elo (win/draw/loss, home advantage, margin-of-victory как вариант), pi-ratings, Berrar attack/defence; опционально PageRank на train-only/available graph; score-based и corner-specific ratings как разные состояния | E012 без рейтингов vs отдельные рейтинги vs их комбинация; shared learner; train-local update parameters, trajectories, predictive contribution, promotion/transfer behavior |
| E014 (P1) Structural count model | Joint penalized Poisson attack/defence team effects, league/season intercepts, home advantage, partial pooling, time-weighted likelihood; Dixon–Coles correction для голов как отдельный вариант | E003 на тех же masks; independent structural Poisson vs GLM on rates; отдельно likelihood correction; идентификация, convergence, cold-start, league stability |
| E015 (P1) Dynamic latent states | Opponent-adjusted residual rates, deterministic innovations, GAS/score-driven attack/defence; dynamic Poisson и simplified state-space при возможности CPU; сравнить fixed-strength, EWMA и dynamic state | E014 static vs dynamic при одинаковой информации; no-update ablation, timing tests, estimated update coefficients frozen, distribution of innovations |

Структурная постановка (пример, не утверждение о коде E003):

```text
log(mu_home) = intercept_league + home_advantage_league + attack_home - defence_away
log(mu_away) = intercept_league + attack_away - defence_home
```

При `defence` в значении защитной силы используется минус; явно фиксировать конвенцию. Для другой параметризации знак может быть иным. Нужны identifiability (sum-to-zero или reference constraint), нормализованные league ratios, регуляризация малых выборок, отдельные голевые и corner states, fallback для неизвестных команд. Не перемножать абсолютные rates и league mean без размерностного обоснования. Dixon–Coles не использовать для угловых по аналогии без теста; при моделировании goals distribution корректно вычислять conditional means.

GAS: обновлять латентное состояние через scaled score условной log-likelihood, используя prematch prediction завершившегося матча; parameters/initialization fitted до cutoff. Для матчей, результат которых приходит с задержкой, сохранять prematch inputs/state snapshot и детерминированный порядок availability updates; simultaneous updates должны быть независимы от произвольного row order. Обновление рейтинга — feature state, не online refit estimator. Проверить перенос между лигами, partial pooling, отсутствие глобального графа с будущими рёбрами.

**Gate G2A:** измерены вклады form/rating/structural/dynamic components на общих масках; лучшие отдельные варианты и причины отказа от остальных зарегистрированы. Если ratings не улучшают E005, проверить качество state initialization/opponent correction и coverage прежде, чем отвергать семейство. Не продолжать усложнение без сигнала.

### 5.2. Ветка B: Extended match statistics, context и domain adaptation (E016–E018)

**RQ2/RQ6; H14–H16.** E005 зарегистрировал преимущественно 52 score-based features; расширенные stats не следует считать уже исследованными. Проверить все физические семейства из data dictionary, но не использовать неподтверждённую семантику в содержательных выводах.

| ID | План контролируемых вариантов | Результат |
|---|---|---|
| E016 (P1) Match statistics | A: xG-поля и shots; B: `sot`, `soff`, `sblk`, `sbox`, chance-related; C: possession/passes/territorial/cross-related; D: defensive/disciplines, keeper, errors; E: ratios и interaction features, подтверждённые семантически | Матрица coverage × league × season, отдельные blocks, union, leave-one-group-out, conditional incremental gain сверх score-only и rating-only; goal vs corner impact |
| E017 (P1) Context | Rest days, recent fixture density, schedule gaps, venue transitions, season/round/league type, reconstruct standings, table gap, strength of recent opposition, head-to-head с shrinkage, competition transfer | No-context vs blocks на фиксированном estimator; cold-start и low-coverage robustness; не использовать будущие расписания без snapshot |
| E018 (P1) Core/open adaptation | 1) fit all valid open; 2) fit historical core; 3) open history для features + core-only estimator; 4) league/coverage-aware sample weighting; 5) partial pooling/transfer learning без evaluation labels | Одинаковые eval masks и feature history, estimator sample меняется отдельно; source shift diagnostics, learning curves, weights/ESS, errors по league/coverage |

E016: примеры физических столбцов `xg_h/a`, `shots_h/a`, `sot_h/a`, `sblk_h/a`, `poss_h/a`, `pas_h/a`, `apas_h/a`, `f3e_h/a`, `tbox_h/a`, `acrs_h/a`, `sav_h/a`, `tack_h/a`, `intc_h/a`, `clr_h/a`, `nsh`, `nxg`, `sxg`, `snpxg`, `sxgot`, `ssot`. Эти сокращения являются физическими именами, а не доказанной расшифровкой. Проверить единицы, пропуски, согласованность home/away, определения, ET и availability; неизвестные поля — neutral names только при допустимом scope, иначе exclude. `corn_h/a` не заменяют `_corners_90`. Для каждого допустимого показателя: lagged for/against, volume/rate, multi-horizon, opponent-adjusted residual, trend/variance, shrinkage, counts и freshness. Примеры ratios после семантической проверки: xG/shot, shots on target/shot, blocked shots/shot, goals/xG, corners per attacking volume. Train-only smoothing, zero denominator и missing policies; не считать неизвестный показатель нулём. Не использовать сам current-match xG, extra_time и любые same-match stats.

E017: расчёт дней отдыха и календаря только из известных на t матчей; если реальные pre-match schedules недоступны, не реконструировать из будущих матчей. Standings онлайн только по completed available results, с проверкой правил соревнования, сезона и очков; если правила неизвестны — нейтральные накопленные показатели, не называть официальной таблицей. Categorical encodings для team/league/season обучать fold-local; target encoding только time-safe, без same-row targets; unseen category fallback. Не предполагать информацию о травмах, составах или нейтральном поле без источника.

E018: development coverage угловых 98.9% в core vs 59.0% в open (EDA). Проверить label missingness mechanism, covariate shift, распределения league/season/target availability. Веса строить на train data и известных prematch covariates, без evaluation labels и future membership; ограничить экстремальные weights и измерить effective sample size. Для каждой training policy сообщать n по target, n leagues, overlap, compute, change in distribution. Нельзя считать отсутствие угловых нулём. При необходимости совместно исследовать core-only vs open+core features, но изолировать эффект feature history и estimator sample.

**Gate G2B:** есть сравнение score-only, rating-only additions, stat/context additions и их объединения; зафиксирован вклад групп и training population. Нельзя утверждать, что всё open полезно лишь по размеру выборки. Допустимые blocks переходят в общий feature store; заблокированные источники остаются отдельной scenario веткой.

### 5.3. Ветка C: полноценное event research (E019–E022)

**RQ3; H06/H07/H17/H18.** По EDA/аудиту: Feed1 233 320 008 событий и 177 кодов; Feed2 81 784 014 / 65; Feed3 13 315 101 / 156. E006 использовал 20 частых кодов только Feed1. Учитывать физические ограничения: Feed1 — zone присутствует, 17 кодов зон по аудиту, `period` и `seq` отсутствуют; Feed2 — `zone` и `period` отсутствуют; Feed3 — `zone` отсутствует, `period` доступен по схеме. Физическая nullable schema и фактическое заполнение проверяются отдельно. Не переносить ontology Wyscout или одного провайдера на другого.

| ID | Исследование | Контроль / доказательство |
|---|---|---|
| E019 (P1) Code inventory & reverse engineering | Per-feed code/side coverage, duplicates, co-occurrence, time order, устойчивость по league/season, статистическая идентификация candidate semantics через завершённые train matches и известные counts; neutral vocabulary: top-k, min support, all supported codes + regularization, MI/conditional importance | Reproduce E006 style, per-feed neutral profiles, train-only mapping vs proven semantic groups; codebook с confidence/uncertainty; held-back inner windows |
| E020 (P1) Spatial & temporal | Feed1 neutral zones, code×zone, zone entropy/transitions; minute/phase histograms, intervals, burstiness, rates, pace; отдельно directional/attacking-third metrics только при доказанной ориентации; Feed2/3 temporal features where available | Frequency baseline vs time block vs zone block vs interactions; coverage and stability; не создавать spatial features для feeds без zone |
| E021 (P1) Sequences & style | Event n-grams (2/3), transition matrices, tempo, time gaps, repeat motifs, transition entropy, low-dimensional team-style clusters/embeddings; possession chains или game-state split только если доказана идентификация | Neutral frequency + temporal vs sequence block; compare counts/rates vs train-only compression; OOS stability; порядок событий, tie handling, side/period boundaries |
| E022 (P1) Multi-provider fusion | A: Feed1-only; B: Feed2-only; C: Feed3-only; pairwise unions; all providers; provider-specific encoders, late fusion, missingness indicators, fallback | Full core masks + matched common-coverage diagnostics; add-one/drop-one provider, leave-provider-out stress, model without feeds, overlap/disagreement |

**E019 — не угадывание названий.** Статистическое совпадение частоты с goals/corners — только кандидат на интерпретацию, не доказательство семантики. Требуются повторяемые correspondence patterns, temporality/side consistency, независимая проверка на inner temporal slices и отсутствие конкурирующего объяснения. При недостаточных доказательствах сохранять `feed1_event_X` и нейтральную группировку. Feature screening по residual gains/MI только с past train labels и nested validation; частота и стабильность словаря не равны predictive utility. Проверить min support 100/500/1000 matches и top-k 20/50/100/все допустимые как bounded variants; точную сетку зафиксировать после train-only inventory.

**E020/E021 — порядок и доступность.** Перед агрегацией проверять timestamp ties, monotonicity, minute parsing, period/ET scope, side validity и seq availability. Если Feed1 sequence невозможно однозначно восстановить из timestamps, применять order-invariant представление для ties или отказаться от точной последовательности; не имитировать отсутствующий seq. Исторический game state (например, leading/trailing) допустим только после достоверного восстановления и только для уже доступных прошлых матчей. Не называть зоны флангами/штрафной без evidence. Оценивать изменение features по календарным периодам/coverage; не использовать глобальные future codebooks.

**Инженерный pipeline для events.** Не материализовать 328 млн строк в RAM и не сканировать весь raw feed отдельно для каждой модели. Arrow/Parquet batch scan с projection и development cutoff, partitioning по provider/date или match buckets после оценки I/O, компактные match-side summaries, sparse count/transition features, chunked aggregation, контролируемый cache. Raw-to-neutral summary без fitted mapping может переиспользоваться только при сохранении lineage, match availability, cutoff isolation и отсутствии доступа к запрещённым периодам; словари, rare thresholds, embeddings и group mapping — fold-specific. Cache key включает source hash, transformation version, cutoff, availability policy и schema. Cache invalidation и no-future tests обязательны. Собирать runtime/RSS/disk, а не создавать новый cache на каждую HPO попытку. Никаких внешних datasets для расшифровки. При низком coverage прогноз на всех core IDs через no-event backbone; отсутствующий provider не равен отсутствию событий. Не суммировать повторные описания одного матча разных провайдеров как независимые события.

**Gate G2C:** исследованы все три providers либо для каждого зафиксирован конкретный blocker; проверены хотя бы neutral frequency, temporal и, где физически возможно, spatial/sequence alternatives; оценена complementary value против E006 и лучшего безопасного backbone. Сценарный event gain не является основанием для строгого final pipeline при HOLD publication availability. Полное семантическое декодирование не обязательный критерий успеха, но исследование и его границы — обязательны.

### 5.4. Ветка D: специализированное прогнозирование угловых и count distributions (E023–E025)

**RQ4; H08/H10/H19.** EDA variance/mean примерно 1.63/1.60 для home/away corners и 1.15/1.15 для goals. Безусловная сверхдисперсия не доказывает остаточную conditional overdispersion после учёта covariates. Yip, Koopman–Lit, `sport-prediction`, `futbol_corners_forecast`: основания для проверки, не гарантии прироста.

| ID | Варианты | Критерий |
|---|---|---|
| E023 (P1) Corner-specific features | Corner-for/against ratings, opponent-adjusted corner creation/concession; подтверждённые shot volume, blocked shots, territorial/flank/cross proxies; pace, dominance, possession/style matchup, historical score-state tendencies if proven; separate horizons/venue | Corner-specific vs common features, fixed learner, corner family score и bias по темпу/силе; не ухудшать goal predictions |
| E024 (P1) Total intensity + side share | Independent side counts; total intensity T + share p; alternative common tempo/dominance parametrization, shared side model | Одинаковые inputs/targets/masks; проверить total MAE, side MAE/deviance, coherence, share calibration; goals — optional аналог после corners |
| E025 (P2) Distribution/dependence | Poisson vs NB2 при одинаковом GLM/features, static vs covariate-dependent dispersion при достаточной идентификации; geometric/compound Poisson; independent vs bivariate Poisson и conditional total/share (binomial/beta-binomial); NB boosting только с проверенной реализацией | Сначала train conditional dispersion; сравнить means на employer metrics и отдельно likelihood, calibration, convergence, runtime; факторное разделение class vs loss |

E024: `mu_H = T(x) * p(x)`, `mu_A = T(x) * (1-p(x))`, T>=0, 0<=p<=1. T — conditional expected total; для точной интерпретации p требуется ratio of expected side count to expected total, а не просто средняя доля по матчам. Предпочтительный тест: conditional allocation model на observed home/away counts с total-weighted binomial objective, отдельно count regression для T; total=0 обрабатывается без деления на ноль, zero-total rows участвуют в T fit. Проверить joint conditional assumptions; если T и share зависят друг от друга сильнее, проверить совместную параметризацию. На inference ни фактический T, ни actual share не известны. Суммы outputs должны совпадать с T численно; side losses считаются на исходных masks. Дополнительно сравнить error total vs difference для понимания механизмов (difference не employer metric).

E025: пересмотреть NB alpha E007; оценивать dispersion только из training data с тем же mean model и проводить sensitivity. Сопоставлять Poisson GLM/NB GLM, structural Poisson/structural NB, а не NB GLM vs Poisson GBDT как чистый loss experiment. Проверить предел NB alpha→0 и compound Poisson expectation formulas; тесты на finite means, convergence и идентифицируемость. Bivariate Poisson с общей count-компонентой допускает только неотрицательную covariance; для других зависимостей рассмотреть conditional total/share. Joint likelihood improvement без выигрыша в conditional expectations не является основанием для усложнения финальной модели. Если distribution branch не улучшает predictions, полезным результатом остаётся честно ограниченное заключение и диагностика.

**Gate G2D:** corner-specific signal и total/share проверены независимо; H08/H10 имеют отдельные controlled tests или конкретный blocker. Все выбранные side expectations сохраняют output contract.

## 6. Цикл III — model selection, optimization, ensemble (E026–E028)

Не начинать масштабное HPO до получения evidence G2A–G2D. Если ветки работают последовательно, использовать их результаты без автоматической замены общего reference. Для интеграции оценивать incremental value сверх лучшего доступного feature set, а не только сверх слабого score-only.

| ID | Исследовательский дизайн | Артефакты |
|---|---|---|
| E026 (P1) Model families | Poisson GLM и structural count reference; sklearn HistGBDT (E005); LightGBM Poisson, CatBoost Poisson, XGBoost `count:poisson`; GAM и hierarchical GLM; Tweedie как отдельный objective с корректным mean; shared side model (symmetry); CPU multi-task MLP как bounded exploratory branch, только если сильные tabular methods закрыты | Factorial feature-set × learner matrix, identical outer masks, comparable inner tuning budgets, calibration, inference/fit cost |
| E027 (P1) Temporal HPO | Bounded randomized/conditional search, inner rolling windows, early stopping only inner validation, shortlist re-evaluation on all outer folds; data size and learning curves | Trial history, search spaces, inner/outer scores, seeds, runtime, best params, selected frozen specification |
| E028 (P1) Residual learning & diverse ensemble | Structural offset/residual boosting; target-specific blend, nonnegative normalized weights; stacking trained on chronological inner OOF; candidates from distinct rating/stat/event/corner components | Residual/loss correlations, component complementarity, uniform vs tuned weights, leave-one-component-out, endpoint reproduction, gains vs best single and E009 |

### 6.1. Сравнение моделей, а не механический перебор алгоритмов

Предлагаемая feature matrix: F0 = старый score-only; F1* = расширенный score/rating; F2* = F1* + validated stats/context; F3* = F2* + validated event blocks; C* = отдельный corner set. Звёздочка означает feature set, не temporal fold F1–F3. Вначале общие F0/F2* на 3–4 model families; затем shortlisted learner на F1*/F3*/C*, add-one и leave-group-out. Полный Cartesian product не обязателен, но минимальные контролируемые comparisons обязательны. Separate side estimators vs stacked home/away perspective: не удваивать independent sample size в выводах, pairing всегда по match_id. Учитывать categorical IDs, unseen teams и time-safe encoding; проверить CatBoost ordered statistics в хронологическом режиме, а при невозможности гарантировать timing — отключить unsafe encodings.

Для residual learning: `log(mu) = log(mu_structural) + f(x)` или корректный multiplicative positive correction, structural training predictions должны быть point-in-time / chronological out-of-fold там, где используются в качестве входов second-stage. Не подавать in-sample fitted targets как leakage-free features. Stacking: meta-learner получает только OOF base predictions из inner history, затем full base refit на разрешённой истории и frozen inference. Outer fold predictions не используются для настройки его собственных weights. Ensemble loss correlations рассчитывать по target и paired match IDs, не по трём macro scores; разнородность сама по себе не доказательство gain. Веса по target, coherence total outputs, отсутствие тестового refit.

### 6.2. Вычислительная стратегия

Проектные ориентиры, уточнить в E011 до запуска: screening 8–12 конфигураций на family на внутренних окнах; полноценный HPO 25–50 trials для 2–3 лучших model families, условные spaces для depth/leaves, min child/leaf, learning rate, estimators, row/column sampling, regularization; бюджеты в CPU-hours фиксировать отдельно. Для stochastic shortlist 3 seeds. Использовать early stopping без outer labels, cached feature matrices и контролируемое число threads. При необходимости уменьшать бюджет одинаковым заранее определённым способом, записывать это как ограничение исследованного пространства. Не считать 50 trials обязательной нормой и не увеличивать бюджет бесконечно ради 0.01% gain.

Допустимо дешёвое внутреннее screening на части ранней истории, если отбор не основан на outer/holdout labels и финальная оценка всегда на полном фиксированном fold. При learning curves сравнить разные размеры train history и core/open policy, не уменьшать eval set. Не запускать сразу все эксперименты; после каждого inspected result принимать решение, следующая ветка должна иметь научную мотивацию. Сначала короткие unit/smoke tests, затем полный зарегистрированный run. Прогресс-лог по этапам, checkpoint между folds/trials, resumable execution только при matching hashes. Не зависать в бесконечном поиске, сообщать runtime/blocker, не выдавать незавершённый run за выполненный.

**Gate G3:** контролируемое сравнение нескольких семейств моделей и содержательный inner HPO, независимые diagnostics; лучшая одиночная модель и разнообразный ensemble сравниваются на тех же масках, final shortlist заморожен для E010/integration. Более сложная модель не обязательна к принятию; при отсутствии gain сохранить простой вариант.

## 7. E010 — обязательная отложенная ветка внешних данных

Не перенумеровывать E010 и не превращать её в необязательную. Запуск после основных внутренних веток (по текущему решению пользователя — позже); до окончательного model lock. Исследовательская обязанность означает выполнить source research и, при наличии допустимого источника, controlled ablation; она не означает принудительно включить внешние данные в final solution.

1. Сформировать список потенциальных открытых источников: исторические lineup/injury snapshots, pre-match team/player ratings, schedule/context, venue/weather forecasts as-issued и другие разрешённые данные. Это гипотезы о доступности, а не подтверждённые источники. Не использовать odds, odds-derived ratings и post-hoc actual weather как pre-match forecast.
2. Для каждого источника: license/terms, coverage, historical snapshot timestamps, publication/revision history, entity matching, timezone, доступность на prediction cutoff, возможность воспроизводимого получения для будущих матчей. Если невозможно доказать as-of availability, источник blocked. Не реконструировать вчерашнее знание по сегодняшнему API.
3. Реализовать downloader при доказанной необходимости, cached versioned snapshot, reproducible mapping, offline fallback, feature-level availability ledger. Не делать сеть обязательной для submission; если cached snapshot не содержит будущих матчей, должен существовать безопасный fallback, совпадающий с протестированным режимом.
4. F1–F3 ablation относительно E009 как исторической контрольной точки и лучшего внутреннего кандидата как primary reference; train-only mapping/HPO, full masks, coverage/latency sensitivity, dependency/network failure tests. Никакого December/H2 tuning.
5. Зафиксировать результат по каждому источнику: tested_supported / tested_no_gain / blocked_source с доказательствами, не смешивать отсутствие доступного источника с отрицательным ML результатом.

**Gate G4:** E010 исследована и документирована. Если никакой допустимый источник не найден после обоснованного поиска, закрывается как исследовательская ветка с `blocked_source` и scope поиска; внешний компонент исключён, отсутствие model ablation явно раскрыто. Оставить неопределённость, если источник ещё не исследован. До G4 final notebook не создавать.

## 8. Цикл IV — интеграция, robustness, независимая проверка и lock

Дополнительные ID E029–E031 предлагаются сверх исходного аудита, чтобы не смешивать интеграционные проверки с HPO, внешними данными и финальным holdout. Зарегистрировать до выполнения, не переписывая E009.

| ID | Назначение | Условие завершения |
|---|---|---|
| E029 (P0) Integrated ablation & robustness | Сравнить E009, best single, diverse ensemble, вариант с E010 если допущен; add/drop one feature group; freeze-state checks; sensitivity +3h/+24h и дополнительные justified conservative delays; no-event/no-stats/no-external fallback; coverage/league/season/cold-start stress | Выбранная конфигурация имеет контролируемый evidence о вкладе блоков, стабильности и рисках; все 10 metrics, paired intervals и resources |
| E030 (P0) Operational qualification & model lock | Повторный запуск selected candidate с зафиксированными params и seeds; verification tests, chronological reproducibility, synthetic output contract, CPU/RSS/disk measurement, offline path; freeze hashes и artifact manifest | Нет known critical leakage или schema errors; availability status согласован; final candidate + fallback заранее зафиксированы до H2 |
| E031 (P0, conditional evaluation) Locked H2 replay | Если eligibility подтверждена в E011, один evaluation run после E030; если нет — `not_applicable_no_independent_holdout`, без просмотра H2 metrics для выбора | H2 result зафиксирован без повторного tuning; либо честно зарегистрировано отсутствие допустимого независимого holdout |

E029: для каждого source block оценивать full candidate и remove-one при одинаковом protocol, отдельно изменение availability assumptions. Сравнить +3h и +24h не только для E002, но и для final-feature branches; при доказанной длительности публикации рассмотреть более консервативный source-specific lag. Feed2/3 имеют late event timestamps по EDA; проверить delayed records и aggregation completeness, не обрезать данные по фактическому future target. Для robustness: отдельные league-level distributions, performance для new teams, short history, train-only time/league transfer, no-provider scenario, missing optional stats, coverage drift. Leave-group-out — дополнительный stress test на заранее определённых группах, не замена стандартным folds и не использование данных будущего. Learning curves и residual dispersion/calibration пересчитать для shortlist. Не обещать устойчивость по группам без достаточного n.

E030: модель выбирается по предварительно зарегистрированным development rules; не использовать December/H2 metrics для выбора. Если более сложный кандидат не доказал gain над допустимым E009 (или исправленным reference), выбирать более простую безопасную конфигурацию. Если E009 включает source с HOLD, он остаётся историческим scenario benchmark, а финальный кандидат выбирается среди допустимых моделей, даже при меньшем score gain. Никакой известной утечки ради качества. Если строгая availability не установлена даже для основного результата, требуется согласование source contract с работодателем либо прозрачная оговорка и консервативная политика; нельзя объявить unconditional leakage PASS. Если контракт задания невозможно выполнить — report HOLD/BLOCK.

Lock manifest: experiment ID, selection rationale, feature blocks и versions, training population, model class, hyperparameters, seeds, initialization/update law, ensemble weights procedure, availability policy, column order, fit cutoff, fallback rules, source/config/code hashes, dependencies, evaluation protocol version, approved resource budget. При финальном refit численные параметры estimator меняются только по заранее зафиксированному fit algorithm на разрешённой истории, не по H2 score. Любой regression fix после lock требует нового ID и решения о валидности H2; результаты не удалять.

**Gate G5:** E029–E030 выполнены, E031 оценён однократно либо документировано отсутствие независимого holdout. Нет незакрытых критических temporal/output дефектов. Известны неопределённость и границы переносимости. Это gate допуска к упаковке, не заявление о качестве на spring.

## 9. Финализация: submission — только после G5

- Создать второй и последний notebook `notebooks/final_solution_v2.ipynb`. В notebook — краткая постановка, config, вызовы переиспользуемых модулей, пояснения, диагностика исполнения, без дублирования research code. Не изменять `take_home.ipynb`.
- Зафиксированная модель обучается на разрешённой истории до весеннего cutoff с availability gate; preprocessing и model parameters заморожены. Spring dataset читается только на стадии реального employer evaluation / разрешённого final prediction run; оценочные labels не используются для выбора, допустимы только completed-match state updates по контракту. Если spring данных нет, тестировать на synthetic fixtures и разрешённом replay без выдачи его за spring validation.
- Последняя ячейка записывает `predictions_spring.parquet` с колонками в точном порядке: `match_id`, `home_goals`, `away_goals`, `home_corners`, `away_corners`; один row на core ID, dtype match_id сохранён, нет missing/extra/duplicate IDs, все predictions numeric finite nonnegative. Проверить соответствие пути в оригинальном README_RU.md. Итоговое сохранение после assertions, без частичного ложного success artifact.
- `requirements.txt` minimal sufficient, versions зафиксированы, clean CPU execution, без mandatory network. Downloader только при реально используемых внешних данных. Измерить end-to-end wall time, peak RSS и threads в среде сопоставимой с 16 CPU / 64 GB; профилирование доступной macOS не доказывает лимит employer machine. Проверить cold cache и offline fallback, учитывать подготовку raw sources, training и inference вместе.
- Короткий employer report: что сделано, какие гипотезы поддержаны/не поддержаны/не проверены, measured gains и uncertainty, причины выбора, отрицательные результаты, availability assumptions, отсутствие или наличие независимого H2, runtime/memory и reproducibility. Не обещать недоказанное качество. Развёрнутый research evidence остаётся в проектных документах.

**Gate G6 / Definition of done:** clean top-to-bottom notebook run и inspected output artifacts; temporal reviewer и validation reviewer проверили фактические commands/tests; ресурсные ограничения измерены или явно отмечены как не проверенные на target environment; spring quality неизвестно до employer evaluation. Если обязательных данных нет, status packaging-ready only under checked scope / HOLD, не «сдано» и не «полностью валидировано».

## 10. Порядок выполнения и управление исследовательским бюджетом

Roadmap — граф зависимостей, не линейный список из 21 обязательных новых моделей. Все основные научные вопросы должны получить либо controlled result, либо аргументированный blocker; отдельные варианты условны. Не прекращать ветку только потому, что первый простой candidate не улучшил score; не форсировать её продолжение без информации, ресурсов или допустимого source contract.

| Волна | Работы | Решение перед следующей волной |
|---|---|---|
| 0 | E011 и синхронизация protocol/status | G1: понятны ошибки, источники, masks, новая validation scheme |
| 1 | E012–E015 (A), E016–E018 (B), последовательно с возможным чередованием | G2A/G2B: установлен дополнительный сигнал относительно baseline; найден допустимый backbone |
| 2 | E019–E022 (C); source inventory можно начать после G1 до завершения A/B | G2C: проверены providers и representations; понятна роль событий |
| 3 | E023–E025 (D); E023/E024 могут стартовать после E016 и первичных ratings, затем добавить допустимые events | G2D: corners mechanisms и distribution alternatives |
| 4 | E026–E028 | G3: лучший single, shortlist и ensemble без переобучения на outer validation |
| 5 | E010, отложенная обязательная ветка | G4: source research + ablation или доказанный blocker |
| 6 | E029–E031 | G5: integrated evidence, robustness, lock, H2 при допустимости |
| 7 | Final notebook/report/output | G6: чистый воспроизводимый submission |

**Срок и приоритеты.** Оригинальный срок задания — 7 дней, это не означает, что весь расширенный исследовательский цикл гарантированно помещается в остаток срока. Остаток времени, фактическое железо и ресурсы не установлены в предоставленных файлах. Не назначать фиктивные календарные даты. При необходимости сохранить delivery track (последний допустимый кандидат E009 или безопасный внутренний reference) как резерв, но не объявлять его завершённым исследованием. Решение о сдаче сокращённого варианта — отдельное решение пользователя; E010 и остальные незакрытые исследовательские ветки остаются в roadmap. Первые приоритеты при дефиците времени: E011, E012–E016, E019/E020, E023/E024, E018, минимальный контролируемый E026 и обязательное source research E010; далее остальные варианты в рамках бюджета. Это порядок приоритизации, не разрешение пропускать gates или выдавать screening за полноценную проверку.

На каждый эксперимент применять цикл:

```text
1. Проверяемая гипотеза + comparator + конфигурация + acceptance/stop rules.
2. Проверка существующего кода и контрактов, минимальная реализация.
3. Unit/smoke tests; один runner, понятный progress log.
4. Запуск; чтение metrics, OOF predictions и diagnostics.
5. Вывод: supported / partially supported / inconclusive / rejected variant / blocked.
6. Запись результата, актуализация canonical docs, решение о следующем шаге.
```

Идентификаторы не определяют очередность сами по себе. Если новый evidence требует возврата к предыдущему вопросу, зарегистрировать ablation/revision с новым ID. Не запускать всю лестницу скриптов вслепую. Переход к следующему эксперименту только после анализа результата предыдущего. Если код выполняется пользователем локально, предоставлять конкретную команду и ожидаемые артефакты; если доступ к локальному окружению подтверждён и выполнение разрешено, самостоятельно запускать тот же пошаговый цикл. Не симулировать доступ к локальной машине.

## 11. Артефакты, актуализация документации и исследовательская трассируемость

| Файл / каталог | Каноническая роль / требуемое изменение |
|---|---|
| `docs/roadmap.md` | Этот план; статус волн, gates, next concrete action |
| `docs/validation_protocol.md` | Новая temporal scheme, nested tuning, H2 eligibility, paired metrics/CI, versioned acceptance rules |
| `docs/leakage_audit.md` | L01–L18 с executed evidence и residual risks, field availability ledger или ссылка на него |
| `docs/data_dictionary.md`, `docs/source_inventory.md` | Проверенные физические поля, source fingerprints, семантика/coverage/availability; не угадывать названия |
| `docs/methodology.md`, `docs/method_comparison.md` | Формулы, размерности, предпосылки, модели и factorial ablation plan |
| `docs/research_report.md` | Измеренные результаты, причины ошибок, OOF diagnostics и limitations; не переписывать планы как результаты |
| `literature/research_hypotheses.md` | H01–H23, preregistered tests, итоговые вердикты |
| `experiments/experiment_log.csv` | E000–E009 historical intact, E002S24 сохранён, E010 blocked/deferred, E011+ и variant IDs после регистрации; не выдумывать метрики |
| `experiments/metrics_summary.md` | Исторические и новые comparisons в отдельном scope; December — historical benchmark |
| `experiments/results/<ID>/` | run_status, metrics, config/manifest, OOF predictions, diagnostics, logs, resource usage; holdout_private отдельно |
| `literature/` | Источники и связь с проверенными гипотезами; stale claims «ни один метод не обучался» исправить ссылкой на registry; reported ≠ reproduced |
| `README.md`, `AGENTS.md`, `agents/` | Состояние цикла I, новый workflow с branching, E010 mandatory, no tuning on December, H2 условный, запрет premature final notebook |
| `docs/project_audit.md`, `docs/documentation_consistency_check.md` | Проверка фактического состояния и согласованности, а не дублирование чисел |
| `src/`, `scripts/`, `configs/`, `tests/` | Reusable state/features/models/evaluation, runner per family/variant, preregistration config, invariant tests; сначала проверить existing entrypoints |
| `outputs/` | Только финальные выходные артефакты и предусмотренные проектом outputs |

Не создавать отдельный completion report для каждого шага без необходимости; durable decisions хранятся в соответствующем canonical document. Имена новых файлов и modules определять после локального осмотра, не предполагать наличие конкретной реализации. Старый roadmap при необходимости сохранить датированным архивом, не поддерживать две конкурирующие актуальные версии. Ссылки проверять относительно `docs/` в локальном проекте.

### Минимальный комплект evidence для любого нового эксперимента

- preregistered question/ID/variant, hypothesis, reference, data/feature set, exact fold cutoffs and masks, estimator/fit/update rules, search budget, seed, acceptance/stop;
- feature lineage, source/cache fingerprints, test output и temporal verdict;
- metrics JSON с десятью метриками на fold, counts/mask hashes, macro/global/family score, comparison baseline; missing values explicitly;
- per-match OOF predictions и paired uncertainty, segments, feature groups, runtime/memory/versions;
- `run_status.json` с completed/rejected/blocked/failed и reason; различать execution и candidate acceptance;
- краткий вывод по гипотезе и следующая конкретная проверка; запись в registry только после inspected output.

## 12. Критерии завершённости полноценного исследования

Исследование считается завершённым не по числу E-номеров и не по факту наличия notebook. Нужно ответить на RQ1–RQ7 с evidence или явно ограниченным выводом:

- установлен реальный feature usage и причины расхождения методологии/кода; E009 endpoints и NB alpha проверены, исправления отдельно зарегистрированы;
- оценён дополнительный вклад multi-horizon, dynamic ratings, opponent adjustment, structural count models и extended match statistics;
- исследованы три feeds, доступные spatial/temporal/sequence representations, neutral/semantic mapping и provider fusion с coverage-aware comparisons;
- исследованы специализированные угловые, total/share, conditional dispersion и bivariate alternatives в контролируемых сравнениях;
- проверены core/open policy, контекст, cold-start, league/time stability и missing-source fallback;
- сравнение learner families и HPO не смешано с feature ablation; ensemble выбран относительно лучшего одиночного кандидата;
- E010 исследована обязательно, решение об использовании внешних данных документировано;
- все выводы подкреплены per-match OOF, paired intervals, неизменными masks, diagnostics, отрицательными результатами и temporal checks;
- независимый H2 оценён при допустимости или отсутствие независимой валидации раскрыто; spring полностью сохранён для employer evaluation;
- финальный notebook и output contract выполнены только после gates, проверены reproducibility и resources.

Успех исследования не требует положительного эффекта от каждого подхода и не гарантирует заранее заданный процент прироста. Успех означает доказательную оценку исследованных альтернатив, включая отрицательные результаты, и выбор лучшей допустимой модели с пониманием её ограничений. Статистический предел предсказуемости не объявляется достигнутым только из-за насыщения score-based models; learning curves и остаточная вариативность — диагностика, не доказательство непреодолимого предела.

## 13. Непосредственный следующий шаг

**E011.A–F — диагностика и предварительная регистрация**, без написания очередной сложной модели. Первое локальное действие: прочитать актуальные `src/`, `scripts/`, `tests/`, `configs/`, `AGENTS.md`, старый registry и validation protocol; сверить оригинальный employer README, фактические runners и OOF availability. Затем составить небольшой план первой диагностической реализации и запускать её по шагам.

Роли: `agents/prematch_workflow.md` — primary; temporal reviewer при проверке feature lineage/availability, validation reviewer при оценке метрик и reproduction evidence (раздельные review actions, без автоматического создания новых агентов). Текущий режим — `plan`, целевой уровень данной работы L0 static consistency, не L3 experiment validation. В этом снимке доступны архивы docs/experiments, обзоры, агентские инструкции, EDA и предоставленный аудит; локальный актуальный исходный код, оригинальные employer Parquet и фактические execution environment не проверены. E011+ не запускались. Все proposed thresholds, inner folds, новые ID E029–E031 и бюджеты нуждаются в preregistration; не менять их задним числом.
