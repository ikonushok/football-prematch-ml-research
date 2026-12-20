# Консолидированный обзор литературы и открытых реализаций

> Ограничение применимости (17.12.2026): bookmaker odds запрещены оригинальным README_RU.md в любом виде. Обсуждение odds в литературе — только исторический обзор, не разрешённый метод проекта.

## 1. Область обзора

Обзор отвечает на прикладной вопрос: какие методы наиболее обоснованы для четырёх prematch count targets при строгом point-in-time режиме, model freeze на весеннем периоде, CPU-only выполнении и оценке по MAE/Poisson deviance.

Рассмотрены семь научных работ и десять открытых репозиториев. Индивидуальные разборы находятся в [каталоге разборов](reviews/). Репозитории анализировались статически; их результаты не воспроизводились.

## 2. Основные выводы научных публикаций

### 2.1. Голы как динамический count process

[Dixon & Coles (1997)](https://doi.org/10.1111/1467-9876.00065) дают базовую структуру: attack strength, defence strength, home advantage, экспоненциальное снижение веса старых матчей и correction для низких счетов. Для текущего задания наиболее важны не betting-компоненты, а интерпретируемые conditional means и time decay.

[Koopman & Lit](https://doi.org/10.1111/rssa.12042) показывают, что силы команд меняются во времени и могут обновляться через state-space или [score-driven механизмы](https://doi.org/10.1016/j.ijforecast.2018.10.011). Полная bivariate state-space модель тяжела для обязательного CPU notebook; упрощённые EWMA/GAS-style states сохраняют главную идею. Зависимость home/away counts теоретически оправдана, но в их OOS сравнении covariance component был менее важен, чем home advantage и dynamics.

### 2.2. Угловые и сверхдисперсия

[Yip et al.](https://doi.org/10.1080/01605682.2024.2306170) показывают, что простой Poisson может уступать geometric-Poisson и negative binomial для угловых. Это поддерживает диагностику variance-to-mean и NB ablation. Однако статья в основном моделирует total corners и использует рынки; это не заменяет отдельные side models и не доказывает gain на employer metrics.

Репозиторий [sport-prediction](https://github.com/knn3/sport-prediction) особенно полезен отрицательным результатом: заявленное улучшение total-corners MAE относительно league baseline имеет bootstrap interval, включающий ноль, тогда как per-side error улучшается убедительнее. Следовательно, нельзя ограничиваться суммой угловых и point estimate среднего.

### 2.3. Рейтинги, boosting и сложность

[Hubáček et al.](https://doi.org/10.1007/s10994-018-5704-6) показывают ценность pi-ratings и общего GBDT поверх multi-league data; отдельные модели по малым лигам ухудшали результат. [Yeung et al.](https://doi.org/10.1007/s10994-024-06608-w) показывают, что CatBoost/ratings и даже простой rating baseline могут превосходить более сложную deep sequence model. Для текущего лимита это аргумент в пользу компактного Poisson GBDT после сильного статистического baseline, а не в пользу deep learning.

### 2.4. Event data

[Pappalardo et al.](https://doi.org/10.1038/s41597-019-0247-7) описывают публичную event ontology, процесс аннотации, временные и пространственные поля. [socceraction](https://github.com/ML-KULeuven/socceraction), [atomic-spadl](https://github.com/jessr3018/atomic-spadl) и учебные примеры ([mapping-match-events-in-Python](https://github.com/Friends-of-Tracking-Data-FoTD/mapping-match-events-in-Python), [soccer_logs_exploration](https://github.com/jonpappalord/soccer_logs_exploration)) показывают путь `raw events -> normalized actions -> historical aggregates`. Но неизвестные `event1/event2/...` работодателя нельзя автоматически отождествлять с Wyscout. Сначала требуется train-only reverse engineering, проверка устойчивости и нейтральное именование.

## 3. Что показал анализ репозиториев

### Сильные образцы

- [football-match-predictor](https://github.com/CesarIllescas/football-match-predictor): явные point-in-time contracts, `shift(1)`, as-of joins и leakage tests.
- [penaltyblog](https://github.com/martineastwood/penaltyblog): зрелые реализации count models, ratings и de-margin methods.
- [socceraction](https://github.com/ML-KULeuven/socceraction): typed schemas, vendor adapters и tested event conversion.
- [sport-prediction](https://github.com/knn3/sport-prediction): walk-forward corners evaluation и paired uncertainty.
- [tikaml](https://github.com/yafetful/tikaml): близкая four-count architecture и ablation mindset, но без воспроизведённых результатов.

### Антипримеры

- [The-2023-Soccer-Prediction-Challenge](https://github.com/Gor-ambassador/The-2023-Soccer-Prediction-Challenge): test observations попадают в training/aggregates; результаты непригодны как evidence.
- [futbol_corners_forecast](https://github.com/danielsaed/futbol_corners_forecast): H2H не ограничен текущим kickoff, а filtering/normalization вычисляются до split.
- любые full-dataset medians, category maps, standings или event mappings до temporal split создают менее заметную, но реальную утечку.

## 4. Консолидированная методологическая позиция

Наиболее защищённая последовательность:

1. league mean и shrunk rolling baselines;
2. attack/defence Poisson с home advantage;
3. decay и динамические состояния;
4. Poisson GBDT на тех же безопасных признаках;
5. отдельно event features и NB corners;
6. ensemble только после повторяемого paired improvement.

Одна общая модель на несколько лиг предпочтительнее множества малых моделей, если league context и hierarchical shrinkage представлены признаками. Все четыре outputs должны оставаться side-specific; суммы вычисляются из них, а не отдельной моделью.

## 5. Ограничения доказательств

- На данных работодателя ни один метод ещё не обучался.
- Метрики статей относятся к другим target definitions, периодам и datasets.
- Метрики репозиториев не воспроизведены.
- `README_RU.md`, notebook и Parquet работодателя отсутствуют, поэтому окончательная применимость зависит от их фактической схемы и coverage.
- Dixon–Coles PDF локально является сканом; остальные шесть PDF проверены по извлечённому полному тексту.

## 6. Практический вывод

Главное конкурентное преимущество решения должно быть не в максимальном числе признаков, а в корректной temporal simulation. Сначала необходимо доказать отсутствие leakage и выигрыш над rolling/Poisson baselines. Event feeds имеют высокий исследовательский потенциал, но должны войти только как lagged, устойчивые и отключаемые признаки.
