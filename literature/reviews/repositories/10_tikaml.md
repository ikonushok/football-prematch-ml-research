# tikaml

## Назначение

Большая research/serving система для goals, corners и yellow cards на LightGBM Poisson. README заявляет 17 469 train matches top-5 leagues, 84–91 features, forward-chain validation и FastAPI deployment. Локально 56 Python-файлов и около 13.5 тыс. строк; tests отсутствуют.

## Реализованные подходы

- отдельные LightGBM Poisson regressors для home/away;
- Dixon–Coles correction и temperature scaling;
- rolling xG/tactical/form/venue/H2H/context/lineup/odds features;
- forward-chain season experiments;
- Dixon–Coles, Elo, bivariate Poisson, multiclass, neural, stacking и weighted ensembles;
- experiment harness с paired per-match deltas;
- отдельные models для corners/cards и live updating;
- model metadata и FastAPI serving.

## Сильные стороны

- Очень близкая постановка: четыре count rates являются центральной частью архитектуры.
- README содержит и отрицательные ablations, а не только лучшие результаты.
- RPS/Poisson structure, calibration и season-by-season reporting разделены.
- Experiment harness явно сравнивает variants на одинаковых observations.

## Риски и ограничения

1. Заявленные метрики не были воспроизведены; код не запускался по условию задачи.
2. Unit/integration tests отсутствуют.
3. При `val_df=None` medians вычисляются до внутреннего 80/20 split, поэтому imputation statistics видят validation tail.
4. Без отдельного аудита feature-generation нельзя считать 84 признака point-in-time безопасными, особенно standings, importance, lineups и odds.
5. Некоторые experiments повторно подбирают параметры по seasons; это нельзя переносить в весенний evaluation interval.
6. Repository scope существенно шире тестового задания, что повышает риск runtime и reproducibility.

## Что переносить

- two-regressor Poisson architecture;
- feature families как hypotheses;
- season-wise forward validation;
- paired ablation harness;
- explicit negative-results log.

## Решение для проекта

Статус: **сильный research reference, но все заявленные gains считать неподтверждёнными до собственной leakage-safe validation**.
