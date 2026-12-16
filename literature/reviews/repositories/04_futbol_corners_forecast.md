# futbol_corners_forecast

## Назначение

XGBoost-регрессия total corners по FBref features для восьми европейских лиг. README сообщает около 21 тыс. матчей и test MAE 1.93, но одновременно признаёт overfit. Есть API и Streamlit interface.

## Реализованные идеи

- Предматчевые averages home/away, recent form, opponent aggregates и points per game.
- xG, shots, passing, possession, defensive actions и engineered ratios.
- XGBRegressor, chronological `shuffle=False` train/validation/test split.
- TimeSeriesSplit для hyperparameter search.
- Poisson distribution поверх point prediction для O/U probabilities.

## Обнаруженные риски

1. `get_head_2_head` ограничивает seasons, но не `round < current_round` или `date < kickoff`; для текущего сезона H2H может включать текущий и будущие матчи.
2. IQR outlier filtering и league normalization вычисляются на полном dataset до model split, то есть используют распределение будущего test period.
3. Основной feature dataset генерируется целиком до split; безопасность зависит от каждого helper и не защищена tests.
4. “Reliability score” — эвристика, а не откалиброванная вероятность.
5. MAE 1.93 не сопровождается в репозитории paired comparison с league-average baseline и confidence interval.
6. Большие дубли `src/api/load.py` и `src/models/test_model.py` повышают риск расхождения логики.

## Применимость

Feature families полезны, особенно separate home/away corner histories и attacking volume. Заявленную метрику нельзя переносить в обоснование проекта до исправления H2H cutoff и повторной frozen temporal validation.

## Решение для проекта

Статус: **источник candidate features, но не валидированный reference implementation**.
