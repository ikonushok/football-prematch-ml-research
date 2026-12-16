# sport-prediction

## Назначение

EPL corner count/range model с walk-forward backtesting, interval coverage, over-line calibration и paired bootstrap comparisons. Локально 32 Python-файла, около 6.3 тыс. строк и девять tests.

## Метод

- Раздельные rates home/away corners с time decay и shrinkage.
- Negative-binomial-like probability distribution для total corners.
- Weekly refit в исследовательском backtest; каждый матч прогнозируется только по более ранним матчам.
- Baseline — trailing league average за 380 матчей.
- Оцениваются MAE, RMSE, log score, interval coverage, over-line calibration и per-side errors.
- Paired bootstrap используется для uncertainty разницы с baseline.

## Главный результат авторов

- Total-corners MAE 2.71 против 2.74 baseline; 95% interval разницы [−0.067, +0.006], поэтому преимущество по MAE не доказано.
- По squared error improvement подтверждается.
- По per-side corners модель лучше trailing side-average baseline примерно на 0.183 MAE с interval [−0.222, −0.147].
- R² для corner difference 0.197, для corner total 0.029: модель лучше знает распределение доминирования между сторонами, чем общий темп угловых.
- 50/80/90% intervals имеют coverage близко к nominal.

## Значение для тестового задания

Это наиболее релевантный reference для угловых, потому что работодатель оценивает четыре стороны и суммы. Он показывает, почему нужно одновременно отчётить:

- MAE каждого home/away target;
- MAE суммы;
- bias и dispersion;
- paired fold differences с простым rolling baseline.

## Ограничения

- Только EPL.
- Research backtest weekly refits model, тогда как spring test разрешает обновлять features, но запрещает refit.
- Не тестировался против bookmaker prices.

## Решение для проекта

Статус: **ключевой методологический reference для честной оценки corners; адаптировать к frozen-model protocol**.
