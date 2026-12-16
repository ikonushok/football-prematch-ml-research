# penaltyblog

## Назначение и зрелость

Крупная production-oriented библиотека football modelling: Poisson, Dixon–Coles, bivariate Poisson, negative binomial, zero-inflated Poisson, Weibull copula, Bayesian models, ratings, implied odds, backtesting, metrics, xT и data connectors. Локально 162 Python-файла, около 47 тыс. строк и 61 test file.

## Полезные компоненты

- единый API для count goal models;
- Dixon–Coles time weights;
- football probability grids;
- RPS, Brier и ignorance scores;
- Elo, Pi, Massey и Colley ratings;
- multiplicative, additive, power, Shin, odds-ratio и другие de-margin methods;
- backtest/account abstractions;
- Bayesian/hierarchical league pooling.

## Применимость

Это наиболее качественный implementation reference для статистических baseline и market de-vigging. Для задания особенно полезны Poisson/negative-binomial parameterizations, time weights и strict probability outputs.

## Ограничения

- Подключение всей библиотеки увеличит `requirements.txt`, install risk и runtime uncertainty.
- Goal-model API не решает автоматически employer-specific four-target pipeline.
- Backtest correctness всё равно зависит от point-in-time feature construction вокруг library.
- Bayesian MCMC плохо соответствует лимиту 6 CPU-часов для обязательного notebook.

## Решение для проекта

Статус: **reference equations/API; основной submission лучше держать минимальным и self-contained**. Возможное использование пакета — только если он уже совместим со средой работодателя и даёт измеримый temporal OOS gain.
