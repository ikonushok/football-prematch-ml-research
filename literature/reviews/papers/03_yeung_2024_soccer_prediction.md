# Yeung et al. (2024): deep learning против CatBoost и рейтингов

## Источник

Calvin Yeung, Rory P. Bunker, Rikuhei Umemoto, Keisuke Fujii. “Evaluating Soccer Match Prediction Models: A Deep Learning Approach and Feature Optimization for Gradient-Boosted Trees”. *Machine Learning*, 113, 7541–7564. DOI: <https://doi.org/10.1007/s10994-024-06608-w>.

Локальная копия: `literature/papers/03_Yeung_2024_Soccer_Match_Prediction.pdf`.

## Постановка

Исследование создано вокруг Soccer Prediction Challenge 2023 и рассматривает две задачи: точный счёт и вероятности win/draw/loss. Сравниваются engineered ratings + CatBoost и sequence/deep architecture на базе Inception, Transformer Encoder и MLP.

## Метод

- Обучение использует последние пять лет.
- Гиперпараметры подбираются на трёх последовательных validation seasons.
- Рассматриваются pi-ratings, Berrar attack/defence ratings, Elo, form, goals, points, rest, promotion и другие pre-match features.
- Для sequence model используется матрица recent-match признаков; сравниваются Transformer Encoder, LSTM и GRU variants.
- Для вероятностей основная метрика — RPS; для точного счёта — RMSE.

## Результаты, сообщённые авторами

- Для exact score простой Berrar ratings baseline дал validation RMSE 1.0047; team average — 1.0206; CatBoost с selected features — 1.2162; Transformer+MLP — 1.5063.
- Для probability task средний validation RPS CatBoost + pi-ratings был лучшим, но существенно менялся по validation seasons: 0.1991, 0.2120, 0.2145.
- Inception+Transformer+MLP был стабильнее: 0.2072, 0.2102, 0.2141, поэтому его выбрали для challenge submission.
- На закрытом challenge test deep model занял 16-е место с RPS 0.2195; bookmaker consensus был первым с 0.2063.
- Авторы заключают, что pi-ratings остаются сильными признаками для boosting, а сложность deep learning сама по себе не гарантирует улучшение.

## Значение для тестового задания

Наиболее важен отрицательный результат: для небольшой/средней табличной выборки глубокая архитектура может проигрывать ratings и простым статистическим baseline. При лимите 6 часов CPU и отсутствии GPU приоритет должен быть следующим:

1. прозрачные rolling baselines;
2. Poisson/NB GLM;
3. CPU-friendly gradient boosting с Poisson objective;
4. только затем — более сложные последовательные модели, если есть доказанный выигрыш в frozen temporal folds.

## Ограничения переноса

- Exact-score RMSE не совпадает с MAE/Poisson deviance четырёх expectations.
- Выбор модели авторами частично основан на стабильности всего трёх validation seasons; это полезный сигнал, но не полноценная оценка uncertainty.
- Odds сильнее отдельных моделей, но могут быть недоступны воспроизводимо для будущего весеннего периода.
