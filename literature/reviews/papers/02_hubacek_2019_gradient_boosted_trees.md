# Hubáček et al. (2019): рейтинги и gradient boosted trees

## Источник

Ondřej Hubáček, Gustav Šourek, Filip Železný. “Learning to predict soccer results from relational data with gradient boosted trees”. *Machine Learning*, 108, 29–47. DOI: <https://doi.org/10.1007/s10994-018-5704-6>.

Локальная копия: `literature/papers/02_Hubacek_2019_Gradient_Boosted_Trees.pdf`.

## Исследовательский вопрос

Можно ли из более чем 200 000 исторических матчей, содержащих в основном команды и финальный счёт, получить устойчивые вероятности 1X2 с помощью рейтингов, ручных признаков и gradient boosting?

## Метод

- Данные охватывают более 17 лет и множество лиг.
- Авторы сравнивают feature-based и relational подходы.
- Ключевые latent features: pi-ratings, PageRank команд, историческая форма на нескольких временных горизонтах, особенности лиги и оценка важности матча.
- Feature-based classification и regression реализованы через gradient boosted trees.
- Проверка соответствует реальной постановке: финальные challenge-матчи ещё не существовали на момент обучения.
- Основная метрика — Ranked Probability Score для распределения 1X2.

## Результаты, сообщённые авторами

- Feature-based classification с gradient boosted trees была лучшим вариантом авторов на validation и challenge test.
- Pi-ratings оказались наиболее часто используемой категорией признаков; current-form использовалась деревьями существенно реже.
- Разбиение на отдельные модели по лигам или кластерам лиг ухудшало RPS из-за сокращения обучающей выборки: общий вариант 0.2055, разбиение по similarity 0.2063, по performance 0.2064, отдельная модель на лигу 0.2081.
- Результаты заметно различались по лигам, что подтверждает необходимость league-level diagnostics.

## Значение для тестового задания

Работа подтверждает ценность компактных pre-match ratings и нелинейной модели поверх них. Для четырёх count targets рейтинги не заменяют count model, но могут стать признаками в Poisson boosting:

- pre-match attack/defence ratings по голам;
- отдельные attack/defence ratings по угловым;
- home/away-specific состояния;
- league/season context без обучения отдельной модели на каждой малой лиге.

## Риски переноса

- Статья оптимизирует 1X2/RPS, а задание оценивает четыре ожидания по MAE и Poisson deviance.
- PageRank и сезонные таблицы легко посчитать с утечкой, если граф или standings построены с участием будущих матчей.
- Результат paper не доказывает, что GBDT улучшит Poisson deviance для угловых; это отдельная гипотеза.
