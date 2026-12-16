# Pappalardo et al. (2019): открытые spatio-temporal события Wyscout

## Источник

Luca Pappalardo et al. “A public data set of spatio-temporal match events in soccer competitions”. *Scientific Data*, 6, 236. DOI: <https://doi.org/10.1038/s41597-019-0247-7>. Dataset DOI: <https://doi.org/10.6084/m9.figshare.c.4415000.v5>.

Локальная копия: `literature/papers/07_Pappalardo_2019_Soccer_Event_Data.pdf`.

## Что опубликовано

- 1 941 матч семи соревнований;
- 3 251 294 события;
- 4 299 игроков;
- top-5 leagues сезона 2017/18, World Cup 2018 и Euro 2016;
- JSON-сущности matches, teams, players, coaches, referees и event streams.

Каждое событие содержит тип и subtype, tags, время внутри периода, match/player/team identifiers и координаты начала/конца. Основные типы включают pass, foul, shot, duel, free kick, offside и touch.

## Сбор и качество

Wyscout размечает видео экспертами: оператор на каждую команду и отдельный supervisor; для near-live режима может использоваться четвёртый оператор. Это повышает доверие к labels, но не устраняет vendor-specific ontology и возможные систематические ошибки разметки.

## Значение для тестового задания

Статья полезна как методология reverse engineering закодированных `event1`, `event2`, …:

1. строить частоты событий по feed и матчу;
2. сопоставлять события с известными итогами goals/corners;
3. исследовать temporal position, team side и co-occurrence;
4. проверять устойчивость mapping между feeds, лигами и сезонами;
5. использовать только агрегаты завершившихся матчей как pre-match features.

Публичный Wyscout dataset не следует автоматически объединять с employer data: совпадение числового event code не означает совпадение ontology.

## Ограничения

- Один сезон по клубным лигам ограничивает temporal coverage.
- События описывают происходящее внутри матча и не являются допустимыми признаками этого же матча до kickoff; допустимы только исторические rolling aggregates.
- Координатные и tag schemas vendor-specific.
- Для будущих матчей внешние event data бесполезны до их начала; ценность только в построении historical team profiles.
