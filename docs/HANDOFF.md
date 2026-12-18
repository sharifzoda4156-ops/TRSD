# Передача работы · 18 декабря 2026

Прочитать [отчёт](research_report_v1.md), [модель](model.md) и [статус](status.md). Два присланных черновика Gemini переработаны в papers/README.md и docs/novelty.md. Исходная модель и контрольный JSON сохранены.

## Воспроизведение из корня

```sh
python3 -m unittest discover -s tests -v
python3 -m experiments.example
python3 -m experiments.check_fields
python3 -m experiments.extension_example
```

Эти команды выполнены с CPython 3.12.16. Получены 15 успешных тестов и OK. Числа сохранены в results/fields.txt и results/extension.txt. Дополнительные тесты находятся в tests/test_properties.py. Генератор и число проверок указаны в [T03](mathematical_properties.md).

## T02 закрыта · 18 декабря 2026

В SageMathCell выполнен [самостоятельный пример](../experiments/independent.sage) без импорта проекта. [Журнал SageMath 10.10](../results/sage-10.10.txt) перенесён из вывода ячейки. Для повторения в SageMath из корня проекта доступна команда

```sh
sage experiments/independent.sage
```

Команда для локального повторения здесь не запускалась. Отдельный процесс GitHub Actions не подтвердил запуск. Сверка сохранённого вывода в tests/test_sage_record.py проверяет все координаты и измерения, включая дополнительный пример расширения. После добавления двух проверок CPython 3.12.16 проходит 19 тестов.

Доказательства и контрпримеры находятся в [T04](uniqueness.md). Нельзя отождествлять число слагаемых с точным рангом. Не установлены новизна, сложность в среднем и пригодность для подписи. Следующая задача после T02 — независимая рецензия на различие распределений в T01.

## Обновление T05 · 18 декабря 2026

[Отчёт T05](distribution.md) и [контрольные числа](../results/distribution.json). В CPython 3.12.16 выполнены четыре команды выше и дополнительная проверка

```sh
python3 -m experiments.distribution | diff - results/distribution.json
```

Различий нет. На этапе T05 прошли 17 тестов. Актуальные задачи в [плане](status.md).

## T06 · 18 декабря 2026

Добавлены docs/multiplicity.md, ссылка в papers/README.md и tests/test_multiplicity.py. В CPython 3.12.16 выполнены unittest и контрольный пример из README. Все 20 тестов прошли. Проверка не использует случайность. Кратности из T05 следуют из известной геометрии. Дальше см. T07 в [плане](status.md).

## T07 · Этап 3 имеет приоритет

18 декабря 2026 года. См. [протокол, команды, результаты и ограничения](stage3.md). Добавлены experiments/baseline.py, experiments/control_fields.py, соответствующие JSON в results и tests/test_baseline.py. Проверены 24 теста и контрольный пример. Получены частоты фиксированных ответов. Полный практический криптоанализ остаётся открытым.
