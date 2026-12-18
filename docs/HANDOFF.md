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

## Независимая проверка

```sh
sage -python -m experiments.check_fields --sage
```

Эта команда требует SageMath. Подготовлен [процесс GitHub Actions](../.github/workflows/fields.yml) с образом 10.6. До получения журнала с версией, пятью полями и успешным завершением не закрывать T02. Сравнить GF(5) с JSON, а GF(16) по алгебраическим равенствам в выбранном базисе.

Доказательства и контрпримеры находятся в [T04](uniqueness.md). Нельзя отождествлять число слагаемых с точным рангом. Не установлены новизна, сложность в среднем и пригодность для подписи. Следующая задача после T02 — независимая рецензия на различие распределений в T01.

## Обновление T05 · 18 декабря 2026

[Отчёт T05](distribution.md) и [контрольные числа](../results/distribution.json). В CPython 3.12.16 выполнены четыре команды выше и дополнительная проверка

```sh
python3 -m experiments.distribution | diff - results/distribution.json
```

Различий нет. Теперь проходят 17 тестов. Независимая сверка через множества относится только к T05. Она не закрывает T02. Перед продолжением проверить журнал Actions для cb18412 и [план](status.md).
