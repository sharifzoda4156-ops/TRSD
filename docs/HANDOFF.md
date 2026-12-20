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

## T08 · 18 декабря 2026 года

См. [границы результата](t08.md). Добавлены tests/test_t08.py и числовой пример experiments/t08_forward.sage. CPython 3.12.16, обе команды из README, 27 тестов и OK. Новый пример проверен на Python, запуск Sage для T08 не подтверждён. Не переносить журнал T02 на T08. До дальнейших выводов разделить формулировки для фиксированных размеров и асимптотики.

## Аудит входов Gemini · 18 декабря 2026

CPython 3.12.16, 34 успешные проверки с T08_SOURCE и контрольный пример OK. Без внешнего исходника четыре проверки пропускаются. См. [условия воспроизведения](T08_audit.md). Дальнейшие отчёты должны различать задачи с известными и неизвестными факторами.

## T09–T11 · 18 декабря 2026

См. [единый отчёт с командами и ограничениями](t09_t11.md). Код experiments/repro.py, тесты tests/test_repro.py, архив results/t09_t11. CPython 3.12.16. Без T08_SOURCE четыре внешние проверки пропускаются. С исходным Python-файлом Gemini пройдены все 42 теста, контрольный пример OK. SageMath и Singular на этом этапе не использованы. Не объединять результаты двух законов генерации. Следующая точка решения — независимая оценка трудности. Переход к подписи не обоснован.

## T12 · 18 декабря 2026

[Спецификация, команды и ограничения](t12.md). Добавлены src/fixture.py, experiments/practicality.py, tests/test_fixture.py и results/t12. На CPython 3.12.16 выполнены два замера, размеры и байты совпали. Прошёл 51 тест с T08_SOURCE. Без него четыре старые проверки пропускаются. Исправление формата не меняет src/trsd.py. TRS1 всегда раскрывает свидетель. Следующий шаг — подготовить материалы для независимого повторения без приватных исходников.

## T16 · 20 декабря 2026

Добавлены docs/T16.md, experiments/t16_cubic_dreg.py, tests/test_t16_cubic_dreg.py, results/t16_cubic_dreg.{json,txt}. Для замера нужен msolve (`pip install passagemath-msolve`, бинарник в sage_wheels/bin); базовые тесты обходятся без него, тест запуска пропускается. Команды проверки те же. Задача T15 (meet-in-the-middle) ведётся в другой ветке. Следующий шаг указан в [T16](T16.md).

## T15 · 20 декабря 2026

[Оценка сложности встречи посередине и неприменимость k-tree](T15.md). Добавлены experiments/t15_meet_in_the_middle.py, tests/test_t15_meet_in_the_middle.py и results/t15_meet_in_the_middle.txt. На CPython 3.13.18 выполнены обе команды из README: 117 тестов, 0 failed, 4 skipped без T08_SOURCE, контрольный пример OK. Отдельно

```sh
python3 -m experiments.t15_meet_in_the_middle
```

Размер списка половин — размерностная оценка, точно проверенная только при n=2. Память принята равной времени. Техника представлений не оценена. Математика T13 и TRSD не менялась. Пункт 3 причин HOLD (прямая кубическая система F4/XL) измерен отдельно в T16.

## T17–T19 · 20 декабря 2026 · Выход из `HOLD` → `REVISE` (v0.2)

- **Что выполнено:**
  - [T17](T17.md) (`experiments/t17_structural_algebraic_analysis.py`, `tests/test_t17_structural_algebraic_analysis.py`, `results/t17_structural_algebraic_analysis.{txt,json}`): доказана теорема гауссовой слоистой редукции $D_3=(n-1)^2 n$, получены точные замеры `Singular 4.4.1` (положительная размерность $I^h$ на бесконечности), выполнена абляция `M4_TRSD` vs `M3_blkTri` vs `M2_genTri` на `msolve 0.10.1`, показан скачок сложности при переходе $R \le n \to R > n$ и выделено чисто-кубическое окно $m \le D_3$ (открывается с $n=8, R=16$).
  - [T18](T18.md) (`experiments/t18_representations_and_generator.py`, `tests/test_t18_representations_and_generator.py`, `results/t18_representations_and_generator.txt`): доказано сокращение ведущего показателя $S_1^e$ в BJMM-2, оценены Schroeppel–Shamir, vOW, квантовые Гровер и Ambainis, выполнен аудит генератора v0.1 в коридоре (`random.Random(2026)`, 200 испытаний на точку).
  - [T19](T19_decision.md) (`experiments/t19_corridor_synthesis.py`, `tests/test_t19_corridor_synthesis.py`, `results/t19_corridor_synthesis.txt`): сводная таблица по всем семействам алгоритмов и размерам данных; статус `HOLD` снят, принято решение **`REVISE` → переход к спецификации модели v0.2**.
- **Воспроизведение:** на CPython 3.12.16 выполнены обе команды из README: **150 тестов, 0 failed, 6 skipped** (4 требуют `T08_SOURCE`, 1 `MSOLVE`, 1 `SINGULAR`), `experiments.example` вернул `OK`. Отдельно с `MSOLVE` (`msolve 0.10.1`) и `SINGULAR` (`Singular 4.4.1`) пройдены **33 из 33** тестов T16–T19. Для полного прогона CAS-части T17 требуются `passagemath-msolve` и `passagemath-singular`.
- **Математика `src/trsd.py` и T13 не менялась.** Старые фикстуры сохранены.
- **Следующий шаг:** **T20** — спецификация модели v0.2 (чисто-кубический коридор $n \ge 8, m \le D_3$, официальная поддержка $\mathbb{F}_{16}$ отдельным модулем, XOF-генерация $A$ из 32-байтного seed), затем **T21** — замкнутый анализ блочно-трилинейного ряда Гильберта (`M3`/`M4` при $m \le D_3, R > n$). Проектирование цифровой подписи по-прежнему отложено.

## T20 · 20 декабря 2026 · Спецификация и реализация TRSD v0.2

- Добавлены [docs/model_v02.md](model_v02.md), `src/trsd_v02.py`, `experiments/example_v02.py`, `tests/test_trsd_v02.py` (10 тестов), открытые фикстуры `results/example_v02_gf16.json`, `results/example_v02_gf251.json` и замеры `results/t20_v02_benchmarks.txt`.
- Поддержаны $\mathbb{F}_p$ и $\mathbb{F}_{16} = \mathbb{F}_2[x]/(x^4+x+1)$, потоковая генерация $A$ через `SHAKE-256`, валидатор чисто-кубического коридора `check_corridor_v02` ($n \ge 8, m \le D_3$) и формат открытых фикстур `TRS2`. Все 4 открытые фикстуры (включая $n=8, R=16, m=360$) независимо проверены в SageMath 10.8.17. Модель v0.1 (`src/trsd.py`, `src/fixture.py`) не изменялась.
