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

## T21 · 20 декабря 2026 · Блочно-трилинейный анализ Маколея ($m \le D_3$) и гибридный F4

- Добавлены [docs/T21.md](T21.md), `experiments/t21_block_trilinear_hilbert.py`, `tests/test_t21_block_trilinear_hilbert.py` (6 проверок), `results/t21_block_trilinear_hilbert.{txt,json}`.
- Подтверждено: в чисто-кубическом режиме $m < D_3$ и $R \ge 3$ разрыв `M3 -> M4` исчезает (0 сизигий в степенях 4 и 5), а граничные перекрёстные сизигии степени 5 ($2\binom{n-1}{2}^2 n$) существуют только при $R=2, m=D_3$. Точное ДП показало, что блочная линеаризация степени 3 в коридоре v0.2 стоит $\ge 2^{764}$ ($\mathbb{F}_{16}$) / $\ge 2^{1522}$ ($\mathbb{F}_{251}$). Рекомендация для v0.2: выбирать $m$ строго меньше $D_3$.

## T22 и итоги Этапа 4 · 20 декабря 2026 · Вердикт `GO` (Этап 5)

- **Что выполнено:** [T22](T22.md), [итоги Этапа 4](T22_stage4_verdict.md), `experiments/t22_higher_flattenings_and_barriers.py`, `tests/test_t22_higher_flattenings_and_barriers.py` (5 тестов), `results/t22_higher_flattenings_and_barriers.txt`, обновлены `papers/README.md`, `docs/status.md`, `README.md`.
- **Ключевые результаты T22:**
  - Точными замерами ранга над $\mathbb{F}_{101}$ и $\mathbb{F}_{16}$ (`seed=2026`) показано, что одноразбитийные квадратичные уплощения ($M_{\text{naive}}, C^{(2)}$) упираются в потолок $n^2$, а многоразбитийные ($M_{\text{sum3}}, M_{\text{diff2}}$) пробивают $n^2$ на случайном $T$ (ранги 25 и 16 при $n=3$), но всё равно насыщаются на линейном пороге $R = O(n)$ — согласуется с барьерами EGOW (ITCS 2018) и Kothari–Moitra–Wein (FOCS 2025, `arXiv:2411.14344v2`).
  - На скрытом $T(x)$ в коридоре v0.2 даже оптимистичное квадратичное уплощение ($M=n^3, r=R^2$) взрывает линеаризацию до $K_{\text{lin}} = \binom{K+2}{2}-1 = 11\,780$ при $(8,16,360)$ ($608\,684$ при $d=3$), делая Support Minors невыполнимым при $b=1$ (дефицит $>14\times$–$62\times$) и прямые миноры имеющими степень $\ge 514$ в $x$.
  - В обзоре литературы 2024–2026 (Kothari–Moitra–Wein FOCS 2025, Koiran–Oliveira 2025, Bhargava–Schulman–Sivan ICALP 2026, `arXiv:2602.15285v2`) алгоритмов, применимых к скрытому надполному ($R \ge 2n, K \ge 120$) тензору TRSD v0.2, не обнаружено (при оговорке, что отсутствие публикаций не доказывает новизны и стойкости).
- **Реально запущенные проверки (CPython 3.12.16):**
  - `python3 -m unittest discover -s tests -v`: **171 тест, 0 failed, 7 skipped** (4 `T08_SOURCE`, 2 `MSOLVE`, 1 `SINGULAR`).
  - `python3 -m experiments.example`: `T = [3, 1, 0, 0, 3, 1, 2, 4]`, `y = [3, 4, 4]`, `OK`.
  - `python3 -m experiments.example_v02`: все 6 коридорных точек (`n=8,9,10`, $\mathbb{F}_{16}/\mathbb{F}_{251}$) `valid=True`.
  - С `MSOLVE` (`msolve 0.10.1`) и `SINGULAR` (`Singular 4.4.1`): **26 из 26** тестов T16/T17/T21/T22 пройдены за 2.93 с.
  - Модель v0.1 (`src/trsd.py`, `src/fixture.py`, `results/example.json`) не изменялась.
- **Открытые гипотезы и следующий шаг:** средняя стойкость не доказана; аналитическая формула ряда Гильберта `M3_blkTri` при $R \ge 3, d \ge 6$ остаётся открытой. Рекомендуемый следующий шаг: **T23** (арифметизация отношения TRSD v0.2 и оценка стоимости MPCitH / VOLEitH на `(16, 8, 16, 360)` и `(251, 8, 16, 360)`), затем **T24** (ряд Гильберта `M3_blkTri`) и **T25** (минимальный stdlib-прототип ZK-доказательства знания).



T16b: см. [T16b](T16b.md) (разбор просадки степени, продолжение T16); запуск требует msolve и Singular, команды в T16b.md.

## T23 · 20 декабря 2026 · Арифметизация TRSD v0.2 и оценка MPCitH / VOLEitH

- Добавлены [docs/T23.md](T23.md), `experiments/t23_zk_arithmetization.py`, `tests/test_t23_zk_arithmetization.py` (6 проверок), `results/t23_zk_arithmetization.txt`; обновлены `papers/README.md`, `docs/status.md`, `README.md`.
- Показано, что прямой **Degree-3 VOLEitH / QuickSilver (S4)** без промежуточных переменных $M_a$ даёт аналитический размер доказательства **4 976 Б** (`small`) / **4 564 Б** (`small+grind`) для некалиброванной минимальной точки `(16, 8, 16, 360)` (против 55.5 КБ наивной схемы S1 и 10.4 КБ степень-2 схемы S2). Алгебраические тождества S3 и S4 проверены точно на всех 4 открытых фикстурах v0.2 над $\mathbb{F}_{16} \hookrightarrow \mathbb{F}_{2^{128}}$ и $\mathbb{F}_{251} \hookrightarrow \mathbb{F}_{251^{17}}$.

## T24 · 20 декабря 2026 · Блочно-трилинейный ряд Гильберта `M3_blkTri` ($R \ge 3, d \ge 6$)

- Добавлены [docs/T24.md](T24.md), `experiments/t24_block_trilinear_hilbert_r3.py`, `tests/test_t24_block_trilinear_hilbert_r3.py` (5 проверок), `results/t24_block_trilinear_hilbert_r3.txt`; обновлены `docs/status.md` и `README.md`.
- Доказана замкнутая факторизованная формула столбцов Маколея `C_blkTri(n,R;a,b,c)` в произвольной мультистепени, доказана и точно проверена теорема о $6\binom{n-1}{2}^2\binom{n}{2}$ перекрёстных сизигиях степени 6 при $R=3, m=D_3$ (18 при $n=3$; 0 строго ниже $D_3$ и 0 при $R=4$), показано отсутствие падения $\Delta_{\text{blkTri}} \le 0$ до $d = 24$ в коридоре v0.2.

## T25 и итоги Этапа 5 · 20 декабря 2026 · Рабочий stdlib-прототип `TZK1`

- **Что выполнено:** [T25](T25.md), [итоги Этапа 5](T25_stage5_summary.md), `src/trsd_zk_proto.py`, `experiments/t25_zk_prototype_bench.py`, `tests/test_trsd_zk_proto.py` (4 теста), `results/t25_zk_prototype_bench.txt`; обновлены `docs/status.md`, `README.md`.
- **Ключевые результаты:** на реальной коридорной фикстуре `(q=16, n=8, R=16, m=360)` (открытый ключ **212 Б**) рабочий Direct Degree-3 VOLEitH прототип даёт реальные байтовые доказательства **4 953 Б** (`small`, 1.02 с / 0.68 с) и **6 233 Б** (`fast`, 0.68 с / 0.35 с) на чистом Python 3.12 (stdlib). Все проверки полноты, детерминизма, подмены сообщения/`y`/битов доказательства и неверного свидетеля пройдены.
- **Реально запущенные проверки (CPython 3.12.16):**
  - `python3 -m unittest discover -s tests -v`: **186 тестов, 0 failed, 8 skipped** (4 `T08_SOURCE`, 2 `MSOLVE`, 2 `SINGULAR`).
  - `python3 -m experiments.example`: `OK`.
  - `python3 -m experiments.example_v02`: 6/6 коридорных точек `valid=True`.
  - CAS-набор (`msolve 0.10.1` + `Singular 4.4.1`, T16/T17/T21/T24): **26 из 26 тестов OK**.
  - Модели `src/trsd.py`, `src/fixture.py`, `src/trsd_v02.py` не изменялись.
- **Ограничения и следующий шаг (Этап 6):** средняя стойкость TRSD v0.2 не доказана, прототип `TZK1` не является constant-time и не проходил внешний аудит. Рекомендуемый следующий шаг: **T26** (публичные слепые challenge-экземпляры $n=4..8$), **T27** (формальный QROM-анализ `TZK1` + перенос горячего ядра на C/Rust), **T28** (сравнительный препринт с MinRank/SDitH/MQOM).

## T26 · 20 декабря 2026 · Открытая лестница слепых challenge-экземпляров TRSD v0.2

- Добавлены [docs/T26.md](T26.md), `experiments/t26_challenge_ladder.py`, `tests/test_t26_challenge_ladder.py` (3 проверки), 9 слепых вызовов + `manifest.json` в `results/t26_challenges/` и лог `results/t26_challenge_ladder.txt`.
- Все 9 вызовов ($n=3..9$ над $\mathbb{F}_{16}$ и $n=8,9$ над $\mathbb{F}_{251}$) созданы с nothing-up-my-sleeve `seed_a_hex` и одноразовыми свидетелями из `os.urandom` (отброшены в памяти). Ко всем 7 $\mathbb{F}_{16}$-вызовам приложены и проверены реальные NIZK-доказательства `TZK1` существования свидетеля.

## T27 · 20 декабря 2026 · Аудит `TZK1`, профиль `compact` и C99-ускоритель

- Добавлены [docs/T27.md](T27.md), `c_accel/trsd_gf128.c`, `experiments/t27_zk_audit_and_accel.py`, `tests/test_t27_zk_audit_and_accel.py` (5 проверок), `results/t27_zk_audit_and_accel.txt`; в `src/trsd_zk_proto.py` добавлены профиль `compact` (`4 569 Б` на `(16,8,16,360)`, изолированный grinding `2.87 мс`) и опциональная `ctypes`-обёртка `GF128CAccel` (с откатом на чистый Python stdlib).
- Подтверждена бит-в-бит идентичность `python-stdlib == c99-portable == c99-pclmulqdq` на всех 3 профилях; ускорение `fast` до `70.4 мс` (`prove`) / `68.9 мс` (`verify`). Все 12 тестов T25–T27 пройдены; модели v0.1/v0.2 не изменялись.

## T28 и итоги Этапа 6 · 20 декабря 2026 · Препринт TRSD v0.2 и сравнение с NIST PQC Round 2

- **Что выполнено:** [академический препринт TRSD v0.2](preprint_trsd_v02.md), [итоги Этапа 6](T28_stage6_summary.md); обновлены `papers/README.md` (первоисточники Round 2: FAEST v2, SDitH v2, MQOM v2, PERK v2, MIRATH и NIST IR 8610), `docs/status.md`, `README.md`.
- **Ключевые выводы T28:** по спецификациям **NIST PQC Additional Signatures Round 2** (Category I) прототип `TRSD v0.2 + TZK1` (`pk = 212 Б`, `sig = 4 569 / 4 953 / 6 233 Б`) сопоставим по размеру подписи с `FAEST-128s/f` (`4 506 / 5 924 Б`) и `SDitH2-L1-gf2-fast` (`4 484 Б`), но уступает `MQOM2` (`2 820–3 280 Б`, `pk = 52–60 Б`) и `MIRATH` (`2 990–3 728 Б`, `pk = 57–73 Б`) по подписи и ключу. Отчёт **NIST IR 8610** (май 2026) показал, что даже более зрелые MIRATH и PERK не прошли в Round 3 в конкурентном классе MPCitH; таким образом, TRSD v0.2 остаётся исследовательской задачей, требующей внешнего криптоанализа.
- **Финальные реально запущенные проверки (CPython 3.12.16, `gcc 13.3.0`, `msolve 0.10.1`, `Singular 4.4.1`):**
  - `python3 -m unittest discover -s tests -v`: **201 тест, 0 failed, 9 skipped** (4 `T08_SOURCE`, 2 `MSOLVE`, 3 `SINGULAR`).
  - `python3 -m experiments.example`: `OK`.
  - `python3 -m experiments.example_v02`: 6/6 коридорных точек `valid=True`.
  - `python3 -m experiments.t26_challenge_ladder --verify-dir results/t26_challenges`: 9/9 вызовов `OK=True`, 7/7 `TZK1=True`.
  - CAS-набор (`MSOLVE` + `SINGULAR`, `test_t16`, `test_t16b`, `test_t17`, `test_t21`, `test_t24`): **33 из 33 тестов OK** (0 skipped).
  - Модели `src/trsd.py`, `src/fixture.py`, `results/example.json`, `src/trsd_v02.py` не изменялись.
- **Открытые проблемы после T01–T28:** независимый внешний криптоанализ лестницы `results/t26_challenges/`, аналитическая формула ряда Гильберта `M3_blkTri` при $R \ge 3, d \ge R+3$, строгая QROM-редукция `TZK1` ($\ge 128$ бит под Гровером), полный C/AVX2-порт GGM-дерева и constant-time/masked защита.

## T29 · 21 декабря 2026 · Протокол `TZK2` (One-Tree BAVC, строгий QROM ≥ 128 бит)

- Добавлены [docs/T29.md](T29.md), `src/trsd_zk_v2.py`, `experiments/t29_tzk2_one_tree_bavc.py`, `tests/test_t29_tzk2_one_tree_bavc.py` (5 проверок), `results/t29_tzk2_one_tree_bavc.txt`.
- На коридоре `(16, 8, 16, 360)` (`pk = 212 Б`) получены размеры `tzk2-fast` **4 841 Б**, `tzk2-small` **4 361 Б**, `tzk2-compact` **3 849 Б** при строгих ROM = `130.42` бит и QROM = `128.42` бит; `verify_trsd_v02_gf16_any` сохраняет полную обратную совместимость со всеми 9 вызовами T26 (`TZK1`).

## T30 · 21 декабря 2026 · Полный constant-time C99-движок `TZK2` и `AES-128-CTR`

- Добавлены [docs/T30.md](T30.md), `c_accel/trsd_tzk2.c`, `experiments/t30_c99_aesni_ct_engine.py`, `tests/test_t30_c99_aesni_ct_engine.py` (4 проверки), `results/t30_c99_aesni_ct_engine.txt`; в `src/trsd_zk_v2.py` добавлены `AES-128-CTR/MMO` для BAVC/VOLE и обёртка `TZK2CEngine` / `load_tzk2_c_engine` с прозрачным откатом на Python stdlib.
- Подтверждена бит-в-бит идентичность (`python-stdlib == c99-portable == c99-aesni-pclmul`) и FIPS 197 KATs; статический constant-time аудит (0 таблиц S-box в C, bitsliced Бояр–Перальта, безветвящиеся `ct_gf16_emb`/`assemble_ext_vector_ct`/`prover_deg3_coeffs_ct`, `volatile` очистка `ct_memzero`) пройден 9/9.

## T31 и итоги Этапа 7 · 21 декабря 2026 · Финальные бенчмарки и препринт v2.0

- **Что выполнено:** [итоги Этапа 7](T31_stage7_summary.md), обновлённый [препринт TRSD v0.2 (v2.0)](preprint_trsd_v02.md), `experiments/t31_stage7_benchmarks.py`, `results/t31_stage7_benchmarks.{txt,json}`; обновлены `papers/README.md`, `docs/status.md`, `README.md`.
- **Ключевые результаты Этапа 7 на `(GF(16), 8, 16, 360)` (`pk = 212 Б`, строгий ROM `130.42` / QROM `128.42` бит, Intel Xeon @ 2.30 ГГц, `gcc 13.3.0`, CPython 3.12.16):**
  - `tzk2-fast` (`4 841 Б`): `python-stdlib` `10 860.4 / 10 718.1 мс`, `c99-portable` (CT) `162.12 / 152.53 мс`, `c99-aesni-pclmul` **`8.57 / 6.97 мс`** (min `7.20 / 6.83 мс`, `< 10 мс`, `1 267× / 1 538×` к Python), 3-сторонняя бит-в-бит идентичность `True`.
  - `tzk2-small` (`4 361 Б`): `python-stdlib` `36 843.5 / 36 598.0 мс`, `c99-portable` (CT) `541.04 / 531.38 мс`, `c99-aesni-pclmul` **`25.82 / 24.25 мс`**, 3-сторонняя бит-в-бит идентичность `True`.
  - `tzk2-compact` (`3 849 Б`): `python-stdlib` `255 791.9 мс` (перекрёстно проверено в C99), `c99-portable` (CT) `3 767.86 / 3 738.05 мс`, `c99-aesni-pclmul` **`184.42 / 166.17 мс`**, 3-сторонняя бит-в-бит идентичность `True`.
- **Честные ограничения:** средняя стойкость TRSD v0.2 не доказана, внешний криптоанализ вызовов `results/t26_challenges/` ещё не проводился; статический (9/9 PASS) и базовый временной аудит не заменяют формального `dudect`/маскирования; проект не предназначен для продакшена. Модели `src/trsd.py`, `src/fixture.py`, `results/example.json`, `src/trsd_v02.py` и `TZK1` (`src/trsd_zk_proto.py`) не изменялись.

## Этап 8 (T32–T38) и релиз `v0.2.0` · 21 декабря 2026 · Контракт подписи, 4-сторонняя совместимость и англоязычный препринт IACR ePrint

- **Что выполнено:**
  - [T32](T32.md) и `src/trsd_signature.py`: спецификация и Python-реализация интерфейса `TRSD-SIG-v1` (`KeyGen`, `Sign` с обязательной самопроверкой, `Verify` с доменной привязкой $B(p,\mathrm{pk},M)$ и строгим отклонением `TZK1`).
  - [T33](T33.md): формализация эксперимента EUF-CMA в QROM, доказанная лемма об инъективности $B(p,\mathrm{pk},M)$, условная теорема $\varepsilon_0 \le \min\{1, \delta_S + \delta_E + L\rho(T,Q_H)\}$ и явная таблица 4 открытых обязательств доказательства (оценка soundness `128.42` бит не заменяет доказательства EUF-CMA).
  - [T34](T34.md)–T36 (`results/t34_vectors.json`, `.github/workflows/tests.yml`, `rust/src/lib.rs`, `rust/tests/t34.rs`): канонические KAT-векторы и 4-сторонняя побайтовая совместимость (`python-stdlib`, `c99-portable`, `c99-aesni-pclmul`, независимый Rust-верификатор).
  - [T37](T37.md) (`results/t37_verify.json`): кросс-архитектурные замеры `Verify` на переносимом `c99-portable` на реальных раннерах GitHub Actions (AMD EPYC 9V74, Intel Core i7-8700B, ARM64 `0x41/0xd49`, 63/63 замеров приняты).
  - **T38** ([`docs/eprint/trsd_v02_eprint.tex`](eprint/trsd_v02_eprint.tex), [`docs/eprint/references.bib`](eprint/references.bib), [`docs/eprint/README.md`](eprint/README.md)): полноценный англоязычный LaTeX-препринт для IACR ePrint, объединяющий T01–T37, настройка тем репозитория (`post-quantum-cryptography`, `zero-knowledge`, `voleith`, `pqc`, `tensor-rank`, `cryptography`), лицензия `Apache-2.0` и фиксация тега релиза `v0.2.0`.
- **Реально запущенные проверки (T38):**
  - LaTeX (`pdfTeX 3.141592653-2.6-1.40.25`, `BibTeX 0.99d`, TeX Live 2023/Debian): `pdflatex` + `bibtex` + `pdflatex` × 3 и проверка `pdftotext` → **18 страниц (`508 271` Б), оглавление с номерами страниц, 30/30 ссылок в `References`, `0` `??`, `0` `[?]`, 0 ошибок, 0 предупреждений, 0 `Undefined`, 0 `Overfull \hbox`** (временные файлы очищены и добавлены в `.gitignore`; собранный PDF прикреплён ассетом к GitHub Release `v0.2.0`).
  - CPython 3.12.16 + GCC 13.3.0: `python3 -m unittest discover -s tests -v` → **218 тестов, 0 failed, 10 skipped** (4 `T08_SOURCE`, 2 `MSOLVE`, 3 `SINGULAR`, 1 `TRSD_T34_FULL`); `python3 -m experiments.example` → `OK`; `python3 -m experiments.example_v02` → 6/6 `valid=True`; `python3 -m experiments.t26_challenge_ladder --verify-dir results/t26_challenges` → 9/9 `OK=True`, 7/7 `TZK1=True`.
  - Эталонные файлы `src/trsd.py`, `src/fixture.py`, `results/example.json`, `src/trsd_v02.py` не изменялись.
- **Честные ограничения и следующие шаги:** статус проекта строго *research-grade only*. Средняя стойкость TRSD v0.2 не доказана, независимый внешний криптоанализ лестницы T26 ещё не проводился, формальное доказательство EUF-CMA в QROM (4 обязательства T33) не завершено, а статический/базовый временной аудит не заменяет `dudect`/`ctgrind`, анализа ассемблера, маскирования и продакшен-аудита.








