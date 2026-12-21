# Итоги Этапа 7 (T29–T31): протокол `TZK2` (One-Tree BAVC, строгий QROM ≥ 128 бит, constant-time C99 `AES-NI`) и финальные бенчмарки

21 декабря 2026 года. Этап 7 выполнен в трёх последовательных Pull Request ([T29](T29.md), [T30](T30.md), T31) без изменения эталонных файлов `src/trsd.py`, `src/fixture.py`, `results/example.json`, `src/trsd_v02.py` и с сохранением 100% обратной совместимости с `TZK1` (`src/trsd_zk_proto.py`) и всеми 9 вызовами из [`results/t26_challenges/`](../results/t26_challenges/).

---

## 1. Выполненные задачи Этапа 7

| Задача | PR | Ключевые артефакты | Главный результат |
|---|---|---|---|
| **T29** | PR #20 | [`src/trsd_zk_v2.py`](../src/trsd_zk_v2.py), [`docs/T29.md`](T29.md), [`experiments/t29_tzk2_one_tree_bavc.py`](../experiments/t29_tzk2_one_tree_bavc.py), [`tests/test_t29_tzk2_one_tree_bavc.py`](../tests/test_t29_tzk2_one_tree_bavc.py) | Реализован протокол **`TZK2`** на едином перемежающемся дереве **One-Tree BAVC** с заголовком 89 Б, каноническим нулевым заполнением и строгим **ROM = 130.42 бит / QROM = 128.42 бит** ($\ge 128$ бит во всех профилях). Размер сжат до **3 849 / 4 361 / 4 841 Б** (−592..−1 392 Б к `TZK1`). Единый верификатор `verify_trsd_v02_gf16_any` проверяет все 7/7 `TZK1`-вызовов T26. |
| **T30** | PR #21 | [`c_accel/trsd_tzk2.c`](../c_accel/trsd_tzk2.c), [`docs/T30.md`](T30.md), [`experiments/t30_c99_aesni_ct_engine.py`](../experiments/t30_c99_aesni_ct_engine.py), [`tests/test_t30_c99_aesni_ct_engine.py`](../tests/test_t30_c99_aesni_ct_engine.py) | Внутри BAVC/VOLE `SHAKE-256` заменён на доменно-разделённый **`AES-128-CTR/MMO`** (FIPS 197 KATs OK). Полный цикл `prove`/`verify` перенесён в самостоятельный constant-time C99-движок (`AES-NI + PCLMULQDQ + AVX2` + переносимый bitsliced AES-128 Бояра–Перальты с **0 таблиц S-box** + прозрачный откат на Python stdlib). Подтверждена **бит-в-бит идентичность** и статический CT-аудит (9/9 PASS). |
| **T31** | PR #22 | [`experiments/t31_stage7_benchmarks.py`](../experiments/t31_stage7_benchmarks.py), [`results/t31_stage7_benchmarks.txt`](../results/t31_stage7_benchmarks.txt), [`results/t31_stage7_benchmarks.json`](../results/t31_stage7_benchmarks.json), [`docs/preprint_trsd_v02.md`](preprint_trsd_v02.md), [`docs/T31_stage7_summary.md`](T31_stage7_summary.md) | Проведены воспроизводимые многопроходные бенчмарки всех 3 бэкендов по всем 3 профилям `TZK2`, обновлена таблица сравнения с **NIST PQC Round 2** в препринте (v2.0), обновлены `papers/README.md`, `docs/status.md`, `docs/HANDOFF.md`, `README.md`. |

---

## 2. Финальные воспроизводимые бенчмарки `TZK2` на `(GF(16), n=8, R=16, m=360)`

Среда: CPython 3.12.16, `gcc 13.3.0`, `Intel(R) Xeon(R) CPU @ 2.30GHz` (`x86_64`, `aes`, `pclmulqdq`, `avx2`). Детерминированное расписание публичных солей `_salt_for(r)` (`30 / 15 / 5` солей для `c99-aesni-pclmul`, `5 / 3 / 2` для `c99-portable`, `1` для `python-stdlib`). Полный протокол: [`results/t31_stage7_benchmarks.txt`](../results/t31_stage7_benchmarks.txt).

| Профиль `TZK2` | Размер (Б) | `pk+sig` (Б) | ROM / QROM (бит) | `python-stdlib` (мс) | `c99-portable` CT (мс) | `c99-aesni-pclmul` med (min) (мс) | Ускорение vs Python | 3-сторонний `==` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `tzk2-fast` (`L_tot=20 480`) | **4 841** | 5 053 | **130.42 / 128.42** | 10 860.4 / 10 718.1 | 162.12 / 152.53 | **8.57 / 6.97** *(7.20 / 6.83)* | **1 267× / 1 538×** | `True` |
| `tzk2-small` (`L_tot=73 728`) | **4 361** | 4 573 | **130.42 / 128.42** | 36 843.5 / 36 598.0 | 541.04 / 531.38 | **25.82 / 24.25** *(24.64 / 23.96)* | **1 427× / 1 509×** | `True` |
| `tzk2-compact` (`L_tot=524 288`) | **3 849** | 4 061 | **130.42 / 128.42** | 255 791.9 / *(C-ver)* | 3 767.86 / 3 738.05 | **184.42 / 166.17** *(174.27 / 165.27)* | **1 387×** | `True` |

---

## 3. Сравнение с NIST PQC Additional Signatures Round 2 (Category I)

| Схема (Round 2 / FIPS) | `pk` (Б) | `sig` (Б) | `pk+sig` (Б) | Статус NIST IR 8610 (май 2026) |
|---|---:|---:|---:|---|
| **FAEST-128s / 128f** (v2.0) | 32 | 4 506 / 5 924 | 4 538 / 5 956 | Прошёл в Round 3 |
| **FAEST-EM-128s / 128f** (v2.0) | 32 | 3 906 / 5 060 | 3 938 / 5 092 | Прошёл в Round 3 |
| **SDitH2-L1-gf2-short / fast** (v2.0) | 70 | 3 705 / 4 484 | 3 775 / 4 554 | Прошёл в Round 3 |
| **MQOM2-L1-gf2-short-5r / gf16-fast-5r** (v2.0) | 52 / 60 | 2 820 / 3 280 | 2 872 / 3 340 | Прошёл в Round 3 |
| **PERK-1-Short / Fast** (v2.1–v2.2) | ~104 | `3.48 / 4.32 kB` | `~3.58 / ~4.42 kB` | Отклонён в Round 2 |
| **Mirath-1b-Short / Fast** (v2.0) | 57 | 2 990 / 3 456 | 3 047 / 3 513 | Отклонён в Round 2 |
| *SLH-DSA-SHAKE-128s* (FIPS 205) | 32 | 7 856 | 7 888 | Стандарт FIPS 205 |
| **TRSD v0.2 + `TZK2-compact`** *(прототип)* | **212** | **3 849** | **4 061** | *Исследовательский прототип* |
| **TRSD v0.2 + `TZK2-small`** *(прототип)* | **212** | **4 361** | **4 573** | *Исследовательский прототип* |
| **TRSD v0.2 + `TZK2-fast`** *(прототип)* | **212** | **4 841** | **5 053** | *Исследовательский прототип* |

---

## 4. Честные ограничения

1. **Средняя стойкость TRSD v0.2 не доказана**, а независимый внешний криптоанализ вызовов [`results/t26_challenges/`](../results/t26_challenges/) ещё не проводился.
2. **Не предназначено для продакшена:** статический аудит (9/9 PASS) и базовая временная проверка `c_accel/trsd_tzk2.c` не заменяют формального side-channel анализа (`dudect`, `valgrind`/`ctgrind`, анализ машинного кода, маскирование от энерго/EM-атак); чистый Python (`src/trsd_zk_v2.py`) не является constant-time.
3. **Объективные границы размера и скорости:** при немодифицированной задаче TRSD v0.2 (`wit = 192 Б`, `pk = 212 Б`) нижняя граница размера `TZK2` равна $57 + 256\tau + 16\,T_{\text{open}}$ (`3 849 Б` при $\tau=8$), а публичный ключ `212 Б` в 3–4× больше `MQOM2`/`Mirath`/`SDitH2`.
4. **Скорость на 2.30 ГГц:** `tzk2-fast` стабильно укладывается в `< 10 мс` (**8.57 / 6.97 мс** медиана, **7.20 / 6.83 мс** минимум), тогда как профили с глубокими деревьями (`tzk2-small` 73.7 тыс. листьев и `tzk2-compact` 524.3 тыс. листьев) требуют **25.8 / 24.3 мс** и **184.4 / 166.2 мс** на одном облачном ядре 2.30 ГГц.
