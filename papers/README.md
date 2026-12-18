# T01 · Сравнение первоисточников

18 декабря 2026 года. Таблица составлена по присланным черновикам README.md и novelty.md с проверкой ключевых утверждений. Если доступна только аннотация, вывод ограничен её содержанием. DOI вида 10.48550 указывает на препринт.

| Источник и проверенное место | Дано | Цель | Распределение и отличие от v0.1 |
|---|---|---|---|
| A. Emad, O. Milenkovic (2011), [Information Theoretic Bounds for Tensor Rank Minimization over Finite Fields](https://arxiv.org/pdf/1103.4435), v2, §II, [DOI](https://doi.org/10.48550/arXiv.1103.4435) | Случайные линейные измерения тензора порядка d | Восстановить исходный тензор | Независимые равномерные строки, равномерный тензор среди имеющих ранг ≤ r. При d=3 без шума совпадает закон оператора. В v0.1 случайны факторы |
| V. Y. F. Tan, L. Balzano, S. C. Draper (2012), [Rank Minimization over Finite Fields](https://doi.org/10.1109/TIT.2011.2178017), [аннотация](https://arxiv.org/abs/1104.4302) | Измерения матрицы | Восстановить матрицу | Случайные измерения, порядок 2 |
| J. Håstad (1990), [Tensor rank is NP-complete](https://doi.org/10.1016/0196-6774(90)90014-6), аннотация | Явный тензор и граница ранга | Проверить ранг | Худший случай, без модели генерации v0.1 |
| J. Yang (2024), [Low-Rank Tensor Decomposition over Finite Fields](https://arxiv.org/pdf/2401.06857), v4, теоремы 1 и 2, [DOI](https://doi.org/10.48550/arXiv.2401.06857) | Полный тензор или тензор с пропусками | Найти разложение или решить вопрос существования | Произвольный вход. Пропуски соответствуют координатным проекциям |
| S. Kopparty, A. Potukuchi (2018), [Syndrome decoding of Reed-Muller codes and tensor decomposition over finite fields](https://doi.org/10.1137/1.9781611975031.44), [аннотация](https://arxiv.org/abs/1712.06039) | Синдром кода Рида — Маллера | Декодировать ошибки | Случайные ошибки при специальной структуре кода |
| A. K. Narayanan (2025), [Trapdoor one-way functions from tensors](https://opencryptology.org/2025/624), обновление аннотации к алгоритму 1 | Структурированное полилинейное отображение и его значение | Найти прообраз | Скрытая структура публичного тензора. Автор отозвал утверждение о стойкости основной конструкции |
| Y. Liu, Y. Qiao, G. Tang, C. Zhang (2026), [The planted tensor problem over finite fields](https://arxiv.org/abs/2609.31256), аннотация, [DOI](https://doi.org/10.48550/arXiv.2609.31256) | Знакопеременное билинейное отображение | Найти изотропное подпространство | Отображение случайно при условии обнуления на выбранном подпространстве |
| J. A. Rhodes (2009), [A concise proof of Kruskal’s theorem on tensor decomposition](https://arxiv.org/pdf/0901.1796), §2 и теорема 3, [DOI](https://doi.org/10.48550/arXiv.0901.1796) | Известное разложение | Установить существенную единственность | Детерминированное условие для произвольного поля |

[Выводы и ограничения поиска](../docs/novelty.md)

## Дополнение T06

Ron Shaw, Neil Gordon, Hans Havlicek. [Aspects of the Segre variety S₁,₁,₁(2)](https://doi.org/10.1007/s10623-011-9508-y), Designs, Codes and Cryptography 62, 225–239 (2012). [§4.1](https://www.geometrie.tuwien.ac.at/havlicek/pub/aspects.pdf#page=8) описывает орбиты и секущие. [Пересчёт в кратности T05](../docs/multiplicity.md).
