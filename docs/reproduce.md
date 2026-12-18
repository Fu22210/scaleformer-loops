# Как повторить эксперименты

[Главная](../README.md) · [Протокол](protocol.md) · [Результаты](results.md)

Все команды до раздела про ETTh1 выполняются из корня проекта. Подойдёт Python 3.10 или 3.11. Первая команда работает на стандартной библиотеке.

```bash
python -m loops
```

## 1. Пересобрать таблицы и рисунки без обучения

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m loops.report --out scratch/results
python -m loops.figures --results scratch/results --out scratch/figures
```

В PowerShell окружение активируется командой `.venv\Scripts\Activate.ps1`. Для расчёта таблиц достаточно файлов из [evidence](../evidence). Установленная видеокарта и доступ к сети на этом этапе не нужны. Команды без `--out` обновят опубликованные таблицы и рисунки в рабочей копии.

Для ноутбука и тестов нужны дополнительные пакеты.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check loops baselines/etth1 tests
```

Модуль тестов PyTorch пропускается в окружении без нужных библиотек. Для проверки механизма дополнительно установите `requirements-train.txt`.

## 2. Загрузить проверенные исходные данные

```bash
python -m loops.data ili exchange etth1
python -m loops.baselines --out scratch/baselines.csv
```

Можно выбрать один ряд, например `python -m loops.data ili`. Загрузчик сверяет SHA‑256 до первой записи и при каждом повторном вызове. Данные и обученные веса исключены из Git.

Скрипт `loops.baselines` рассчитывает прогноз последнего значения, среднего по контексту, сезонный прогноз ILI и Ridge. Регуляризация Ridge выбирается по валидации из 0,01, 1, 100 и 10 000. Сезонный прогноз использует 52 известные недели. У трансформера доступны 32 недели, поэтому контекст у этих моделей различается.

### Дополнительные файлы

Все три архива можно хранить рядом с папкой проекта. Для работы с таблицами достаточно содержимого репозитория.

| Архив | Что внутри | Для чего нужен |
|---|---|---|
| [`scaleformer-forecasts.zip`](https://github.com/Fu22210/scaleformer-loops/releases/download/v1.0.0/scaleformer-forecasts.zip) | Прогнозы 600 обучений, промежуточные выходы и дополнительный период ETTh1 | Пересчитать ошибки с нуля в разделе 6 |
| [`scaleformer-etth1-weights.zip`](https://github.com/Fu22210/scaleformer-loops/releases/download/v1.0.0/scaleformer-etth1-weights.zip) | 200 чекпойнтов ETTh1 и настройки обучения | [Повторить измерение на новых датах](etth1.md#из-готовых-весов) |
| [`scaleformer-weights.zip`](https://github.com/Fu22210/scaleformer-loops/releases/download/v1.0.0/scaleformer-weights.zip) | 20 моделей Informer-MSA на ILI, четыре горизонта по пять повторов | Получить прогноз из весов или измерить время в разделе 5 |

Если скачаны все три файла, из корня проекта можно проверить их целостность командой `(cd .. && shasum -a 256 -c scaleformer-loops/configs/artifacts.sha256)`. При другом имени каталога измените путь к [списку контрольных сумм](../configs/artifacts.sha256).

### Получить прогноз без обучения

Для готовых чекпойнтов нужен отдельный архив `scaleformer-weights.zip`. После распаковки в корне проекта должна появиться папка `reference` с двадцатью файлами `.pth`. Тот же формат получается при обучении с флагом `--keep-weights`. Перед загрузкой можно проверить файлы архива по [контрольным суммам](../configs/reference.sha256).

```bash
python -m pip install -r requirements-train.txt
python -m loops.data ili
shasum -a 256 -c configs/reference.sha256
python vendor/scaleformer/predict.py --horizon 24 --repeat 0 --window 96
```

В `scratch/prediction.csv` появятся наблюдаемое значение и четыре прогноза для каждой недели и каждого канала. Строки прогноза восстановлены в исходных единицах. Команда также печатает MSE по семи стандартизованным каналам. Индекс `--window` начинается с 1. Для 24 и 32 недель доступны 160 окон, для 48 и 64 недель доступны 128. Параметр `--repeat` выбирает одно из пяти обучений от 0 до 4.

Новая оценка использует случайные индексы внимания из CPU-проверки. Графики в README построены по прогнозам, сохранённым после обучения. [Протокол](protocol.md) объясняет небольшие численные расхождения. Для локально обученных весов задайте `--weights runs/depth/reference` и пропустите сверку хешей исходного архива.

## 3. Проверить один запуск

```bash
python -m pip install -r requirements-train.txt
python -m loops.train --repeats 1 --epochs 1 --output scratch/smoke
python -m loops.collect --runs scratch/smoke --out scratch/check
python -m loops.report --evidence scratch/check --out scratch/check-report
```

По умолчанию запускается InformerMS с адаптивной потерей, общими весами и переносом черновика на ILI‑24. Одна эпоха проверяет весь путь от CSV до таблицы. Для полноценной оценки нужны исходные бюджет обучения и повторы.

При наличии CUDA выбирается одна видеокарта. Запись `CUDA_VISIBLE_DEVICES=0 python -m loops.train` выбирает первую доступную карту. Запись `CUDA_VISIBLE_DEVICES='' python -m loops.train` включает CPU. Ограничить число потоков CPU можно через `--threads 1`.

Каждая конфигурация записывается в отдельный каталог. Запуск останавливается при совпадении имён, чтобы сохранить предыдущий результат. Используйте новый `--output` для следующего опыта. В `train.log` остаётся ход обучения. В `results/` у каждого повтора есть `metrics.npy` и `forecasts.npz`. Файл `DONE` создаётся после записи всех прогнозов.

## 4. Сравнить общие и раздельные веса

Для сравнения на одном горизонте достаточно следующей подгруппы. Параметр `--all` раскрывает все варианты, подходящие под заданные фильтры. `--dry-run` печатает план без обучения.

```bash
python -m loops.train --paired --all --horizon 24 --dry-run
python -m loops.train --paired --all --horizon 24 --output runs/paired24
python -m loops.collect --runs runs/paired24 --out scratch/paired24
python -m loops.report --evidence scratch/paired24 --out scratch/paired24-results
```

Файл `weight_sharing.csv` содержит среднюю парную разницу ошибок. В `pairs.csv` видны отдельные seed. В `feedback_gain.csv` приведён выигрыш от передачи черновика для каждой схемы весов. Столбец `interaction` равен выигрышу при общих весах за вычетом выигрыша при раздельных. Флаг `--paired` всегда создаёт новый процесс на каждую инициализацию.

Внутри каждой группы из четырёх вариантов совпадают горизонт, seed и тип устройства. Для точного выбора CPU или GPU сверяйтесь со столбцом `device` в [журнале запусков](../evidence/runs.csv). В запусках на CPU с seed 7 использовались три потока, с seed 17 — три потока для 32 и 48 недель и один для 24 и 64 недель, с seed 27 — один. Эти значения учтены в команде обучения. Для собственного сравнения можно явно задать общий бюджет через `--threads`.

### Полная сетка

Список [configs/main.csv](../configs/main.csv) задаёт основную серию. Указанные ниже команды требуют значительных вычислительных ресурсов. Выходные каталоги каждого примера независимы.

```bash
python -m loops.train --all --dry-run
python -m loops.train --all --output runs/main --keep-weights
python -m loops.train --paired --all --output runs/paired
python -m loops.collect --runs runs/main runs/paired --out scratch/full
python -m loops.report --evidence scratch/full --out scratch/full-results
```

По умолчанию после записи прогнозов чекпойнт удаляется. `--keep-weights` оставляет его на диске. Сохранение весов всей сетки требует десятков гигабайт. Для исследования глубины достаточно следующей группы из 20 чекпойнтов.

## 5. Повторить измерение глубины и времени

```bash
python -m loops.train --all --dataset ili --model InformerMS --loss adaptive \
  --variant official --keep-weights --output runs/depth
python -m loops.collect --runs runs/depth --out scratch/depth
python vendor/scaleformer/choose_depth.py --weights runs/depth/reference \
  --out scratch/depth/cpu --verify-gate --timing-rounds 3
python vendor/scaleformer/exit_probe.py --weights runs/depth/reference --out scratch/depth/cpu
python -m loops.report --evidence scratch/depth --out scratch/depth-results
python -m loops.examples --runs runs/depth --out scratch/depth
```

В `prefix.csv` появляется глубина, выбранная на валидации. `gate.csv` описывает динамический выход по изменению черновика, `timings.csv` содержит время прямого прохода на пакете из 32 окон. Время подготовки данных, установки seed и расчёта ошибки в замер не включено. Время политики `selected` составлено из замеров соответствующих фиксированных глубин. Сравнивать задержку между разными компьютерами напрямую нельзя.

## 6. Пересчитать ошибки по архиву прогнозов

Для просмотра результатов архив не требуется. Отдельный `scaleformer-forecasts.zip` содержит массивы прогнозов с сохранённой точностью, без дублирования исходных наблюдений. Если он лежит рядом с каталогом проекта, после шага 2 выполните команды ниже.

```bash
python -m loops.collect --archive ../scaleformer-forecasts.zip --out scratch/replay
python -m loops.examples --archive ../scaleformer-forecasts.zip --out scratch/replay
python -m loops.report --evidence scratch/replay --out scratch/replay-results
python baselines/etth1/archive.py ../scaleformer-forecasts.zip
python baselines/etth1/transfer_report.py --archive ../scaleformer-forecasts.zip --out scratch/etth1-tables
```

`loops.collect` проверяет размеры массивов, конечность значений, совпадение исходных метрик с пересчитанными MAE и MSE и равенство суммарной ошибки её составляющим. Данные отдельного замера на CPU хранятся в `evidence/cpu`. Для их проверки используется шаг 1.

Собрать такой же архив из своих запусков можно командой `python -m loops.collect --runs runs/main runs/paired --pack scratch/forecasts.zip --out scratch/packed`. В целях сохранности этот режим создаёт только новый ZIP.

## 7. Повторить эксперимент на ETTh1

[Базовый эксперимент](../baselines/etth1/README.md) сравнивает модели при двух бюджетах. [Дополнительная проверка](etth1.md#как-повторить) охватывает все 15 способов распределить веса и ещё 125 дней. После обучения и оценки из корня проекта можно добавить собственные данные ETTh1 в архив из раздела 6.

```bash
python baselines/etth1/archive.py scratch/forecasts.zip \
  --tables baselines/etth1/analysis-output \
  --append baselines/etth1/results baselines/etth1/extended \
           baselines/etth1/partial baselines/etth1/analysis-output
```

## Воспроизводимость

В вычислениях использовались CPU и GPU, Python 3.10–3.12 и разные версии PyTorch. Перезапуск на другом устройстве может изменить результат из-за реализации операций и случайного выбора позиций внимания. Ориентир для проверки расчётов по готовым прогнозам — совпадение с сохранёнными метриками в пределах численной точности. Для повторного обучения сравнивайте распределения по запускам.

Главные проверки выполняются локально через `python -m pytest -q`. [GitHub Actions](../.github/workflows/tests.yml) разделяет анализ таблиц и тесты модели на CPU.

### Сверка с PDF статьи

Если установлен `pdftotext` из Poppler и сохранён [PDF версии v4](https://arxiv.org/pdf/2206.04038v4), команда `python -m loops.article scaleformer.pdf` заново извлечёт 360 пар MSE и MAE из таблиц 1, 5 и 7 и сравнит их с `evidence/paper.csv`. Размеры таблиц и их порядок проверены на версии v4. Печатные числа отделены от собственных измерений.
