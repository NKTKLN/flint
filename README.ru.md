# 🪨 FLINT

[English](README.md)

**FLINT** — гибкая библиотека для итеративного обучения нейронных сетей на PyTorch.
Вы задаёте модель, функцию потерь, оптимизатор и загрузчики данных. Библиотека выполняет цикл обучения, сохраняет метрики и помогает построить графики.

[Руководство по обучению, оценке и контрольным точкам](docs/usage.ru.md)

[Обучение на нескольких GPU · DDP, FSDP2 и HSDP (англ.)](docs/distributed.md)

## 📦 Установка через uv

В проекте с Python 3.13 или 3.14 установите текущую версию из ветки main.

```sh
uv add git+https://github.com/NKTKLN/flint.git@main
```

## 🚀 Первый запуск

Из корня репозитория установите зависимости через [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
```

Запустите [пример линейной регрессии](examples/regression.py). Он создаёт данные локально, обучает модель на CPU за восемь эпох и сохраняет график в `loss.png`.

```sh
uv run --locked python examples/regression.py
```

## Распознавание цифр MNIST

Откройте [ноутбук с MNIST](examples/mlp_mnist.ipynb) из корня репозитория. Выполните ячейки по порядку, чтобы обучить многослойный перцептрон, построить графики потерь и разобрать ошибки модели. При первом запуске MNIST загрузится в `~/.cache/flint`.

```sh
uv run --locked --extra mnist --with jupyterlab --with ipykernel jupyter lab examples/mlp_mnist.ipynb
```

## 📈 Работа с результатами

После вызова `trainer.fit` история доступна в `trainer.state_store.history`. Для графика потерь по эпохам передайте в `flint.viz.plot_training_history` ряды `train_loss` и `val_loss`. Для второго ряда нужен загрузчик проверочных данных.

| Модуль | Назначение |
| --- | --- |
| `flint.engine` | Обучение, валидация, ранняя остановка и контрольные точки |
| `flint.viz` | Графики потерь, матрицы ошибок и карты внимания |
| `flint.data` | Разбиение выборки и группировка примеров по длине |
| `flint.losses` и `flint.metrics` | Потери по токенам и метрики классификации |
| `flint.utils` | Настройки, логирование, сохранение моделей и уведомления |

## 🧪 Проверка

```sh
uv run --locked pytest --cov=src/flint/engine/trainer
```

## 📜 Лицензия

[MIT](LICENSE.md)
