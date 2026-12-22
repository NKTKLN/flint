# 🪨 Как обучать модели с FLINT

[English](usage.md) · [README](../README.ru.md)

Выполняйте блоки Python по порядку в одном сеансе. Вы обучите классификатор на CPU, проверите его прогнозы и продолжите обучение из контрольной точки. Данные создаются локально.

## 📦 Установка

В корне репозитория FLINT установите зависимости через uv. По умолчанию uv выберет Python 3.14. Пример также работает на Python 3.13.

```sh
uv sync --locked
```

Для быстрой проверки запустите [линейную регрессию](../examples/regression.py). В текущем каталоге появится график `loss.png`.

```sh
uv run --locked python examples/regression.py
```

Для работы с классификатором откройте интерактивный сеанс Python.

```sh
uv run --locked python
```

Если хотите использовать FLINT в другом проекте, активируйте виртуальное окружение этого проекта и выполните следующую команду из каталога FLINT. При такой установке изменения исходного кода будут доступны без переустановки.

```sh
python -m pip install -e .
```

## 1. Подготовьте данные

Каждый батч содержит входные признаки и правильные ответы. У каждого примера четыре признака. Класс зависит от знака суммы первых двух. Последние 64 примера оставим для проверки модели.

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from flint import (
    EpochSchedule,
    EveryNIntervals,
    NullProgress,
    OptimizationConfig,
    OptimizationEngine,
    Trainer,
    ValLossEarlyStopping,
)

torch.manual_seed(42)
x = torch.randn(320, 4)
y = (x[:, 0] + x[:, 1] > 0).long()
train = DataLoader(TensorDataset(x[:256], y[:256]), batch_size=32, shuffle=True)
val = DataLoader(TensorDataset(x[256:], y[256:]), batch_size=32)
```

## 2. Создайте тренер

Для каждого примера модель выдаёт два логита. Функция `CrossEntropyLoss` принимает их напрямую, без softmax. Метки классов должны быть целыми числами типа `long`. Для регрессии с одним выходом используйте вещественные целевые значения той же формы, что и прогноз.

```python
def make_trainer():
    model = nn.Linear(4, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    config = OptimizationConfig(amp="off", accumulation_steps=2, grad_clip_norm=1.0)
    engine = OptimizationEngine(optimizer, config=config)
    return Trainer(
        model, nn.CrossEntropyLoss(), engine, device="cpu", progress=NullProgress()
    )


trainer = make_trainer()
```

Градиенты накапливаются за два батча. За одну эпоху тренер обработает восемь батчей и четыре раза обновит веса. Чтобы видеть индикатор прогресса, уберите аргумент `progress=NullProgress()`.

## 3. Запустите обучение

В конце каждой эпохи тренер проверяет модель на выборке `val`. Функция из списка `callbacks` получает отчёт и печатает потери и метрики. Каждые две эпохи FLINT сохраняет отдельную контрольную точку в каталоге `checkpoints/`.

```python
trainer.fit(
    train,
    val,
    schedule=EpochSchedule(6),
    callbacks=[lambda report: print(report.values)],
    checkpointer=EveryNIntervals("checkpoints", every=2),
)
history = trainer.state_store.history
print(history.axis, history["val_loss"][-1])
```

Метод `fit` возвращает `None`. История хранится в `trainer.state_store.history`. Если вы не передали проверочную выборку, используйте только ряд `history["train_loss"]`.

| Расписание | Когда использовать |
| --- | --- |
| `EpochSchedule(6)` | Нужно шесть раз пройти всю обучающую выборку. |
| `StepSchedule(engine, max_steps=100, eval_every=20)` | Нужна проверка после каждых 20 обновлений весов. Передайте тот же объект `engine`, что и в тренер. В примере он создаётся внутри `make_trainer`. |
| `TokenSchedule(budget=100000, eval_every=10000, pad_id=0)` | Нужно учитывать число входных токенов и пропускать заполнители с идентификатором 0. |

Импортируйте расписания из `flint`. Для шагов и токенов стройте график по `history.axis`, а подпись оси возьмите из `history.unit`. Функция в следующем разделе нумерует точки по эпохам.

## 4. Проверьте модель и постройте график

Метод `evaluate` возвращает значение функции потерь и словарь метрик. Здесь словарь пуст, поэтому точность вычислим по прогнозам вручную. Важно сохранить порядок проверочных примеров, иначе прогнозы и метки не совпадут по индексам.

```python
from flint.viz import plot_training_history

loss, metrics = trainer.evaluate(val)
logits = trainer.predict(val)
labels = logits.argmax(dim=1)
accuracy = (labels == y[256:]).float().mean().item()
print(f"loss={loss:.4f} accuracy={accuracy:.1%}", metrics)
plot_training_history(
    history["train_loss"],
    history["val_loss"],
    filename="classifier-loss.png",
    show_fig=False,
)
```

Откройте `classifier-loss.png` или задайте `show_fig=True` для интерактивного просмотра. В модуле `flint.viz` также есть `plot_confusion_matrix` для матрицы ошибок и `plot_attention_matrix` для карт внимания.

## 5. Продолжите обучение с ранней остановкой

Сохраните состояние после шестой эпохи. Если вы перезапустили Python после сохранения, повторите разделы 1 и 2 и начните следующий блок со строки `resumed = make_trainer()`, предварительно задав `path`. Загружайте только контрольные точки из доверенных источников.

```python
from pathlib import Path

path = Path("checkpoints/classifier.pt")
trainer.state_store.save(path, interval=history.axis[-1])
resumed = make_trainer()
last = resumed.state_store.load(path, map_location="cpu")
resumed.fit(
    train,
    val,
    start_interval=last + 1,
    schedule=EpochSchedule(10),
    early_stopping=ValLossEarlyStopping(patience=2, restore_best_weights=True),
)
print(resumed.state_store.history.axis)
```

Обучение продолжится с седьмой эпохи. Значение 10 задаёт последнюю эпоху, поэтому осталось максимум четыре. FLINT восстанавливает веса, состояние оптимизации и историю. Порядок перемешивания данных и счётчик ранней остановки придётся учитывать отдельно.

После двух проверок подряд без улучшения потерь обучение остановится. При выходе из `fit` тренер вернёт лучшие веса за этот вызов. История сохранит и более поздние результаты. Чтобы оценить восстановленную модель, вызовите `resumed.evaluate(val)`.

## 🔧 Частые вопросы

| Проблема | Что проверить |
| --- | --- |
| Не импортируется Trainer | Выведите `flint.__file__` в активном окружении. Название дистрибутива — `flint-torch`, имя для импорта — `flint`. |
| Нет val_loss | Передайте в `fit` второй загрузчик данных. |
| Ошибка start_interval | Общее число эпох должно превышать номер последней завершённой эпохи. |
| На сервере не открывается окно | Укажите имя файла и задайте `show_fig=False`. |
