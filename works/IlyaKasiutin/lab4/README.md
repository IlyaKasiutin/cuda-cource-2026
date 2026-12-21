# Lab 4: cuDNN Perceptron — Создание и обучение перцептрона для sin(x)

## Описание

Программа учит с нуля сеть `1 → 16 → 1` с `tanh` в скрытом слое и считает прогноз для новых `x`. Цель — `sin(x)` на `[-π, π]`. Вход сети — `x / π`. Это константа, в файл весов она не пишется.

Готовой модели, готового training loop и autograd в основном пути нет. PyTorch используется один раз, в `tests/step_check.py`, как эталон одного шага.

| Операция | Чем сделано |
| --- | --- |
| `z = x W1`, `p = h W2`, градиенты `W` и `dh` | cuBLAS `Sgemm` |
| `tanh` и её backward | cuDNN `cudnnActivationForward` / `cudnnActivationBackward` |
| прибавление bias, шаг SGD | свои Map-ядра |
| `dp = 2(p−y)/n`, `(p−y)²` и сумма квадратов батча | одно ядро `LossReduce`; при `n > 256` Map и отдельный Reduce |
| сумма градиента bias по батчу | своё ядро `SumColumns` |
| сборка батча и деление `x` на `π` | одно ядро `GatherScale` |
| перемешивание, эпохи, чекпоинт | свой код на C++ |

## Окружение

Замеры сняты на устройстве 0. В машине четыре одинаковые карты, программа берёт устройство по умолчанию.

- GPU: NVIDIA Quadro RTX 6000 (TU102), 24576 MiB, compute capability 7.5, 72 SM, L2 6 MiB
- Драйвер: 590.48.01
- CUDA Toolkit: 12.9.86 (nvcc), cuBLAS из этого toolkit, cuDNN 9.10.2
- ОС: Ubuntu 24.04.5 LTS, ядро 5.15.0-204-generic
- Компилятор: g++ 13.3.0, nvcc 12.9.86
- CMake: 3.28.3
- Флаги: `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75`, для `.cu` ещё `-lineinfo`
- Эталон шага: Python 3.12, PyTorch 2.11.0
- Данные: NumPy 2.5.3
- Профиль шага: Nsight Systems 2026.3.2, Nsight Compute
- Проверка памяти и барьеров: Compute Sanitizer 2025.2.1

## Компиляция

Из каталога лабораторной, с `nvcc` в `PATH`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --target submission
```

CMake ищет `cudnn.h` и `libcudnn` рядом с CUDA Toolkit и в `CUDNN_ROOT`. Если архитектура не задана, CMake ставит `75`.

## Запуск

```bash
./build/submission --help
./build/submission --mode train --input data/train.txt --output /tmp/lab4/model.ckpt
cp data/test_x.txt /tmp/lab4/test_x.txt
./build/submission --input /tmp/lab4/test_x.txt --output /tmp/lab4/pred.txt
./build/submission --mode eval --input /tmp/lab4/test_x.txt --output /tmp/lab4/pred.txt
```

Оба вызова `eval` читают одни и те же веса и пишут один и тот же файл. `model.ckpt` берётся из каталога `--input`, поэтому `test_x.txt` лежит рядом с чекпоинтом.

`train` читает пары `x y`, по одной на строку, и учится с нуля. Пустые строки пропускаются. В `--output` — текстовый чекпоинт: строка `lab4 16` и 49 чисел `W1`, `b1`, `W2`, `b2`. У обученной модели это 632 байта.

`eval` читает один `x` на строку и пишет одно число на строку, без заголовка. Веса не меняются.

Дополнительные флаги, проверка их не передаёт:

- `--seed`, по умолчанию 42
- `--lr`, по умолчанию 0.1
- `--batch`, по умолчанию 64; последний батч короче, если примеров не хватает
- `--epochs`, по умолчанию 1000
- `--repeats`, по умолчанию 30, только для `--mode bench`

`--mode check` сверяет Reduce, неполный батч и конечные разности и дописывает в отчёт дамп одного шага. `--mode bench` меряет шаг. Обоим нужен `--output`. `--input` им не нужен.

Пустой файл, нечисловая строка, лишняя колонка, отсутствующий и пустой чекпоинт дают код 2. Ошибка CUDA или записи — код 1. `--help` возвращает 0.

## Реализация

Батч из `n` строк. Активации лежат по строкам: `h` это `n × 16`.

```text
z = (x / π) W1 + b1
h = tanh(z)
p = h W2 + b2
L = (1/n) sum (p - y)^2
```

`W1` — строка из 16 чисел, `W2` — столбец из 16 чисел, смещения `b1` и `b2` — 16 чисел и одно. Вместе 49 параметра.

Backward хранит `x` (уже поделённый на `π`), `z`, `h` и `p`.

```text
dp = 2 (p - y) / n          Map, там же (p - y)^2
L  = (1/n) sum (p - y)^2    Reduce суммы квадратов
dW2 = h^T dp,  db2 = sum dp
dh  = dp W2^T
dz  = dh (1 - h^2)          cuDNN ActivationBackward
dW1 = x^T dz,  db1 = sum dz
theta -= lr * grad          одно Map-ядро по 49 параметрам
```

`n` в `2/n` и в среднем — фактическое число строк батча. Хвост эпохи не отбрасывается: при 100 примерах и батче 64 шаги идут батчами 64 и 36. Дескриптор cuDNN обновляется, только когда `n` меняется.

На обучении и проверке батч не длиннее 256, поэтому `LossReduce` в одном блоке пишет `dp`, `(p−y)²`, сумму квадратов и, на шаге train, сразу прибавляет её к аккумулятору эпохи. Если `n > 256`, остаются отдельные Map и Reduce. Отдельный `ReduceSum` по-прежнему суммирует `n` чисел блоком из 256 потоков: поток копит свою часть шагом по сетке, блок сводит её в shared memory деревом с последовательной адресацией. Если блоков несколько, частичные суммы складывает второй запуск на GPU. Сумма эпохи на хост уходит, только когда печатается строка `train_mse`. Это `cudaMemcpy` одного числа, и он синхронизирует GPU. Печать идёт на каждой 50-й эпохе и на последней. Остальные эпохи синхронизации не ждут.

`SumColumns` запускает по блоку на столбец. Блок читает матрицу подряд, кусками по 256 чисел: соседние потоки берут соседние адреса. Нужный столбец поток забирает уже из shared memory и тем же деревом складывает сумму.

Веса заполняет `std::mt19937(seed)`: `W1` и `W2` равномерно на `[-sqrt(6/17), sqrt(6/17)]`, смещения нулевые. Перемешивание эпох — второй `std::mt19937` с тем же seed, отдельно от инициализации. Весь train один раз копируется на GPU. В начале эпохи на GPU уходит только переставленный индекс. Ядро `GatherScale` собирает батч и сразу пишет `x/π`. Отдельный `Scale` остаётся на пути `eval`, `check` и `bench`, где батч приходит с CPU. Буферы, handle cuBLAS, handle cuDNN и дескриптор активации создаются один раз. Память GPU держат объекты `DeviceBuffer`: выделение в конструкторе или `Reset`, освобождение в деструкторе с проверкой `cudaFree`.

## Обучение MLP

Сеть `1 → 16 → 1`. Скрытая ширина \(H = 16\). Обучающий набор — пары \((\hat{x}_k, \hat{y}_k)\), \(k = 0,\ldots,N-1\). Батч из \(n\) примеров записан по строкам. Вход сети — столбец \(X \in \mathbb{R}^{n \times 1}\), метки \(Y \in \mathbb{R}^{n \times 1}\). Параметры:

\[
W_1 \in \mathbb{R}^{1 \times H},\quad
b_1 \in \mathbb{R}^{1 \times H},\quad
W_2 \in \mathbb{R}^{H \times 1},\quad
b_2 \in \mathbb{R}.
\]

Вместе это 49 чисел. \(\mathbf{1}_n\) — столбец из \(n\) единиц. \(\odot\) — поэлементное умножение. Индексы батча ниже идут с единицы: \(i = 1,\ldots,n\), \(j = 1,\ldots,H\).

### Создание модели

Параметры сети при создании такие:

\[
W_1 \in \mathbb{R}^{1 \times 16},\quad
b_1 \in \mathbb{R}^{1 \times 16},\quad
W_2 \in \mathbb{R}^{16 \times 1},\quad
b_2 \in \mathbb{R}.
\]

`InitWeights` сначала обнуляет все 49 параметров, затем заполняет только веса. Генератор — `std::mt19937(seed)`. Инициализация идет методом [Xavier](https://en.wikipedia.org/wiki/Weight_initialization#:~:text=.-,Glorot%20initialization,-edit): у каждого \(\mathrm{fan_{in}} + \mathrm{fan_{out}} = 17\).

\[
a = \sqrt{\frac{6}{1 + H}} = \sqrt{\frac{6}{17}}.
\]

\[
(W_1)_{1j} \sim \mathcal{U}(-a, a),\qquad
(W_2)_{j1} \sim \mathcal{U}(-a, a),\qquad
j = 1,\ldots,H,
\]

\[
b_1 = 0,\qquad b_2 = 0.
\]

Цикл по \(j\) берёт сначала число для \(W_1\), затем следующее число того же генератора для \(W_2\). `Net` выделяет буферы под запрошенный батч и копирует эти 49 чисел на GPU. Второй `std::mt19937` с тем же seed готовит перемешивание эпох. Вектор индексов в начале обучения:

\[
\pi_k = k,\qquad k = 0,\ldots,N-1.
\]

### Эпоха `TrainEpoch`

Один вызов `TrainEpoch` — одна эпоха. Сначала `std::shuffle` переставляет \(\pi\). Лосс эпохи обнуляется:

\[
S \leftarrow 0.
\]

Дальше идёт цикл по батчам. Для позиции \(\mathrm{start} = 0, B, 2B, \ldots\) фактическая длина

\[
n = \min(B,\, N - \mathrm{start}),
\]

где \(B\) — запрошенный размер батча. Хвост короче \(B\) входит в эпоху целиком. Набор \(\hat{x},\hat{y}\) уже лежит на GPU. Ядро `GatherScale` собирает плотный батч и сразу делит вход на \(\pi\). В коде индекс внутри батча идёт с нуля, \(t = 0,\ldots,n-1\):

\[
x_t = \frac{1}{\pi}\hat{x}_{\pi_{\mathrm{start}+t}},\qquad
y_t = \hat{y}_{\pi_{\mathrm{start}+t}}.
\]

На каждом таком батче `LearnBatch` делает прямой проход, потерю вместе с суммой квадратов, обратный проход и шаг SGD.

### Прямой проход

На пути `eval`, `check` и `bench` сырой вход делится на \(\pi\) отдельно:

\[
X = \frac{1}{\pi} X^{\mathrm{raw}}.
\]

На train это уже сделал `GatherScale`.

Скрытый слой и выход:

\[
Z = X W_1 + \mathbf{1}_n b_1,
\]

\[
h = \tanh(Z),
\]

\[
P = h W_2 + b_2 \mathbf{1}_n.
\]

По элементам это

\[
z_{ij} = x_i (W_1)_{1j} + (b_1)_j,\qquad
h_{ij} = \tanh(z_{ij}),\qquad
p_i = \sum_{j=1}^{H} h_{ij} (W_2)_{j1} + b_2.
\]

Для backward сохраняются \(X\), \(Z\), \(h\) и \(P\).

### Лосс батча

Лосс для шага — среднее квадратов по фактическому \(n\):

\[
L = \frac{1}{n} \sum_{i=1}^{n} (p_i - y_i)^2.
\]

Ядро `LossReduce` пишет квадраты, градиент прогноза и сумму сразу:

\[
s_i = (p_i - y_i)^2,\qquad
\frac{\partial L}{\partial p_i} = \frac{2}{n}(p_i - y_i),
\]

\[
S_{\mathrm{batch}} = \sum_{i=1}^{n} s_i.
\]

На шаге train то же ядро копит эпоху:

\[
S \leftarrow S + S_{\mathrm{batch}}.
\]

### Обратное распространение ошибки

Градиенты считаются по среднему \(L\), поэтому множитель \(2/n\) уже стоит в \(\partial L / \partial P\).

\[
\frac{\partial L}{\partial W_2} = h^{\top} \frac{\partial L}{\partial P},
\qquad
\frac{\partial L}{\partial b_2} = \mathbf{1}_n^{\top} \frac{\partial L}{\partial P},
\]

\[
\frac{\partial L}{\partial h} = \frac{\partial L}{\partial P}\, W_2^{\top}.
\]

Производная \(\tanh\): \(\tanh'(z) = 1 - \tanh^2(z)\). cuDNN берёт уже посчитанный выход \(h_{ij}\):

\[
\frac{\partial L}{\partial Z} = \frac{\partial L}{\partial h} \odot \bigl(1 - h \odot h\bigr).
\]

Первый слой, вход уже равен \(x / \pi\):

\[
\frac{\partial L}{\partial W_1} = X^{\top} \frac{\partial L}{\partial Z},
\qquad
\frac{\partial L}{\partial b_1} = \mathbf{1}_n^{\top} \frac{\partial L}{\partial Z}.
\]

По элементам:

\[
\frac{\partial L}{\partial (W_2)_{j1}} = \sum_{i=1}^{n} h_{ij} \frac{\partial L}{\partial p_i},\qquad
\frac{\partial L}{\partial b_2} = \sum_{i=1}^{n} \frac{\partial L}{\partial p_i},
\]

\[
\frac{\partial L}{\partial h_{ij}} = \frac{\partial L}{\partial p_i} (W_2)_{j1},\qquad
\frac{\partial L}{\partial z_{ij}} = \frac{\partial L}{\partial h_{ij}} \bigl(1 - h_{ij}^2\bigr),
\]

\[
\frac{\partial L}{\partial (W_1)_{1j}} = \sum_{i=1}^{n} x_i \frac{\partial L}{\partial z_{ij}},\qquad
\frac{\partial L}{\partial (b_1)_j} = \sum_{i=1}^{n} \frac{\partial L}{\partial z_{ij}}.
\]

### Шаг SGD

Все 49 параметров обновляются одним правилом с шагом \(\eta\):

\[
\theta \leftarrow \theta - \eta \frac{\partial L}{\partial \theta}.
\]

После последнего батча эпохи, если нужен лог, MSE эпохи читается с GPU:

\[
\mathrm{MSE} = \frac{S}{N}.
\]

Деление одно, на полное \(N\): короткий хвост добавляет в \(S\) меньше слагаемых и тем самым входит в среднее со своим весом.

## Проверка корректности

Допуски: Reduce и неполный батч — `1e-4 + 1e-4 · |эталон|`. Конечные разности — шаг `1e-3`, допуск `1e-3 + 1e-2 · |градиент|`. Один шаг против PyTorch — `atol = rtol = 1e-4`. У `tanh` нет излома.

| Тест | Ожидалось | Получилось |
| --- | --- | --- |
| Reduce, 1 число `1.5` | сумма Thrust `1.5` | `1.5`, abs 0 |
| Reduce, 100 чисел `0.01·i` | `49.5` | `49.5`, abs 0 |
| Reduce, 10000 чисел `0.001·i` | `49995` | `49995`, abs 0 |
| Reduce, 4096 случайных `x`, seed 42 | сумма Thrust | abs `9.54e-6` |
| Сумма квадратов, 100 точек = батчи 64 и 36 | части равны полному батчу | abs `3.81e-6` |
| Конечные разности 16 весов `W1`, 7 точек, seed 7 | ненулевой градиент и допуск выше | max abs `2.56e-5`, max `|grad|` `0.165` |
| Один шаг SGD, те же 7 точек, `lr 0.05`, PyTorch | прогноз, loss, все 49 градиентов, веса | max abs прогноза `6.0e-8`, весов `7.5e-9` |
| `--help` | код 0 | код 0 |
| нет аргументов, чужой режим, пустой train, нет чекпоинта, пустой чекпоинт | код 2 | код 2 |
| `eval` без `--mode` и с `--mode eval` | одинаковый файл | `cmp` без различий |

Команда сверки: `./build/submission --mode check --output /tmp/lab4/check.txt`, затем `python3 tests/step_check.py /tmp/lab4/check.txt`.

Compute Sanitizer на `--mode check` и на коротком train `--epochs 2`: `memcheck`, `racecheck`, `initcheck` и `synccheck` дали 0 ошибок.

```bash
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool racecheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool initcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool synccheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/submission --mode train --input data/train.txt --output /tmp/lab4/san.ckpt --epochs 2
```

## Результаты

Данные: seed 42, `x` равномерно на `[-π, π]`, `y = sin(x)`, затем перемешивание. Train 4096, val 512, test 512, общих `x` нет. Обучение — значения по умолчанию: seed 42, `lr 0.1`, batch 64, 1000 эпох. Команда заняла 4 секунды вместе с чтением файла, 20 синхронизациями лога и записью чекпоинта.

Строка `train_mse` — потеря текущей эпохи, пока веса ещё обновляются, поэтому соседние эпохи скачут. Числа ниже — прямой проход уже замороженных весов.

Кривые сняты скриптом `tests/plot_curves.py`. Для каждой точки обучение начинается с нуля с тем же seed и останавливается на этой эпохе, затем считается MSE замороженных весов. На полном наборе шаг `lr 0.1` даёт скачки: train, val и test поднимаются и опускаются вместе. К 1000-й эпохе test MSE равен `0.00112`. На 16 точках батч один, кривая падает ровно, до `0.00997`.

![MSE train, val и test по эпохам](images/learning_curves.png)

![MSE на 16 точках по эпохам](images/overfit_curve.png)

![Прогноз на test до и после обучения](images/fit.png)

![Модуль ошибки на test](images/test_error.png)

Числа кривых лежат в `images/learning_curves.csv`.

| Эпоха | train_mse |
| ----- | --------- |
| 50    | 0.00454   |
| 200   | 0.00303   |
| 400   | 0.00180   |
| 750   | 0.000208  |
| 850   | 7.13e-5   |
| 1000  | 0.000630  |

| Набор                    | MSE сети | MSE константы | Доля от константы |
| ------------------------ | -------- | ------------- | ----------------- |
| train, замороженные веса | 0.001127 | 0.504         | 0.00224           |
| val                      | 0.001123 | 0.496         | 0.00226           |
| test                     | 0.001123 | 0.474         | 0.00237           |
| test, сеть до обучения   | 0.231    | 0.474         | 0.488             |

Константа — среднее `y` на train, `-0.00703`. Порог задания — 20% ошибки этой константы. На test сеть даёт 0.24% от неё. Необученная сеть на тех же точках даёт 0.231, в 206 раз больше обученной.

Несколько точек test. `sin` — метка из файла, она равна `sin(x)`.

| i | x | sin | до обучения | после |
| --- | --- | --- | --- | --- |
| 0 | 0.35305 | 0.34577 | 0.06590 | 0.38065 |
| 50 | 0.49623 | 0.47611 | 0.09254 | 0.51346 |
| 100 | 0.06177 | 0.06173 | 0.01154 | 0.09716 |
| 200 | -2.06171 | -0.88190 | -0.37280 | -0.85687 |
| 300 | 1.82365 | 0.96820 | 0.33206 | 1.00073 |
| 400 | -0.39055 | -0.38070 | -0.07288 | -0.33689 |
| 511 | -0.21515 | -0.21350 | -0.04018 | -0.17268 |

Маленький набор — `data/overfit.txt`, 16 точек `linspace(-π, π)`, те же seed, `lr`, batch и число эпох. Фактический батч равен 16, потому что примеров меньше 64. После 1000 эпох MSE на этих точках `0.00997`. Константа здесь 0, её MSE `0.469`, доля сети `0.021`.

| x | y | прогноз | \|ошибка\| |
| --- | --- | --- | --- |
| -3.1416 | 0.0000 | -0.1657 | 0.1657 |
| -2.7227 | -0.4067 | -0.4015 | 0.0053 |
| -2.3038 | -0.7431 | -0.6274 | 0.1158 |
| -1.8850 | -0.9511 | -0.8200 | 0.1310 |
| -1.4661 | -0.9945 | -0.9384 | 0.0562 |
| -1.0472 | -0.8660 | -0.9202 | 0.0541 |
| -0.6283 | -0.5878 | -0.6989 | 0.1111 |
| -0.2094 | -0.2079 | -0.2650 | 0.0571 |
| 0.2094 | 0.2079 | 0.2650 | 0.0571 |
| 0.6283 | 0.5878 | 0.6989 | 0.1111 |
| 1.0472 | 0.8660 | 0.9202 | 0.0541 |
| 1.4661 | 0.9945 | 0.9384 | 0.0562 |
| 1.8850 | 0.9511 | 0.8200 | 0.1310 |
| 2.3038 | 0.7431 | 0.6274 | 0.1158 |
| 2.7227 | 0.4067 | 0.4015 | 0.0053 |
| 3.1416 | 0.0000 | 0.1657 | 0.1657 |

Прогноз повторяет знак и горб `sin`. Края `±π`, где `sin` равен нулю, остаются самыми большими ошибками.

## Профилирование и оптимизация

Первая гипотеза: шаг быстрее, если буферы живут всё обучение, а loss не уезжает на CPU после каждого батча. Наивный вариант в `--mode bench` каждый шаг освобождает и заново берёт рабочую память и читает loss на хост. Обычный train и вариант `reuse` берут память один раз. Инициализация cuBLAS и cuDNN попадает в 10 прогревочных шагов и в таблицу не входит.

Вторая гипотеза: после этого узкое место — короткие запуски. На train `Gather` и `Scale` слиты в `GatherScale`, а `LossGrad`, Reduce и прибавление к эпохе — в `LossReduce`. Отдельные `Scale`, `LossGrad`, `ReduceSum` и `AddScalar` на шаге обучения больше не запускаются. `eval`, `check` и `bench` по-прежнему копируют батч с CPU, поэтому `Forward` там сам делит `x` на `π`.

Стенка — медиана 30 групп по 20 шагов. У `reuse` синхронизация одна на группу. У наивного варианта синхронизация на каждом шаге, потому что loss читается сразу.

| Вариант | Батч | Шаг, мс | На пример, мкс |
| --- | --- | --- | --- |
| наивный, malloc и D2H каждый шаг | 32 | 0.0936 | 2.92 |
| буферы один раз, слитые Map | 32 | 0.0599 | 1.87 |
| буферы один раз, слитые Map | 256 | 0.0741 | 0.289 |

До слияния шаг `reuse` на батче 32 занимал 0.0674 мс. После слияния — 0.0599 мс. Один и тот же шаг в наивном и обычном вариантах даёт одинаковые веса: max abs `0`. Шаг после слияния совпадает с PyTorch.

Фазы одного шага — медиана 30 запусков `cudaEvent` после тех же 10 прогревов. В окно попадает и пауза, пока CPU ставит в очередь следующее короткое ядро. Bench копирует готовый батч с CPU, поэтому в Forward входит отдельный `Scale`. Loss уже идёт одним `LossReduce`.

| Батч | H2D, мс | Forward, мс | Loss и Reduce, мс | Backward, мс | SGD, мс |
| --- | --- | --- | --- | --- | --- |
| 32 | 0.0121 | 0.0272 | 0.0041 | 0.0309 | 0.0041 |
| 256 | 0.0122 | 0.0266 | 0.0041 | 0.0410 | 0.0035 |

До слияния фаза Loss и Reduce была 0.0069 мс на обоих батчах. После слияния — 0.0041 мс.

Nsight Systems, обычный train, `--epochs 20`, batch 64. Это 1280 шагов. На шаг 14 запусков ядер: `GatherScale`, два `Sgemm` и два bias вперёд, `tanh`, `LossReduce`, три `Sgemm` назад (`dW2`, `dh`, `dW1`), две суммы bias, `tanh` backward и SGD. До слияния запусков было 17.

Суммарное время ядер — 25.8 мс, то есть 20.2 мкс чистого счёта на шаг. До слияния было 40.3 мс и 31.4 мкс. Доли нового времени:

| Ядра шага | Доля GPU-времени |
| --- | --- |
| cuBLAS GEMM, пять запусков на шаг | 35.5% |
| `SumColumns`, градиент bias | 19.5% |
| cuDNN `tanh` вперёд и назад | 15.4% |
| `AddBias` | 10.4% |
| `LossReduce` | 7.5% |
| `GatherScale` | 6.9% |
| `Sgd` | 4.8% |

`cudaLaunchKernel` в этом прогоне — 17920 вызовов, медиана 4.1 мкс на вызов со стороны CPU. До слияния вызовов было 21760. Копий H2D — 23: веса, весь train и индекс каждой из 20 эпох. На GPU они занимают 0.043 мс и 0.361 МБ. Копий D2H — две: loss последней эпохи и выгрузка весов. Эпохи 1–19 лог не печатают и GPU для этого не ждут.

`cudaFree` в сводке API занимает 54% времени, но это освобождение в конце процесса. `cudaMalloc` в этом прогоне — 22 вызова на старте, в шаге обучения его нет.

Узкое место шага — оставшаяся цепочка коротких ядер, прежде всего GEMM, `SumColumns` и `tanh`. Батч 256 против 32 почти не меняет время шага, 0.074 мс против 0.060 мс, поэтому время на пример падает с 1.87 мкс до 0.289 мкс. Повторное выделение буферов и чтение loss на каждом шаге добавляют свои 0.034 мс: 0.094 мс против 0.060 мс, в 1.56 раза. Обучение в отчёте идёт вариантом с одним выделением и слитыми Map.

## Выводы

Сеть `1 → 16 → 1` с `tanh` и входом `x / π` на значениях по умолчанию доходит до test MSE `0.00112`. Это 0.24% ошибки константного прогноза при пороге 20%. Train, val и test после заморозки весов совпадают до третьего знака. На 16 точках те же настройки повторяют форму `sin`, MSE `0.00997` против `0.469` у константы.

Считать на этом размере нечего: после слияния ядра шага укладываются в 20 мкс, а стенка шага около 60 мкс из-за запусков. Переиспользование буферов и отказ от чтения loss на каждом батче ускоряют шаг примерно в 1.56 раза и не меняют веса. Слияние `Gather` со `Scale` и потери с Reduce убрало три запуска на шаг: 14 вместо 17, вызовов `cudaLaunchKernel` за 20 эпох 17920 вместо 21760. Увеличение батча с 32 до 256 ускоряет обработку одного примера примерно в 6.5 раза, потому что время шага остаётся почти тем же. Train на GPU убирает H2D каждого батча: за 20 эпох копий Host→Device 23.

## Воспроизводимость

### Данные

`python3 tests/make_data.py` пишет файлы в `data/`. Нужен NumPy. Генератор — `numpy.random.default_rng(42)`.

5120 чисел `x` равномерно на `[-π, π]`, `y = sin(x)`, затем одна перестановка. Первые 4096 строк — `data/train.txt`, следующие 512 — `data/val.txt`, последние 512 — `data/test.txt`. Строка — `x y`. `data/test_x.txt` — те же test-входы, по одному `x` на строку, его читает `eval`. `data/overfit.txt` — 16 точек `linspace(-π, π)`, отдельно от этой перестановки.

### Параметры обучения

- seed 42, два независимых `std::mt19937`
- архитектура `1 → 16 → 1`, активация `tanh`, вход `x / π`
- инициализация `W` равномерно на `[-sqrt(6/17), sqrt(6/17)]`, смещения 0
- loss — среднее `(p − y)^2` по элементам батча
- SGD, `lr 0.1`, batch 64, 1000 эпох
- разбиение train/val/test — 4096/512/512, как в `tests/make_data.py`
- лог loss каждые 50 эпох и на последней; эта печать синхронизирует GPU

### Загрузка весов

Чекпоинт появляется из `train`. `eval` сам открывает `model.ckpt` рядом с файлом входов.

```bash
mkdir -p /tmp/lab4
./build/submission --mode train --input data/train.txt --output /tmp/lab4/model.ckpt
cp data/test_x.txt /tmp/lab4/test_x.txt
./build/submission --mode eval --input /tmp/lab4/test_x.txt --output /tmp/lab4/pred.txt
python3 tests/mse.py data/train.txt data/test.txt /tmp/lab4/pred.txt
```

`tests/mse.py` читает `y` из второго столбца train и из второго столбца файла меток, прогноз — из первого столбца. Веса для оценки test лежат в `/tmp/lab4/model.ckpt`.

Сеть до обучения — тот же train с `--epochs 0`: в чекпоинте остаются начальные веса.

```bash
./build/submission --mode train --input data/train.txt --epochs 0 --output /tmp/lab4/init.ckpt
```

### Полный запуск

Из каталога лабораторной. `step_check.py` требует PyTorch, `make_data.py` — NumPy.

```bash
python3 tests/make_data.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --target submission
./build/submission --mode check --output /tmp/lab4/check.txt
python3 tests/step_check.py /tmp/lab4/check.txt
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool racecheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool initcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
compute-sanitizer --tool synccheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab4/check.txt
mkdir -p /tmp/lab4
./build/submission --mode train --input data/train.txt --output /tmp/lab4/model.ckpt
cp data/test_x.txt /tmp/lab4/test_x.txt
./build/submission --input /tmp/lab4/test_x.txt --output /tmp/lab4/pred.txt
./build/submission --mode eval --input /tmp/lab4/test_x.txt --output /tmp/lab4/pred_eval.txt
python3 tests/mse.py data/train.txt data/test.txt /tmp/lab4/pred.txt
python3 tests/plot_curves.py
./build/submission --mode train --input data/overfit.txt --output /tmp/lab4/over.ckpt
./build/submission --mode bench --output /tmp/lab4/bench.txt
nsys profile --trace=cuda --stats=true -o /tmp/lab4/train --force-overwrite true \
  ./build/submission --mode train --input data/train.txt --output /tmp/lab4/nsys.ckpt --epochs 20
ncu --kernel-name regex:SumColumnsKernel\|LossReduceKernel\|GatherScaleKernel --launch-count 6 \
  --metrics gpu__time_duration.sum,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct \
  ./build/submission --mode train --input data/train.txt --output /tmp/lab4/ncu.ckpt --epochs 1
```
