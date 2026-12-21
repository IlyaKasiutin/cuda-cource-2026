# Lab 5: AlexNet-style CNN on CIFAR-100 — Самостоятельная сборка и обучение CV-модели

## Описание

Программа учит с нуля свёрточную сеть на CIFAR-100 и пишет предсказанный класс для каждого входного изображения. Вход — RGB `3×32×32`, выход — 100 логитов. Пять свёрток и три линейных слоя взяты из базовой таблицы задания. LayerNorm стоит после первого линейного слоя и нормирует 512 признаков одного объекта.

Готовой AlexNet, предобученных весов, autograd и готового training loop в основном пути нет. PyTorch используется в `tests/net_check.py` и `tests/torch_ref.py` как эталон той же архитектуры.

| Операция | Чем сделано |
| --- | --- |
| свёртка, max-pool `2×2`, ReLU и их backward | cuDNN |
| линейный слой и градиенты весов | cuBLAS `Sgemm` |
| LayerNorm, softmax/cross-entropy, exclusive scan и scatter | свои CUDA-ядра |
| bias, сумма по батчу, SGD, сбор батча и нормировка | свои CUDA-ядра |
| чтение CIFAR-100, эпохи, чекпоинт | свой код на C++ |

Тензоры лежат в `NCHW`. После каждой свёртки идёт ReLU. Размеры без оси батча:

| Этап | Выход |
| --- | --- |
| вход | `3×32×32` |
| Conv 64×3×3, pad 1, pool | `64×16×16` |
| Conv 192×5×5, pad 2, pool | `192×8×8` |
| Conv 384×3×3, pad 1 | `384×8×8` |
| Conv 256×3×3, pad 1 | `256×8×8` |
| Conv 256×3×3, pad 1, pool | `256×4×4` |
| flatten | `4096` |
| Linear 512, LayerNorm по 512 признакам, ReLU | `512` |
| Linear 256, ReLU | `256` |
| Linear 100 | `100` |

Всего 4 703 908 параметров. Чекпоинт занимает 18 815 668 байт.

## Окружение

Замеры сняты на устройстве 0. В машине четыре одинаковые карты, программа берёт устройство по умолчанию.

- GPU: NVIDIA Quadro RTX 6000 (TU102), 24576 MiB, compute capability 7.5, 72 SM
- Драйвер: 590.48.01
- CUDA Toolkit: 12.9.86 (nvcc), cuBLAS из этого toolkit, cuDNN 9.10.2
- ОС: Ubuntu 24.04.5 LTS, ядро 5.15.0-204-generic
- Компилятор: g++ 13.3.0, nvcc 12.9.86
- CMake: 3.28.3
- Флаги: `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75`, для `.cu` ещё `-lineinfo`
- Эталон: Python 3.12, PyTorch 2.11.0
- Данные: NumPy 2.5.3
- Профиль: Nsight Systems 2026.3.2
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
./build/submission --mode train --input /tmp/lab5/fit.bin --output /tmp/lab5/model.ckpt
cp /tmp/lab5/test.bin /tmp/lab5/eval/test.bin
./build/submission --input /tmp/lab5/eval/test.bin --output /tmp/lab5/pred.txt
./build/submission --mode eval --input /tmp/lab5/eval/test.bin --output /tmp/lab5/pred.txt
```

Оба вызова `eval` читают одни и те же веса и пишут один и тот же файл. `model.ckpt` берётся из каталога `--input`.

Вход — бинарный CIFAR-100 без заголовка. Запись занимает 3074 байта: coarse-метка, fine-метка, затем плоскости R, G и B. `train` учится с нуля на всех записях файла. `eval` веса не меняет и пишет класс `0`–`99` на строку.

Пиксель делится на 255. Поканальные mean и std считаются только по файлу `train` и пишутся в чекпоинт. `eval` берёт их из чекпоинта.

Дополнительные флаги, проверка их не передаёт:

- `--seed`, по умолчанию 42
- `--lr`, по умолчанию 0.05
- `--batch`, по умолчанию 64; последний батч короче, если примеров не хватает
- `--epochs`, по умолчанию 20; если при этом выходит меньше 1000 шагов SGD, число эпох увеличивается
- `--repeats`, по умолчанию 20, только для `--mode bench`

`--mode check` сверяет LayerNorm, softmax/CE, Scan и конечные разности и пишет дамп одного шага рядом с отчётом. `--mode bench` меряет шаг и Scan. Обоим нужен `--output`.

Пустой, усечённый или нечитаемый вход, метка вне диапазона, отсутствующий и пустой чекпоинт дают код 2. Совпадение `--output` с входом или с загруженными весами, в том числе через ссылку, даёт код 1. Ошибка CUDA или записи — код 1. `--help` возвращает 0.

## Реализация

Батч из `n` изображений сначала лежит на CPU как `uint8`. На GPU уходит один батч. Ядро `PackNorm` переводит его в `float` и нормирует.

Свёртка, bias и ReLU идут тремя вызовами cuDNN. Алгоритм свёртки фиксированный: `IMPLICIT_PRECOMP_GEMM` вперёд, `ALGO_1` для backward data и filter. Рабочая память cuDNN выделяется один раз по максимуму среди слоёв.

Линейный слой хранит веса как матрицу `(in, out)`. Это нужно `Sgemm` в строчной раскладке. В эталоне PyTorch те же числа транспонируются.

Буферы активаций, градиентов, handle cuBLAS и cuDNN создаются один раз на весь запуск. Память GPU держат объекты `DeviceBuffer`.

### LayerNorm

Для строки `x` длины `C = 512`:

```text
mu = mean(x)
var = mean((x - mu)^2)
inv = 1 / sqrt(var + 1e-5)
y = gamma * (x - mu) * inv + beta
```

Дисперсия делится на `C`, без поправки Бесселя. Один блок из 256 потоков обрабатывает один объект. Сумма собирается деревом в shared memory. Для backward сохраняются `xhat` и `inv`. Градиенты `gamma` и `beta` суммируются по батчу.

### Softmax и cross-entropy

По 100 логитам вычитается максимум строки. Loss считается из логитов:

```text
L_i = -(z_y - max(z) - log sum exp(z - max(z)))
L = mean(L_i)
```

Объединённый backward пишет `dlogit = (p - onehot(y)) / n`. Полный якобиан softmax не строится. `n` — фактический размер батча.

### Scan ошибок

После `eval` строится маска: 1, если класс не совпал с fine-меткой. Exclusive scan маски даёт позицию ошибки в плотном списке. Scatter записывает исходный индекс. Длина списка равна последнему префиксу плюс последняя маска.

Если длина больше 256, scan идёт внутри блоков, затем по суммам блоков, затем к каждому элементу прибавляется смещение блока. Все три шага на GPU. Индексы — позиции во входном файле, порядок сохраняется. В `predictions.txt` список ошибок не пишется; `eval` печатает accuracy и число ошибок в stdout.

### Обучение

Веса свёрток и линейных слоёв заполняет `std::mt19937(seed)` нормальным распределением Хе. `gamma = 1`, `beta = 0`, смещения нулевые. Перемешивание эпох — второй `std::mt19937` с тем же seed.

Один шаг: forward, loss, backward, SGD. Сумма loss эпохи копится на GPU и читается один раз в конце эпохи. После половины эпох `lr` умножается на `0.1`, после трёх четвертей — ещё раз на `0.1`.

## Обучение CNN

Вход сети — RGB-изображение \(32 \times 32\). Обучающий набор — пары \((\hat{u}_k, \hat{y}_k)\), \(k = 0,\ldots,N-1\), где \(\hat{u}_k\) хранится как `uint8` в порядке плоскостей R, G, B, а \(\hat{y}_k \in \{0,\ldots,99\}\) — fine-метка. Батч из \(n\) примеров записан как тензор \(X \in \mathbb{R}^{n \times 3 \times 32 \times 32}\). \(\mathbf{1}_n\) — столбец из \(n\) единиц. \(\odot\) — поэлементное умножение. Индексы батча ниже идут с единицы: \(i = 1,\ldots,n\).

Свёртка \(\ell\) имеет ядро \(K^{(\ell)}\) и смещение \(b^{(\ell)}\). Линейный слой хранит веса как матрицу «вход \(\times\) выход»:

\[
\begin{aligned}
K^{(1)} &\in \mathbb{R}^{64 \times 3 \times 3 \times 3},&
b^{(1)} &\in \mathbb{R}^{64},\\
K^{(2)} &\in \mathbb{R}^{192 \times 64 \times 5 \times 5},&
b^{(2)} &\in \mathbb{R}^{192},\\
K^{(3)} &\in \mathbb{R}^{384 \times 192 \times 3 \times 3},&
b^{(3)} &\in \mathbb{R}^{384},\\
K^{(4)} &\in \mathbb{R}^{256 \times 384 \times 3 \times 3},&
b^{(4)} &\in \mathbb{R}^{256},\\
K^{(5)} &\in \mathbb{R}^{256 \times 256 \times 3 \times 3},&
b^{(5)} &\in \mathbb{R}^{256},\\
W_1 &\in \mathbb{R}^{4096 \times 512},&
b_1 &\in \mathbb{R}^{512},\\
\gamma,\beta &\in \mathbb{R}^{512},\\
W_2 &\in \mathbb{R}^{512 \times 256},&
b_2 &\in \mathbb{R}^{256},\\
W_3 &\in \mathbb{R}^{256 \times 100},&
b_3 &\in \mathbb{R}^{100}.
\end{aligned}
\]

Вместе это \(4\,703\,908\) чисел.

### Создание модели

`InitWeights` сначала обнуляет все параметры, затем заполняет ядра свёрток и матрицы линейных слоёв. Генератор — `std::mt19937(seed)`. Инициализация идёт методом Хе: для слоя с \(\mathrm{fan_{in}}\) входами

\[
\sigma = \sqrt{\frac{2}{\mathrm{fan_{in}}}},\qquad
w \sim \mathcal{N}(0, \sigma^2).
\]

У свёртки \(\mathrm{fan_{in}} = C_{\mathrm{in}} \cdot k \cdot k\), у линейного слоя \(\mathrm{fan_{in}}\) равен ширине входа. Дальше

\[
\gamma = \mathbf{1},\qquad \beta = 0,\qquad b = 0.
\]

`Net` выделяет буферы под запрошенный батч и копирует параметры на GPU. Поканальные статистики считаются только по обучающему файлу. Для канала \(c\) и пикселя со значением \(u \in \{0,\ldots,255\}\)

\[
v = \frac{u}{255},\qquad
\mu_c = \mathbb{E}[v],\qquad
\sigma_c = \sqrt{\mathbb{E}[v^2] - \mu_c^2}.
\]

Если дисперсия меньше \(10^{-12}\), в знаменатель идёт \(10^{-12}\). Второй `std::mt19937` с тем же seed готовит перемешивание эпох. Вектор индексов в начале обучения:

\[
\pi_k = k,\qquad k = 0,\ldots,N-1.
\]

### Эпоха

Одна эпоха сначала переставляет \(\pi\) через `std::shuffle`. Сумма потерь эпохи обнуляется:

\[
S \leftarrow 0.
\]

Дальше идёт цикл по батчам. Для позиции \(\mathrm{start} = 0, B, 2B, \ldots\) фактическая длина

\[
n = \min(B,\, N - \mathrm{start}),
\]

где \(B\) — запрошенный размер батча. Хвост короче \(B\) входит в эпоху целиком. На CPU собирается плотный батч `uint8`, он копируется на GPU, и ядро `PackNorm` пишет нормированный вход. В коде индекс внутри батча идёт с нуля, \(t = 0,\ldots,n-1\):

\[
X_{t,c,h,w} = \frac{\hat{u}_{\pi_{\mathrm{start}+t},c,h,w}/255 - \mu_c}{\sigma_c},\qquad
y_t = \hat{y}_{\pi_{\mathrm{start}+t}}.
\]

На каждом таком батче шаг делает прямой проход, потерю, обратный проход и SGD.

### Прямой проход

Свёртка — взаимная корреляция с шагом 1. Для слоя \(\ell\) с ядром \(k \times k\) и паддингом \(p\)

\[
Z^{(\ell)}_{i,o,h,w}
= b^{(\ell)}_o + \sum_{c,u,v}
K^{(\ell)}_{o,c,u,v}\,
X^{(\ell)}_{i,c,h+u-p,w+v-p},
\]

\[
R^{(\ell)} = \mathrm{ReLU}(Z^{(\ell)}).
\]

После первой, второй и пятой свёртки стоит max-pool \(2 \times 2\) с шагом 2:

\[
P_{i,c,h,w} = \max_{0 \le a,b \le 1} R_{i,c,2h+a,2w+b}.
\]

Выход пятого пула вытягивается в строку длины \(4096\). Линейные слои:

\[
H_1 = P_5^{\mathrm{flat}} W_1 + \mathbf{1}_n b_1^{\top},
\]

\[
\mu_i = \frac{1}{512}\sum_{j=1}^{512} (H_1)_{ij},\qquad
\nu_i = \frac{1}{512}\sum_{j=1}^{512} \bigl((H_1)_{ij} - \mu_i\bigr)^2,
\]

\[
\hat{H}_{ij} = \bigl((H_1)_{ij} - \mu_i\bigr)\,
\bigl(\nu_i + 10^{-5}\bigr)^{-1/2},\qquad
U_{ij} = \gamma_j \hat{H}_{ij} + \beta_j,
\]

\[
A_1 = \mathrm{ReLU}(U),\qquad
H_2 = A_1 W_2 + \mathbf{1}_n b_2^{\top},\qquad
A_2 = \mathrm{ReLU}(H_2),
\]

\[
Z = A_2 W_3 + \mathbf{1}_n b_3^{\top}.
\]

LayerNorm считается по 512 признакам одного объекта, батч в среднее не входит. Для backward сохраняются входы и выходы свёрток, пулов, ReLU, \(H_1\), \(\hat{H}\) и \(\bigl(\nu_i + 10^{-5}\bigr)^{-1/2}\).

### Лосс батча

По строке логитов вычитается максимум, чтобы softmax не переполнялся:

\[
m_i = \max_{c} Z_{ic},\qquad
p_{ic} = \frac{\exp(Z_{ic} - m_i)}{\sum_{c'} \exp(Z_{ic'} - m_i)}.
\]

Потеря одного примера считается из логитов, без логарифма уже округлённых вероятностей:

\[
\ell_i = -\bigl(Z_{i y_i} - m_i - \log \sum_{c} \exp(Z_{ic} - m_i)\bigr).
\]

Лосс шага — среднее по фактическому \(n\):

\[
L = \frac{1}{n} \sum_{i=1}^{n} \ell_i.
\]

На шаге train ядро пишет сумму \(\sum_i \ell_i\) и копит эпоху:

\[
S \leftarrow S + \sum_{i=1}^{n} \ell_i.
\]

### Обратное распространение ошибки

Градиенты считаются по среднему \(L\). Объединённый backward softmax и cross-entropy не строит якобиан softmax:

\[
\frac{\partial L}{\partial Z_{ic}} = \frac{1}{n}\bigl(p_{ic} - \mathbf{1}[c = y_i]\bigr).
\]

Линейный слой \(Y = X W + \mathbf{1}_n b^{\top}\):

\[
\frac{\partial L}{\partial W} = X^{\top} \frac{\partial L}{\partial Y},\qquad
\frac{\partial L}{\partial b} = \mathbf{1}_n^{\top} \frac{\partial L}{\partial Y},\qquad
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y}\, W^{\top}.
\]

ReLU пропускает градиент только там, где выход положителен. Для LayerNorm сначала

\[
\frac{\partial L}{\partial \gamma_j} = \sum_{i=1}^{n} \frac{\partial L}{\partial U_{ij}} \hat{H}_{ij},\qquad
\frac{\partial L}{\partial \beta_j} = \sum_{i=1}^{n} \frac{\partial L}{\partial U_{ij}},
\]

\[
\frac{\partial L}{\partial \hat{H}_{ij}} = \frac{\partial L}{\partial U_{ij}} \gamma_j.
\]

Дальше для строки \(i\) с масштабом \(r_i = (\nu_i + 10^{-5})^{-1/2}\)

\[
\frac{\partial L}{\partial (H_1)_{ij}}
= r_i
\Biggl(
\frac{\partial L}{\partial \hat{H}_{ij}} -
\overline{\frac{\partial L}{\partial \hat{H}_i}} -
\hat{H}_{ij}\,
\overline{\frac{\partial L}{\partial \hat{H}_i} \odot \hat{H}_i}
\Biggr),
\]

где черта — среднее по 512 признакам той же строки. Backward свёртки, bias свёртки и max-pool считает cuDNN. Градиент входа первой свёртки не нужен: обновляются только параметры.

### Шаг SGD

Все параметры обновляются одним правилом с шагом \(\eta\):

\[
\theta \leftarrow \theta - \eta \frac{\partial L}{\partial \theta}.
\]

После последнего батча эпохи средний train loss читается с GPU:

\[
L_{\mathrm{epoch}} = \frac{S}{N}.
\]

Деление одно, на полное \(N\): короткий хвост добавляет в \(S\) меньше слагаемых и тем самым входит в среднее со своим весом. После половины эпох \(\eta\) умножается на \(0.1\), после трёх четвертей — ещё раз на \(0.1\).

## Проверка корректности

Допуски: LayerNorm и CE против CPU — `1e-5`. Один шаг против PyTorch — `atol = rtol = 1e-4`. Конечные разности — шаг `1e-3`, допуск `2e-2 + 5e-2 · |градиент|`.

| Тест | Ожидалось | Получилось |
| --- | --- | --- |
| LayerNorm, 4×8, seed 7 | выход CPU | max abs `2.38e-7` |
| softmax/CE, 3×5 | loss CPU `1.7989877` | `1.7989877` |
| Scan, пустая маска | длина 0 | длина 0 |
| Scan, 10 нулей | пустой список | длина 0 |
| Scan, 10 единиц | индексы `0..9` | совпало |
| Scan, длина 300, не кратна блоку | CPU и Thrust | весь список совпал |
| Scan, длина 1000, больше одного блока | CPU и Thrust | весь список совпал |
| Scan, 777 случайных бит | CPU и Thrust | весь список совпал |
| конечные разности `gamma[0]`, `gamma[3]`, `W3[0]`, `Wconv1[0]` | ненулевой градиент в допуске | max abs `0.00169` |
| один шаг, батч 2, те же входы и веса, PyTorch | fc1, LayerNorm, логиты, loss, выбранные градиенты | max abs логитов `3.58e-6`, `Wconv5` `4.77e-7` |
| `--help` | код 0 | код 0 |
| нет аргументов, чужой режим, пустой вход, усечённый вход, метка 100, нет чекпоинта | код 2 | код 2 |
| `--output` совпадает с входом | код 1 | код 1 |
| `eval` без `--mode` и с `--mode eval` | одинаковый файл | `cmp` без различий |

Команда сверки: `./build/submission --mode check --output /tmp/lab5/check.txt`, затем `python3 tests/net_check.py /tmp/lab5/check.txt.step`.

Compute Sanitizer на `--mode check` и на коротком train `--epochs 2`: `memcheck`, `racecheck`, `initcheck` и `synccheck` дали 0 ошибок.

```bash
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab5/check.txt
compute-sanitizer --tool racecheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab5/check.txt
compute-sanitizer --tool initcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab5/check.txt
compute-sanitizer --tool synccheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab5/check.txt
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/submission --mode train --input /tmp/lab5/synth_train.bin --output /tmp/lab5/san.ckpt --epochs 2
```

## Результаты

CIFAR-100: официальный `train.bin` разрезан seed 42 на fit 45 000 и val 5 000. Test — официальный `test.bin`, 10 000 изображений. Обучение отчёта: seed 42, `lr 0.05`, batch 64, 40 эпох. Команда заняла 285 секунд.

Train loss падает с `4.08` до `0.00166`. К 12-й эпохе сеть почти запоминает fit: train accuracy `0.999822`. На val и test accuracy ниже, это переобучение без аугментации и регуляризации.

![Train loss на CIFAR-100](images/learning_curves.png)

![Переобучение 64 изображений](images/overfit_curve.png)

| Набор | accuracy | ошибки | константа | доля ошибки от константы |
| --- | --- | --- | --- | --- |
| fit | 0.999822 | 8 | 0.010267 | 0.000180 |
| val | 0.4416 | 2792 | 0.007600 | 0.562676 |
| test | 0.4509 | 5491 | 0.010000 | 0.554646 |

Константа — самый частый класс fit, при равенстве меньший номер. На fit это класс 1.

Та же архитектура в PyTorch, те же 40 эпох, batch 64, `lr 0.05`, seed 42: val accuracy `0.4766`, test accuracy `0.4705`. Наша test accuracy `0.4509`. Разница около двух процентных пунктов: другой генератор перемешивания и другая инициализация, шаг при этом совпадает с PyTorch до `1e-4`.

Подвыборка из 64 изображений fit за 80 эпох доходит до accuracy `1.0` и loss `0.00958`. Это проверка, что цикл обучения работает, а не итоговая оценка CIFAR-100.

Синтетика `tests/make_synth.py`, 500 train и 200 test, значения по умолчанию: test accuracy `1.0`, 20 эпох заняли 2 секунды. На коротком наборе из 200 изображений и 100 классов 20 эпох дают только 80 шагов и test accuracy `0.08`; после увеличения числа эпох до 1000 шагов accuracy `0.87`.

## Профилирование и оптимизация

Nsight Systems, один epoch на 45 000 изображений, batch 64. Узкое место шага — свёртки cuDNN. Доли GPU-времени ядер в первом профиле:

| Группа ядер | Доля GPU-времени |
| --- | --- |
| свёртка вперёд и backward data | 65.6% |
| backward filter | 20.2% |
| pooling backward | 2.3% |
| `cudnnConvolutionBackwardBias` | 1.7% |
| SGD | 1.0% |

Свои LayerNorm, softmax и PackNorm вместе меньше процента. Scan на 10 000 масках занимает `0.063` мс и в шаг обучения не входит.

Первая гипотеза: шаг медленнее, если каждый раз заново брать рабочую память и читать loss на CPU. Наивный вариант в `--mode bench` так и делает. Обычный train держит буферы и копит loss на GPU.

| Вариант | Шаг, мс |
| --- | --- |
| наивный, malloc и D2H loss каждый шаг | 25.67 |
| буферы один раз, loss на GPU | 10.43 |

Шаг стал короче в 2.46 раза. На полном fit 40 эпох заняли 285 секунд; до отказа от чтения loss на каждом батче те же 40 эпох занимали 345 секунд. Один epoch на fit — около 7 секунд. Ускорение шага почти целиком переходит в эпоху, потому что свёртки всё равно занимают основное GPU-время, а синхронный `cudaMemcpy` loss добавлял паузу на каждом из 704 батчей.

После оптимизации D2H за эпоху осталось 2 копии: сумма loss и запись чекпоинта в конце запуска. H2D — 1411 копий: батч изображений и меток плюс стартовые веса и нормировка. Пик VRAM на коротком train — около 340 MiB при лимите проверки 512 MiB. Считаем в FP32, batch 64.

Слияние conv+bias+ReLU в `cudnnConvolutionBiasActivationForward` шаг не ускорило, в сдачу оно не вошло. Повторная сверка после выбранной оптимизации: конечные разности и шаг против PyTorch совпали с таблицей выше.

## Выводы

Сеть собрана из cuDNN, cuBLAS и своих LayerNorm, softmax/CE и Scan. Один шаг совпадает с PyTorch. На CIFAR-100 после 40 эпох test top-1 равен `0.4509`. Train accuracy почти 1, val и test около 0.45: без аугментации сеть запоминает fit.

Узкое место шага — свёртки. Переиспользование буферов и отказ от чтения loss на каждом батче ускорили шаг с 25.67 мс до 10.43 мс и сократили 40 эпох с 345 до 285 секунд. Scan ошибок отдельно укладывается в 0.063 мс на 10 000 примерах.

## Воспроизводимость

### Данные

Официальный архив: [cifar-100-binary.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz), md5 `03b5dce01913d631647c71ecec9e9cb8`. После распаковки нужны `train.bin` и `test.bin`.

```bash
curl -L -o cifar-100-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz
tar xzf cifar-100-binary.tar.gz
python3 tests/prepare_data.py --train cifar-100-binary/train.bin --out-dir /tmp/lab5/cifar
```

`prepare_data.py` пишет `/tmp/lab5/cifar/fit.bin`, `val.bin` и `overfit.bin`. Синтетика для короткой проверки: `python3 tests/make_synth.py --out-dir /tmp/lab5`. Файлы `.bin` в Git не хранятся.

### Параметры обучения

- seed 42, два независимых `std::mt19937`
- архитектура из таблицы выше, LayerNorm по 512 признакам одного объекта, `eps = 1e-5`
- инициализация Хе, `gamma = 1`, `beta = 0`
- loss — средний cross-entropy по фактическому батчу
- SGD, значения по умолчанию: `lr 0.05`, batch 64, 20 эпох; на коротком наборе эпох больше, пока не наберётся 1000 шагов
- расписание: после половины эпох `lr * 0.1`, после трёх четвертей ещё `lr * 0.1`
- отчёт: те же параметры и `--epochs 40` на `fit.bin`
- разбиение fit/val — 45000/5000, seed 42, `tests/prepare_data.py`
- нормировка — mean/std только fit, они лежат в чекпоинте

### Загрузка весов

Чекпоинт появляется из `train`. `eval` сам открывает `model.ckpt` рядом с файлом входов.

```bash
mkdir -p /tmp/lab5/eval
./build/submission --mode train --input /tmp/lab5/cifar/fit.bin --output /tmp/lab5/cifar/model.ckpt --epochs 40
cp /tmp/lab5/cifar/model.ckpt /tmp/lab5/eval/model.ckpt
cp cifar-100-binary/test.bin /tmp/lab5/eval/test.bin
./build/submission --mode eval --input /tmp/lab5/eval/test.bin --output /tmp/lab5/eval/pred.txt
python3 tests/metrics.py /tmp/lab5/cifar/fit.bin cifar-100-binary/test.bin /tmp/lab5/eval/pred.txt
```

Веса для оценки test лежат в `/tmp/lab5/cifar/model.ckpt`. Отдельный архив весов не выкладывался.

### Полный запуск

Из каталога лабораторной. `net_check.py` и `torch_ref.py` требуют PyTorch, остальные скрипты — NumPy. Для графиков нужен Matplotlib.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --target submission
./build/submission --mode check --output /tmp/lab5/check.txt
python3 tests/net_check.py /tmp/lab5/check.txt.step
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/submission --mode check --output /tmp/lab5/check.txt
python3 tests/make_synth.py --out-dir /tmp/lab5
./build/submission --mode train --input /tmp/lab5/synth_train.bin --output /tmp/lab5/model.ckpt
python3 tests/prepare_data.py --train cifar-100-binary/train.bin --out-dir /tmp/lab5/cifar
./build/submission --mode train --input /tmp/lab5/cifar/overfit.bin --output /tmp/lab5/cifar/over.ckpt --epochs 80
./build/submission --mode train --input /tmp/lab5/cifar/fit.bin --output /tmp/lab5/cifar/model.ckpt --epochs 40
./build/submission --mode bench --output /tmp/lab5/bench.txt
python3 tests/torch_ref.py --fit /tmp/lab5/cifar/fit.bin --val /tmp/lab5/cifar/val.bin --test cifar-100-binary/test.bin --epochs 40
```
