#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

#include "cuda_check.h"
#include "run.h"

namespace {

void PrintHelp() {
  std::cout
      << "Использование:\n"
      << "  submission --mode train --input <cifar.bin> --output <чекпоинт>\n"
      << "  submission --input <cifar.bin> --output <классы>\n"
      << "  submission --mode eval --input <cifar.bin> --output <классы>\n"
      << "  submission --mode check --output <отчёт>\n"
      << "  submission --mode bench --output <замер>\n"
      << "\n"
      << "Аргументы:\n"
      << "  --input <путь>   бинарный CIFAR-100, запись 3074 байта\n"
      << "  --output <путь>  train: файл весов; eval: класс 0-99 на строку\n"
      << "  --mode <режим>   eval (по умолчанию), train, check или bench\n"
      << "  --seed <int>     веса и перемешивание, по умолчанию 42\n"
      << "  --lr <число>     шаг SGD, по умолчанию 0.05\n"
      << "  --batch <int>    мини-батч, по умолчанию 64; хвост короче\n"
      << "  --epochs <int>   эпохи train, по умолчанию 20; на коротком\n"
      << "                   наборе эпох больше, чтобы набрать 1000 шагов\n"
      << "  --repeats <int>  группы замера bench, по умолчанию 20\n"
      << "  --help           справка, код возврата 0\n"
      << "\n"
      << "Сеть AlexNet-style: 5 свёрток, 3 линейных слоя, LayerNorm после\n"
      << "первого линейного. Пиксели делятся на 255 и нормируются mean/std\n"
      << "обучающего файла. eval читает model.ckpt из каталога --input.\n"
      << "Пустой, усечённый вход, плохие метки и битый чекпоинт — код 2.\n"
      << "Совпадение --output с входом или весами — код 1.\n"
      << "Ошибка CUDA или записи — код 1.\n";
}

int ParseInt(const std::string& text) {
  errno = 0;
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0' || errno == ERANGE ||
      value < std::numeric_limits<int>::min() ||
      value > std::numeric_limits<int>::max()) {
    Fail(2, "ожидалось целое число, получено: " + text);
  }
  return static_cast<int>(value);
}

float ParseFloat(const std::string& text) {
  errno = 0;
  char* end = nullptr;
  const float value = std::strtof(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0' || errno == ERANGE ||
      !std::isfinite(value)) {
    Fail(2, "ожидалось число, получено: " + text);
  }
  return value;
}

std::string NeedValue(int argc, char** argv, int& index, const char* arg) {
  if (index + 1 >= argc) {
    Fail(2, std::string("нет значения для ") + arg);
  }
  return std::string(argv[++index]);
}

void ApplyFlag(Args& args, int argc, char** argv, int& index, bool& has_input,
               bool& has_output) {
  const char* arg = argv[index];
  if (std::strcmp(arg, "--input") == 0) {
    args.input = NeedValue(argc, argv, index, arg);
    has_input = true;
  } else if (std::strcmp(arg, "--output") == 0) {
    args.output = NeedValue(argc, argv, index, arg);
    has_output = true;
  } else if (std::strcmp(arg, "--mode") == 0) {
    args.mode = NeedValue(argc, argv, index, arg);
  } else if (std::strcmp(arg, "--seed") == 0) {
    args.seed = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (std::strcmp(arg, "--lr") == 0) {
    args.lr = ParseFloat(NeedValue(argc, argv, index, arg));
  } else if (std::strcmp(arg, "--batch") == 0) {
    args.batch = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (std::strcmp(arg, "--epochs") == 0) {
    args.epochs = ParseInt(NeedValue(argc, argv, index, arg));
  } else if (std::strcmp(arg, "--repeats") == 0) {
    args.repeats = ParseInt(NeedValue(argc, argv, index, arg));
  } else {
    Fail(2, std::string("неизвестный аргумент: ") + arg);
  }
}

bool KnownMode(const std::string& mode) {
  return mode == "train" || mode == "eval" || mode == "check" ||
         mode == "bench";
}

void Validate(const Args& args, bool has_input, bool has_output) {
  if (!KnownMode(args.mode)) {
    Fail(2, "режим должен быть train, eval, check или bench");
  }
  if (args.seed < 0 || args.batch < 1 || args.epochs < 0 || args.repeats < 1 ||
      args.lr < 0.f) {
    Fail(2,
         "seed, batch, epochs, repeats и lr должны быть неотрицательными, "
         "batch и repeats > 0");
  }
  if (!has_output) {
    Fail(2, "нужен аргумент --output");
  }
  if ((args.mode == "train" || args.mode == "eval") && !has_input) {
    Fail(2, "нужны аргументы --input и --output");
  }
}

Args ParseArgs(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--help") {
      PrintHelp();
      std::exit(0);
    }
  }
  Args args;
  bool has_input = false;
  bool has_output = false;
  for (int i = 1; i < argc; ++i) {
    ApplyFlag(args, argc, argv, i, has_input, has_output);
  }
  Validate(args, has_input, has_output);
  return args;
}

void Dispatch(const Args& args) {
  if (args.mode == "train") {
    RunTrain(args);
  } else if (args.mode == "check") {
    RunCheck(args);
  } else if (args.mode == "bench") {
    RunBench(args);
  } else {
    RunEval(args);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = ParseArgs(argc, argv);
  Dispatch(args);
  return 0;
}
