#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kInputElements = 100 * 40;
constexpr std::size_t kClasses = 3;
using Clock = std::chrono::steady_clock;

struct Args {
  std::string model_id;
  std::string model;
  std::string input;
  std::string expected_logits;
  std::string raw_csv;
  int threads = 1;
  int warmup = 1000;
  int iterations = 10000;
  int repetitions = 5;
  float tolerance = 1e-5F;
};

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string key(argv[i]);
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
    const std::string value(argv[++i]);
    if (key == "--model-id") a.model_id = value;
    else if (key == "--model") a.model = value;
    else if (key == "--input") a.input = value;
    else if (key == "--expected-logits") a.expected_logits = value;
    else if (key == "--raw-csv") a.raw_csv = value;
    else if (key == "--threads") a.threads = std::stoi(value);
    else if (key == "--warmup") a.warmup = std::stoi(value);
    else if (key == "--iterations") a.iterations = std::stoi(value);
    else if (key == "--repetitions") a.repetitions = std::stoi(value);
    else if (key == "--tolerance") a.tolerance = std::stof(value);
    else throw std::invalid_argument("unknown argument: " + key);
  }
  if (a.model_id.empty() || a.model.empty() || a.input.empty() || a.expected_logits.empty() || a.raw_csv.empty()) {
    throw std::invalid_argument("required: --model-id --model --input --expected-logits --raw-csv");
  }
  if (a.threads < 1 || a.warmup < 0 || a.iterations < 1 || a.repetitions < 1 || !(a.tolerance > 0.0F)) {
    throw std::invalid_argument("threads/repetitions/iterations/tolerance must be positive; warmup cannot be negative");
  }
  return a;
}

std::vector<float> read_csv_floats(const std::string& path, std::size_t expected) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open input CSV: " + path);
  std::vector<float> values;
  std::string line;
  while (std::getline(file, line)) {
    std::stringstream row(line);
    std::string cell;
    while (std::getline(row, cell, ',')) {
      if (cell.empty()) continue;
      values.push_back(std::stof(cell));
    }
  }
  if (values.size() != expected) {
    throw std::runtime_error("input CSV has " + std::to_string(values.size()) +
                             " values; expected " + std::to_string(expected));
  }
  return values;
}

std::array<float, kClasses> read_expected(const std::string& path) {
  const auto values = read_csv_floats(path, kClasses);
  return {values[0], values[1], values[2]};
}

class InferenceEngine {
 public:
  InferenceEngine(const std::string& model_path, int threads)
      : env_(ORT_LOGGING_LEVEL_WARNING, "fi2010-latency"),
        options_(),
        memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    options_.SetIntraOpNumThreads(threads);
    options_.SetInterOpNumThreads(1);
    options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
#ifdef _WIN32
    const std::wstring wide_path(model_path.begin(), model_path.end());
    session_ = std::make_unique<Ort::Session>(env_, wide_path.c_str(), options_);
#else
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), options_);
#endif
    if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1) {
      throw std::runtime_error("expected exactly one model input and output");
    }
    const auto input_info = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    const auto input_shape = input_info.GetShape();
    if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input_shape.size() != 3 || input_shape[1] != 100 || input_shape[2] != 40) {
      throw std::runtime_error("model input must be FP32 (batch, 100, 40)");
    }
    const auto output_info = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
    const auto output_shape = output_info.GetShape();
    if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        output_shape.size() != 2 || output_shape[1] != static_cast<std::int64_t>(kClasses)) {
      throw std::runtime_error("model output must be FP32 (batch, 3)");
    }
    input_name_ = session_->GetInputNameAllocated(0, allocator_).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator_).get();
  }

  std::array<float, kClasses> infer(const std::vector<float>& input) {
    if (input.size() != kInputElements) throw std::runtime_error("input buffer must contain 4000 FP32 values");
    const std::array<std::int64_t, 3> shape{1, 100, 40};
    // Tensor wrapper creation and output extraction are timed as request overhead;
    // input file I/O, model loading and initialization occur outside this method.
    auto tensor = Ort::Value::CreateTensor<float>(
        memory_, const_cast<float*>(input.data()), input.size(), shape.data(), shape.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    auto output = session_->Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
    const auto info = output.at(0).GetTensorTypeAndShapeInfo();
    if (info.GetElementCount() != kClasses) throw std::runtime_error("runtime returned unexpected output size");
    const float* data = output.at(0).GetTensorData<float>();
    return {data[0], data[1], data[2]};
  }

 private:
  Ort::Env env_;
  Ort::SessionOptions options_;
  Ort::MemoryInfo memory_;
  Ort::AllocatorWithDefaultOptions allocator_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
};

int argmax(const std::array<float, kClasses>& x) {
  return static_cast<int>(std::distance(x.begin(), std::max_element(x.begin(), x.end())));
}

double percentile(std::vector<double> values, double p) {
  std::sort(values.begin(), values.end());
  if (values.empty()) throw std::runtime_error("empty latency sample");
  const double index = p * static_cast<double>(values.size() - 1);
  const auto low = static_cast<std::size_t>(std::floor(index));
  const auto high = static_cast<std::size_t>(std::ceil(index));
  const double frac = index - static_cast<double>(low);
  return values[low] + (values[high] - values[low]) * frac;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const auto input = read_csv_floats(args.input, kInputElements);
    const auto reference = read_expected(args.expected_logits);
    InferenceEngine engine(args.model, args.threads);

    const auto actual = engine.infer(input);
    float max_error = 0.0F;
    for (std::size_t i = 0; i < kClasses; ++i) {
      max_error = std::max(max_error, std::abs(actual[i] - reference[i]));
    }
    const bool prediction_match = argmax(actual) == argmax(reference);
    if (!prediction_match || max_error > args.tolerance) {
      std::cerr << "C++/Python ONNX mismatch: max_abs=" << max_error
                << " tolerance=" << args.tolerance << " class_match=" << prediction_match << '\n';
      return 2;
    }

    std::ofstream raw(args.raw_csv, std::ios::trunc);
    if (!raw) throw std::runtime_error("cannot create raw timing CSV: " + args.raw_csv);
    raw << "model_id,repetition,iteration,latency_ns\n";
    std::vector<double> all_us;
    all_us.reserve(static_cast<std::size_t>(args.iterations) * args.repetitions);
    for (int repetition = 0; repetition < args.repetitions; ++repetition) {
      for (int i = 0; i < args.warmup; ++i) (void)engine.infer(input);
      std::vector<double> rep_us;
      rep_us.reserve(args.iterations);
      for (int i = 0; i < args.iterations; ++i) {
        const auto start = Clock::now();
        const auto logits = engine.infer(input);
        const auto stop = Clock::now();
        if (argmax(logits) != argmax(reference)) throw std::runtime_error("prediction changed during benchmark");
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
        raw << args.model_id << ',' << repetition + 1 << ',' << i + 1 << ',' << ns << '\n';
        rep_us.push_back(static_cast<double>(ns) / 1000.0);
      }
      all_us.insert(all_us.end(), rep_us.begin(), rep_us.end());
      std::cerr << args.model_id << " repetition " << repetition + 1 << '/' << args.repetitions
                << " complete; p50_us=" << percentile(rep_us, 0.50)
                << " p99_us=" << percentile(rep_us, 0.99) << '\n';
    }
    raw.flush();

    const double mean = std::accumulate(all_us.begin(), all_us.end(), 0.0) / static_cast<double>(all_us.size());
    double variance = 0.0;
    for (double x : all_us) variance += (x - mean) * (x - mean);
    variance /= static_cast<double>(all_us.size());
    std::cout << std::fixed << std::setprecision(6)
              << "model_id," << args.model_id << '\n'
              << "provider,CPUExecutionProvider\n"
              << "onnxruntime_version," << OrtGetApiBase()->GetVersionString() << '\n'
              << "batch_size,1\nprecision,FP32\nthreads," << args.threads
              << "\nwarmup_iterations_per_repetition," << args.warmup
              << "\nmeasured_iterations_per_repetition," << args.iterations
              << "\nrepetitions," << args.repetitions
              << "\nmean_us," << mean
              << "\nmedian_us," << percentile(all_us, 0.50)
              << "\np95_us," << percentile(all_us, 0.95)
              << "\np99_us," << percentile(all_us, 0.99)
              << "\np999_us," << percentile(all_us, 0.999)
              << "\nstddev_us," << std::sqrt(variance)
              << "\nthroughput_predictions_per_second," << 1.0e6 / mean
              << "\nreference_max_abs_logit_error," << max_error
              << "\nprediction_match,1\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << '\n';
    return 1;
  }
}
