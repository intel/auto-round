// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

#include "bestla/sycl/sycl_prologue_b.h"

using namespace bestla::sycl_prologue_b;

template <int Bits, typename Prologue>
bool verify(sycl::queue& queue, bool baseline, int width) {
  using Half = sycl::half;
  using Packed = std::conditional_t<Bits == 8, int8_t, uint8_t>;
  constexpr int columns = 64, group = 128;
  constexpr int code = -(1 << (Bits - 1));
  int groups = width / group;
  int packed_size = width * columns * Bits / 8;
  auto weights = sycl::malloc_shared<Packed>(packed_size, queue);
  auto scales = sycl::malloc_shared<Half>(groups * columns, queue);
  auto bias = sycl::malloc_shared<Half>(columns, queue);
  auto row = sycl::malloc_shared<Half>(width, queue);
  auto output = sycl::malloc_shared<Half>(columns, queue);
  std::fill_n(weights, packed_size, static_cast<Packed>(Bits == 8 ? code : 0));
  std::fill_n(scales, groups * columns, Half(1.f / group));
  std::fill_n(bias, columns, Half(0.5f));

  bool success = true;
  for (int position : {0, width - 1, -1}) {
    float reference;
    if (position < 0) {
      std::fill_n(row, width, Half(60000));
      reference = static_cast<float>(row[0]) * width * code / group + 0.5f;
    } else {
      std::fill_n(row, width, Half(0));
      row[position] = Half(65536.f / -code * 1.1f);
      reference = static_cast<float>(row[position]) * code / group + 0.5f;
    }
    Prologue::template gemv<typename Prologue::CfgGemvF16>(
        row, {weights, scales, groups, bias, nullptr}, output, columns, width, group, &queue).wait_and_throw();
    int nonfinite = 0, exact = 0;
    for (int column = 0; column < columns; ++column) {
      float value = static_cast<float>(output[column]);
      nonfinite += !std::isfinite(value);
      exact += value == static_cast<float>(Half(reference));
    }
    std::cout << (baseline ? "baseline" : "patched") << " S" << Bits << " K=" << width << " position=" << position
              << " ref=" << reference << " nonfinite=" << nonfinite << "/" << columns << " exact=" << exact << '\n';
    success &= baseline && position >= 0 ? nonfinite == columns : exact == columns;
  }
  sycl::free(weights, queue);
  sycl::free(scales, queue);
  sycl::free(bias, queue);
  sycl::free(row, queue);
  sycl::free(output, queue);
  return success;
}

template <int Bits, typename Prologue>
void measure(sycl::queue& queue, int width, int columns, int passes) {
  using Half = sycl::half;
  using Packed = std::conditional_t<Bits == 8, int8_t, uint8_t>;
  constexpr int group = 128, weight_count = 8, repeats = 5;
  const int groups = width / group;
  const size_t packed_size = static_cast<size_t>(width) * columns * Bits / 8;
  const size_t scale_size = static_cast<size_t>(groups) * columns;
  auto scales = sycl::malloc_device<Half>(scale_size, queue);
  auto row = sycl::malloc_device<Half>(width, queue);
  auto output = sycl::malloc_device<Half>(columns * weight_count, queue);
  std::array<Packed*, weight_count> weights;
  std::vector<Packed> staging(packed_size);
  std::mt19937 rng(2672);
  queue.fill(row, Half(1.f / 8), width);
  queue.fill(scales, Half(1.f / group), scale_size);
  for (auto& weight : weights) {
    weight = sycl::malloc_device<Packed>(packed_size, queue);
    for (auto& code : staging) code = static_cast<Packed>(rng() >> 24);
    queue.copy(staging.data(), weight, packed_size).wait_and_throw();
  }

  auto launch_chain = [&] {
    for (int index = 0; index < weight_count; ++index) {
      Prologue::template gemv<typename Prologue::CfgGemvF16>(
          row, {weights[index], scales, groups, nullptr, nullptr}, output + index * columns, columns, width, group,
          &queue);
    }
  };
  for (int warmup = 0; warmup < 10; ++warmup) launch_chain();
  queue.wait_and_throw();
  std::array<double, repeats> samples;
  for (auto& sample : samples) {
    auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < passes; ++pass) launch_chain();
    queue.wait_and_throw();
    auto usec = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
    sample = usec.count() / (static_cast<double>(passes) * weight_count);
  }
  auto sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  std::cout << "{\"kind\":\"timing\",\"bits\":" << Bits << ",\"shape\":[" << width << ',' << columns
            << "],\"dtype\":\"fp16\",\"us\":" << sorted[repeats / 2] << ",\"samples_us\":[";
  for (size_t index = 0; index < samples.size(); ++index) std::cout << (index ? "," : "") << samples[index];
  std::cout << "]}" << std::endl;

  for (auto weight : weights) sycl::free(weight, queue);
  sycl::free(scales, queue);
  sycl::free(row, queue);
  sycl::free(output, queue);
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
  if (devices.size() != 1) return 2;
  const auto& device = devices.front();
  auto pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
  std::cout << "PCI=" << pci << " " << device.get_info<sycl::info::device::name>() << '\n';
  if (pci != argv[2]) return 2;
  bool baseline = std::string_view(argv[1]) == "baseline";
  sycl::queue queue(device, sycl::property::queue::in_order{});
  if (argc == 4) {
    std::string_view count(argv[3]);
    int passes = 0;
    auto [end, error] = std::from_chars(count.begin(), count.end(), passes);
    if (error != std::errc{} || end != count.end() || passes < 1) return 2;
    for (int columns : {4096, 8192, 14336}) {
      measure<2, WeightS2T<sycl::half>>(queue, 4096, columns, passes);
      measure<4, WeightS4T<sycl::half>>(queue, 4096, columns, passes);
      measure<8, WeightS8T<sycl::half>>(queue, 4096, columns, passes);
    }
    return 0;
  }
  bool success = true;
  for (int width : {4096, 4352}) {
    success &= verify<2, WeightS2T<sycl::half>>(queue, baseline, width);
    success &= verify<4, WeightS4T<sycl::half>>(queue, baseline, width);
    success &= verify<8, WeightS8T<sycl::half>>(queue, baseline, width);
  }
  return success ? 0 : 1;
}