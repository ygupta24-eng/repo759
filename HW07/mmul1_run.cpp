// For HW07 1f: times HW02's serial mmul1 (i-j-k loop, doubles) for one n.
// Built against the unchanged HW02 matmul.cpp / matmul.h.
// Usage: ./mmul1_run n   -> prints n and time (ms)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "matmul.h"

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s n\n", argv[0]);
    return 1;
  }
  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const size_t nn = static_cast<size_t>(n) * n;
  std::vector<double> A(nn), B(nn), C(nn);
  std::mt19937 gen(759);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (size_t i = 0; i < nn; i++) {
    A[i] = dist(gen);
    B[i] = dist(gen);
  }

  const auto t0 = std::chrono::high_resolution_clock::now();
  mmul1(A.data(), B.data(), C.data(), n);
  const auto t1 = std::chrono::high_resolution_clock::now();
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("n=%u ms=%g C0=%g\n", n, ms, C[0]);
  return 0;
}