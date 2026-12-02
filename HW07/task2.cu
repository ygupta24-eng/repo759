#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "reduce.cuh"

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s N threads_per_block\n", argv[0]);
    return 1;
  }
  const unsigned int N = std::strtoul(argv[1], nullptr, 10);
  const unsigned int tpb = std::strtoul(argv[2], nullptr, 10);
  if (N == 0 || tpb == 0 || tpb > 1024) {
    std::fprintf(stderr, "need N > 0 and 0 < threads_per_block <= 1024\n");
    return 1;
  }

  // Host array of N random numbers in [-1, 1].
  std::vector<float> h(N);
  std::mt19937 gen(759);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto &x : h) x = dist(gen);

  // Device input, and an output array with one slot per block of the first
  // kernel call (each block reduces 2 * tpb elements).
  const unsigned int blocks = (N + 2 * tpb - 1) / (2 * tpb);
  float *d_in = nullptr, *d_out = nullptr;
  cudaMalloc(&d_in, static_cast<size_t>(N) * sizeof(float));
  cudaMalloc(&d_out, static_cast<size_t>(blocks) * sizeof(float));
  cudaMemcpy(d_in, h.data(), static_cast<size_t>(N) * sizeof(float),
             cudaMemcpyHostToDevice);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  reduce(&d_in, &d_out, N, tpb);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  float sum = 0.0f;
  cudaMemcpy(&sum, d_in, sizeof(float), cudaMemcpyDeviceToHost);
  std::printf("%g\n%g\n", sum, ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_in);
  cudaFree(d_out);
  return 0;
}