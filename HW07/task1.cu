#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "matmul.cuh"

// Moves managed memory to the GPU. CUDA 13 changed cudaMemPrefetchAsync to
// take a cudaMemLocation and flags instead of a device number.
static void prefetch_to_device(const void *p, size_t bytes, int dev) {
#if CUDART_VERSION >= 13000
  cudaMemLocation loc{};
  loc.type = cudaMemLocationTypeDevice;
  loc.id = dev;
  cudaMemPrefetchAsync(p, bytes, loc, 0);
#else
  cudaMemPrefetchAsync(p, bytes, dev);
#endif
}

// Fills A and B (n x n, managed memory) with random values, moves them to the
// GPU, times one call of mm(A, B, C, n, block_dim) with CUDA events, and
// prints C[0], C[n*n - 1] and the time in ms.
template <typename T, typename Dist, typename MM>
void run(MM mm, unsigned int n, unsigned int block_dim, Dist dist,
         std::mt19937 &gen) {
  const size_t nn = static_cast<size_t>(n) * n;
  T *A, *B, *C;
  cudaMallocManaged(&A, nn * sizeof(T));
  cudaMallocManaged(&B, nn * sizeof(T));
  cudaMallocManaged(&C, nn * sizeof(T));
  for (size_t i = 0; i < nn; i++) {
    A[i] = static_cast<T>(dist(gen));
    B[i] = static_cast<T>(dist(gen));
  }

  // Copy the matrices to device memory before timing, so the timing measures
  // the multiplication and not the page migration.
  int dev = 0;
  cudaGetDevice(&dev);
  prefetch_to_device(A, nn * sizeof(T), dev);
  prefetch_to_device(B, nn * sizeof(T), dev);
  prefetch_to_device(C, nn * sizeof(T), dev);
  cudaDeviceSynchronize();

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  mm(A, B, C, n, block_dim);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  std::printf("%g\n%g\n%g\n", static_cast<double>(C[0]),
              static_cast<double>(C[nn - 1]), ms);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(A);
  cudaFree(B);
  cudaFree(C);
}

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s n block_dim\n", argv[0]);
    return 1;
  }
  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const unsigned int block_dim = std::strtoul(argv[2], nullptr, 10);
  if (n == 0 || block_dim == 0 || block_dim > 32) {
    std::fprintf(stderr, "need n > 0 and 0 < block_dim <= 32\n");
    return 1;
  }

  std::mt19937 gen(759);
  // ints in [-10, 10]: |C| <= 100 * 2^14, well inside int range
  run<int>(matmul_1, n, block_dim, std::uniform_int_distribution<int>(-10, 10),
           gen);
  run<float>(matmul_2, n, block_dim,
             std::uniform_real_distribution<float>(-1.0f, 1.0f), gen);
  run<double>(matmul_3, n, block_dim,
              std::uniform_real_distribution<double>(-1.0, 1.0), gen);
  return 0;
}