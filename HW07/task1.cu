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

// C[i][j] of A * B computed on the CPU, accumulated in double.
template <typename T>
T cpu_entry(const T *A, const T *B, unsigned int n, unsigned int i,
            unsigned int j) {
  double sum = 0.0;
  for (unsigned int k = 0; k < n; k++) {
    sum += static_cast<double>(A[static_cast<size_t>(i) * n + k]) *
           static_cast<double>(B[static_cast<size_t>(k) * n + j]);
  }
  return static_cast<T>(sum);
}

// Exact for int; relative tolerance for float/double (summation order differs).
template <typename T>
bool close_enough(T gpu, T cpu) {
  const double g = static_cast<double>(gpu), c = static_cast<double>(cpu);
  const double diff = g > c ? g - c : c - g;
  const double mag = c > 0 ? c : -c;
  return diff <= 1e-3 * (mag > 1.0 ? mag : 1.0);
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

  // Warm-up on a 1x1 problem: the first launch of a kernel pays a one-time
  // cost (loading it onto the GPU) that should not count in the timing.
  mm(A, B, C, 1, block_dim);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  mm(A, B, C, n, block_dim);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);

  // Check the two printed elements against a CPU dot product (stderr only, so
  // the required output stays the same).
  const T c0 = cpu_entry(A, B, n, 0, 0);
  const T cl = cpu_entry(A, B, n, n - 1, n - 1);
  if (!close_enough(C[0], c0) || !close_enough(C[nn - 1], cl)) {
    std::fprintf(stderr, "check failed: GPU %g %g, CPU %g %g\n",
                 static_cast<double>(C[0]), static_cast<double>(C[nn - 1]),
                 static_cast<double>(c0), static_cast<double>(cl));
  }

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