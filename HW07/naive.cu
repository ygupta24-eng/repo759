// For HW07 1e: naive (non-tiled) GPU matmul, one thread per element of C,
// every operand read straight from global memory. Same setup as task1:
// managed memory prefetched to the GPU, one warm-up, timed with CUDA events.
// Usage: ./naive n block_dim   -> prints C[0], C[n*n-1], time (ms), float
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>

__global__ void naive_kernel(const float *A, const float *B, float *C,
                             unsigned int n) {
  const unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
  const unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= n || col >= n) return;
  float sum = 0.0f;
  for (unsigned int k = 0; k < n; k++) {
    sum += A[static_cast<size_t>(row) * n + k] *
           B[static_cast<size_t>(k) * n + col];
  }
  C[static_cast<size_t>(row) * n + col] = sum;
}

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

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s n block_dim\n", argv[0]);
    return 1;
  }
  const unsigned int n = std::strtoul(argv[1], nullptr, 10);
  const unsigned int bd = std::strtoul(argv[2], nullptr, 10);
  const size_t nn = static_cast<size_t>(n) * n;

  float *A, *B, *C;
  cudaMallocManaged(&A, nn * sizeof(float));
  cudaMallocManaged(&B, nn * sizeof(float));
  cudaMallocManaged(&C, nn * sizeof(float));
  std::mt19937 gen(759);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < nn; i++) {
    A[i] = dist(gen);
    B[i] = dist(gen);
  }
  int dev = 0;
  cudaGetDevice(&dev);
  prefetch_to_device(A, nn * sizeof(float), dev);
  prefetch_to_device(B, nn * sizeof(float), dev);
  prefetch_to_device(C, nn * sizeof(float), dev);
  cudaDeviceSynchronize();

  const dim3 block(bd, bd);
  const dim3 grid((n + bd - 1) / bd, (n + bd - 1) / bd);
  naive_kernel<<<dim3(1, 1), block>>>(A, B, C, 1);  // warm-up
  cudaDeviceSynchronize();

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);
  naive_kernel<<<grid, block>>>(A, B, C, n);
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  std::printf("%g\n%g\n%g\n", C[0], C[nn - 1], ms);

  cudaFree(A);
  cudaFree(B);
  cudaFree(C);
  return 0;
}