#include "matmul.cuh"

#include <cstddef>

// Tiled matrix multiplication C = A * B for n x n row-major matrices.
// Each block computes one block_dim x block_dim tile of C. The tiles of A and
// B it needs are staged through shared memory one at a time, so each element
// of A and B is read from global memory n / block_dim times instead of n.
// Tiles that hang past the edge of the matrix are padded with zeros, so n
// does not need to be a multiple of block_dim.
template <typename T>
__global__ void matmul_kernel(const T *A, const T *B, T *C, unsigned int n) {
  // Dynamic shared memory: tile of A followed by tile of B.
  // Declared as raw bytes so the kernel works for every T.
  extern __shared__ unsigned char smem[];
  const unsigned int bd = blockDim.x;
  T *As = reinterpret_cast<T *>(smem);
  T *Bs = As + bd * bd;

  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const unsigned int row = blockIdx.y * bd + ty;
  const unsigned int col = blockIdx.x * bd + tx;

  T sum = 0;
  const unsigned int num_tiles = (n + bd - 1) / bd;
  for (unsigned int t = 0; t < num_tiles; t++) {
    const unsigned int a_col = t * bd + tx;  // column of A this thread loads
    const unsigned int b_row = t * bd + ty;  // row of B this thread loads

    As[ty * bd + tx] = (row < n && a_col < n)
                           ? A[static_cast<size_t>(row) * n + a_col]
                           : static_cast<T>(0);
    Bs[ty * bd + tx] = (b_row < n && col < n)
                           ? B[static_cast<size_t>(b_row) * n + col]
                           : static_cast<T>(0);
    __syncthreads();  // tiles fully loaded before anyone reads them

    for (unsigned int k = 0; k < bd; k++) {
      sum += As[ty * bd + k] * Bs[k * bd + tx];
    }
    __syncthreads();  // everyone done with the tiles before the next load
  }

  if (row < n && col < n) {
    C[static_cast<size_t>(row) * n + col] = sum;
  }
}

// Same tiled algorithm with the tile size fixed at compile time (8, 16 or 32,
// the common block sizes). The compiler can then fully unroll the loop over
// the tile and turn the shared-memory index math into constants, which the
// general kernel above cannot do because blockDim.x is only known at run time.
template <typename T, unsigned int TILE>
__global__ void matmul_kernel_fixed(const T *A, const T *B, T *C,
                                    unsigned int n) {
  extern __shared__ unsigned char smem[];
  T *As = reinterpret_cast<T *>(smem);
  T *Bs = As + TILE * TILE;

  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const unsigned int row = blockIdx.y * TILE + ty;
  const unsigned int col = blockIdx.x * TILE + tx;

  T sum = 0;
  const unsigned int num_tiles = (n + TILE - 1) / TILE;
  for (unsigned int t = 0; t < num_tiles; t++) {
    const unsigned int a_col = t * TILE + tx;
    const unsigned int b_row = t * TILE + ty;
    As[ty * TILE + tx] = (row < n && a_col < n)
                             ? A[static_cast<size_t>(row) * n + a_col]
                             : static_cast<T>(0);
    Bs[ty * TILE + tx] = (b_row < n && col < n)
                             ? B[static_cast<size_t>(b_row) * n + col]
                             : static_cast<T>(0);
    __syncthreads();

#pragma unroll
    for (unsigned int k = 0; k < TILE; k++) {
      sum += As[ty * TILE + k] * Bs[k * TILE + tx];
    }
    __syncthreads();
  }

  if (row < n && col < n) {
    C[static_cast<size_t>(row) * n + col] = sum;
  }
}

template <typename T>
__host__ static void matmul_tiled(const T *A, const T *B, T *C,
                                  unsigned int n, unsigned int block_dim) {
  const dim3 block(block_dim, block_dim);
  const unsigned int g = (n + block_dim - 1) / block_dim;
  const dim3 grid(g, g);
  const size_t shmem = 2 * static_cast<size_t>(block_dim) * block_dim * sizeof(T);
  // One kernel call; a compile-time tile size when block_dim allows it.
  switch (block_dim) {
    case 8:
      matmul_kernel_fixed<T, 8><<<grid, block, shmem>>>(A, B, C, n);
      break;
    case 16:
      matmul_kernel_fixed<T, 16><<<grid, block, shmem>>>(A, B, C, n);
      break;
    case 32:
      matmul_kernel_fixed<T, 32><<<grid, block, shmem>>>(A, B, C, n);
      break;
    default:
      matmul_kernel<T><<<grid, block, shmem>>>(A, B, C, n);
      break;
  }
  cudaDeviceSynchronize();
}

__host__ void matmul_1(const int *A, const int *B, int *C, unsigned int n,
                       unsigned int block_dim) {
  matmul_tiled<int>(A, B, C, n, block_dim);
}

__host__ void matmul_2(const float *A, const float *B, float *C,
                       unsigned int n, unsigned int block_dim) {
  matmul_tiled<float>(A, B, C, n, block_dim);
}

__host__ void matmul_3(const double *A, const double *B, double *C,
                       unsigned int n, unsigned int block_dim) {
  matmul_tiled<double>(A, B, C, n, block_dim);
}