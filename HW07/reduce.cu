#include "reduce.cuh"

#include <utility>

// Reduction #4, "first add during global load": each block reduces
// 2 * blockDim.x input elements. Each thread adds two elements while loading
// them into shared memory, so no thread is idle on the first step and half as
// many blocks are needed. The block's partial sum goes to g_odata[blockIdx.x].
__global__ void reduce_kernel(float *g_idata, float *g_odata, unsigned int n) {
  extern __shared__ float sdata[];
  const unsigned int tid = threadIdx.x;
  const unsigned int i = blockIdx.x * (blockDim.x * 2) + threadIdx.x;

  float v = 0.0f;
  if (i < n) v = g_idata[i];
  if (i + blockDim.x < n) v += g_idata[i + blockDim.x];
  sdata[tid] = v;
  __syncthreads();

  // Tree reduction with sequential addressing. 'active' halves (rounding up)
  // each step, so this also works when blockDim.x is not a power of 2.
  for (unsigned int active = blockDim.x; active > 1;) {
    const unsigned int half = (active + 1) / 2;
    if (tid < active - half) sdata[tid] += sdata[tid + half];
    __syncthreads();
    active = half;
  }

  if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}

__host__ void reduce(float **input, float **output, unsigned int N,
                     unsigned int threads_per_block) {
  float *in = *input;
  float *out = *output;
  const size_t shmem = threads_per_block * sizeof(float);
  const unsigned int per_block = 2 * threads_per_block;

  // Each pass turns n values into one partial sum per block. The partial sums
  // become the input of the next pass, until a single value is left. The two
  // buffers swap roles each pass; 'output' is long enough for the first pass
  // and every later pass needs fewer slots.
  unsigned int n = N;
  while (n > 1) {
    const unsigned int blocks = (n + per_block - 1) / per_block;
    reduce_kernel<<<blocks, threads_per_block, shmem>>>(in, out, n);
    std::swap(in, out);
    n = blocks;
  }

  // The sum is now in[0]. Hand the buffers back so that *input points at it.
  *input = in;
  *output = out;
  cudaDeviceSynchronize();
}