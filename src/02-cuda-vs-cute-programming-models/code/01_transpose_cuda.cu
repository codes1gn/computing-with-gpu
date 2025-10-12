// Example 1 (skeleton): Matrix Transpose - CUDA (Shared Memory)
// Notes: Keep minimal compile-able skeleton; real implementation to be added in Task 9.

#include <cuda_runtime.h>
#include <cstdio>

__global__ void transpose_kernel(const float* __restrict__ in, float* __restrict__ out,
                                 int rows, int cols) {
  // TODO: implement tiled transpose with shared memory and bank-conflict padding
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < rows * cols) {
    out[idx] = in[idx]; // placeholder copy
  }
}

int main() {
  printf("[Ch02] transpose_cuda: skeleton placeholder\n");
  // TODO: allocate buffers, launch kernel, check results, free resources
  return 0;
}

