// Example 3 (skeleton): GEMM Tile - CUDA (manual indexing/loops)
// Notes: Minimal skeleton; detailed tile compute to be implemented later.

#include <cuda_runtime.h>
#include <cstdio>

__global__ void gemm_tile_kernel(const float* A, const float* B, float* C,
                                 int M, int N, int K) {
  // TODO: implement a single-tile GEMM (e.g., block-computed C tile)
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < M * N) {
    C[idx] = 0.0f; // placeholder
  }
}

int main() {
  printf("[Ch02] gemm_tile_cuda: skeleton placeholder\n");
  // TODO: allocate/init A,B,C; launch; verify; free
  return 0;
}

