# Chapter 02 Reference Summary (CUDA vs CuTe)

> Concise notes extracted to support Chapter 02 writing. Keep facts precise and cite primary sources.

## CUDA Programming Model (CUDA C++ Programming Guide)
- Execution hierarchy: Grid → Block → Thread; built-ins: gridDim, blockIdx, blockDim, threadIdx [CUDA C++ Programming Guide]
- Warp: NVIDIA GPUs execute threads in warps of 32 threads (SIMT) [CUDA C++ Programming Guide]
- Thread block size: limited by device; commonly up to 1024 threads per block on recent architectures. Always check deviceQuery or device props [CUDA Runtime API]
- Memory hierarchy: Global, Shared (per-SM), Registers, plus Constant/Texture spaces [CUDA C++ Programming Guide]
- Synchronization: __syncthreads (block), __syncwarp (warp), kernel boundary / cudaDeviceSynchronize (grid) [CUDA C++ Programming Guide]
- Memory coalescing and bank conflicts: coalesced global access improves bandwidth; shared memory has banks; avoid bank conflicts by padding or access pattern design [Best Practices Guide]

## CUDA Runtime Basics
- Allocation/Transfer: cudaMalloc, cudaFree, cudaMemcpy (H2D/D2H/D2D) [CUDA Runtime API]
- Error handling: cudaGetLastError / cudaPeekAtLastError; always check return codes [CUDA Runtime API]

## CuTe DSL (CUTLASS/CuTe Documentation)
- Philosophy: Declarative, compile-time description of data layout and operation; minimizes manual index math
- Core abstractions:
  - Layout = Shape + Stride (mapping N-D logical coordinates to 1-D memory) [CuTe Layout]
  - Tensor = Pointer + Layout (typed view over memory with shape/stride semantics) [CuTe Tensor]
  - Coord (multi-dimensional indices), Shape (compile-time extents), Stride (compile-time steps)
- Operations:
  - Composition/Partition/Tile to build complex layouts from simple ones
  - TiledCopy, TiledMMA provide optimized data movement/compute patterns that compose with layouts
- Compile-time computation advantages: zero runtime index overhead, type safety, more optimization opportunities

## Example Parallels (for Chapter 02)
- Thread index vs Coord: CUDA computes linear index; CuTe builds Coord and lets Layout map to memory
- Manual pointer arithmetic vs Tensor(): CUDA uses row*ld + col; CuTe uses tensor(row, col)
- Hand-written loops vs declarative ops: CUDA explicit for-loops; CuTe copy/partition/mma describe intent

## Performance Considerations
- CuTe can match/beat hand-written CUDA when using hardware features (e.g., cp.async/TMA, tensor cores) via library constructs, while preserving readability
- Fair comparisons must ensure identical algorithmic work, tile sizes, memory traffic, and synchronization assumptions

## Citations / URLs
1) CUDA C++ Programming Guide — https://docs.nvidia.com/cuda/cuda-c-programming-guide/
2) CUDA Runtime API — https://docs.nvidia.com/cuda/cuda-runtime-api/
3) CUDA C++ Best Practices Guide — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
4) CuTe Docs (Index) — https://docs.nvidia.com/cutlass/media/docs/cpp/cute/index.html
5) CuTe Quickstart — https://docs.nvidia.com/cutlass/media/docs/cpp/cute/00_quickstart.html
6) CuTe Layout — https://docs.nvidia.com/cutlass/media/docs/cpp/cute/01_layout.html
7) CuTe Tensor — https://docs.nvidia.com/cutlass/media/docs/cpp/cute/03_tensor.html

