# Chapter 08 代码示例

本目录包含 Chapter 08: 异步执行与 Asynchronous Barrier 的所有代码示例。

## 环境要求

### 硬件要求
- **推荐**：NVIDIA GPU with Compute Capability 8.0+ (Ampere/Hopper)
  - RTX 30 系列 (Ampere)
  - RTX 40 系列 (Ada Lovelace)
  - A100, H100 (数据中心)
- **最低**：Compute Capability 7.0+ (Volta)
  - 注意：CC 7.0-7.9 使用软件模拟，性能提升不明显

### 软件要求
- CUDA Toolkit 11.7+ (推荐 12.0+)
- CMake 3.18+
- C++17 编译器
  - GCC 7.0+
  - Clang 5.0+
  - MSVC 2019+

## 编译

### Linux / macOS

```bash
# 创建构建目录
mkdir build
cd build

# 配置 CMake
cmake ..

# 编译所有示例
make -j$(nproc)

# 或编译单个示例
make 01_async_barrier_basic
```

### Windows

```cmd
# 创建构建目录
mkdir build
cd build

# 配置 CMake
cmake ..

# 编译（使用 Visual Studio）
cmake --build . --config Release

# 或使用 MSBuild
msbuild Chapter08_AsyncBarrier.sln /p:Configuration=Release
```

## 代码示例列表

### 01_async_barrier_basic.cu
**功能**：演示 Asynchronous Barrier 的基本用法

**内容**：
- Barrier 初始化
- Arrive-Wait 分离模式
- 隐藏延迟的独立计算
- 与 `__syncthreads()` 的性能对比
- Arrive-and-Drop（提前退出）

**运行**：
```bash
./01_async_barrier_basic
```

**预期输出**：
```
Device: NVIDIA H100
Compute Capability: 9.0

=== Benchmark: Traditional vs Asynchronous Barrier ===
Problem size: 1048576 elements
Block size: 256 threads
Iterations: 100

Traditional __syncthreads(): 12.345 ms
Asynchronous Barrier: 10.123 ms

Speedup: 1.22x
✓ Asynchronous Barrier is faster!

=== Testing Early Exit (Arrive-and-Drop) ===
Early exit kernel completed successfully.

=== All tests passed! ===
```

### 02_memcpy_async_barrier.cu (待创建)
**功能**：演示 memcpy_async 与 Barrier 的协同

**内容**：
- 异步内存拷贝
- Arrive-On 机制
- 双缓冲流水线
- 性能分析

### 03_multi_stage_pipeline.cu (待创建)
**功能**：实现多阶段流水线

**内容**：
- 2-stage 流水线
- 3-stage 流水线
- N-stage 流水线
- 流水线深度的性能权衡

### 04_warp_specialization.cu (待创建)
**功能**：演示 Warp Specialization（Producer-Consumer 模式）

**内容**：
- Producer Warp 和 Consumer Warp 分工
- 双缓冲管理
- 多 Barrier 协调
- 性能优化

### 05_profile_async.sh (待创建)
**功能**：使用 Nsight Compute 分析异步执行性能

**内容**：
- 性能分析脚本
- 关键指标收集
- 性能瓶颈识别

## 性能分析

### 使用 Nsight Compute

```bash
# 分析基本示例
ncu --set full -o 01_async_barrier_basic ./01_async_barrier_basic

# 查看报告
ncu-ui 01_async_barrier_basic.ncu-rep
```

### 关键指标

- **Barrier Efficiency**：Barrier 操作的效率
- **Warp Stall Reasons**：Warp 停顿原因
- **Memory Throughput**：内存吞吐量
- **Compute Throughput**：计算吞吐量
- **Occupancy**：占用率

## 常见问题

### Q1: 编译错误 "cuda::barrier not found"
**A**: 确保使用 CUDA 11.7+ 并启用 C++17：
```cmake
set(CMAKE_CUDA_STANDARD 17)
```

### Q2: 运行时错误 "illegal memory access"
**A**: 检查：
1. Barrier 是否正确初始化
2. Expected Arrival Count 是否正确
3. 所有 Arrive 是否有对应的 Wait

### Q3: 性能提升不明显
**A**: 可能原因：
1. GPU 不支持硬件加速（CC < 8.0）
2. Arrive-Wait 之间的独立计算不足
3. 内存带宽已饱和

### Q4: 死锁
**A**: 检查：
1. 所有参与线程是否都调用了 Arrive
2. Phase 管理是否正确
3. 是否有线程提前退出但未调用 arrive_and_drop()

## 调试技巧

### 1. 使用 cuda-gdb

```bash
cuda-gdb ./01_async_barrier_basic
(cuda-gdb) break async_barrier_kernel
(cuda-gdb) run
(cuda-gdb) info cuda threads
```

### 2. 使用 Compute Sanitizer

```bash
compute-sanitizer --tool memcheck ./01_async_barrier_basic
compute-sanitizer --tool racecheck ./01_async_barrier_basic
compute-sanitizer --tool synccheck ./01_async_barrier_basic
```

### 3. 添加调试输出

```cpp
if (threadIdx.x == 0 && blockIdx.x == 0) {
    printf("Phase %d: Count = %d\n", phase, count);
}
```

## 参考资料

- [CUDA C++ Programming Guide - Asynchronous Barrier](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-barrier)
- [CUDA C++ Core Libraries - cuda::barrier](https://nvidia.github.io/cccl/libcudacxx/extended_api/synchronization_primitives/barrier.html)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)

## 许可证

本代码示例遵循 MIT 许可证。详见项目根目录的 LICENSE 文件。

## 贡献

欢迎提交 Issue 和 Pull Request！

---

**最后更新**：2025-01-15

