# Chapter 05 代码示例

本目录包含 Chapter 05 (Hopper 架构深度解析) 的代码示例。

## 代码列表

### 01_query_hopper_features.cu
**功能**：查询和显示 Hopper GPU 的特性和规格

**编译**：
```bash
nvcc -arch=sm_90 -o query_hopper 01_query_hopper_features.cu
```

**运行**：
```bash
./query_hopper
```

**输出示例**：
```
================================================================
           HOPPER GPU FEATURE QUERY TOOL
================================================================
Found 1 CUDA device(s)

================================================================
GPU 0: NVIDIA H100 PCIe
================================================================
Compute Capability: 9.0
Architecture: Hopper (sm_90)
Clock Rate: 1.98 GHz
Memory Clock Rate: 2.62 GHz

================================================================
COMPUTE RESOURCES
================================================================
Number of SMs: 132
CUDA Cores per SM: 128
Total CUDA Cores: 16896
Warp Size: 32
Max Threads per SM: 2048
Max Threads per Block: 1024
...
```

**学习要点**：
- 如何使用 `cudaGetDeviceProperties()` 查询 GPU 属性
- Hopper 架构的关键规格
- 如何区分不同的 GPU 架构

---

### 02_tensor_core_wmma.cu
**功能**：使用 WMMA API 进行 FP16 矩阵乘法，展示 Tensor Core 的使用

**编译**：
```bash
nvcc -arch=sm_90 -o tensor_core_wmma 02_tensor_core_wmma.cu
```

**运行**：
```bash
./tensor_core_wmma
```

**学习要点**：
- WMMA API 的基本使用
- Tensor Core 的数据流
- FP16 矩阵乘法
- 性能测量和验证

---

### 03_thread_block_cluster.cu
**功能**：演示 Thread Block Cluster 和 Distributed Shared Memory 的使用

**编译**：
```bash
nvcc -arch=sm_90 -std=c++17 -o cluster_demo 03_thread_block_cluster.cu
```

**运行**：
```bash
./cluster_demo
```

**学习要点**：
- Thread Block Cluster 的配置和启动
- Distributed Shared Memory 的访问
- Cluster 内的同步
- 跨 CTA 通信

---

### 04_async_barrier_demo.cu
**功能**：演示 Asynchronous Barrier 的使用和性能优势

**编译**：
```bash
nvcc -arch=sm_90 -std=c++17 -o async_barrier 04_async_barrier_demo.cu
```

**运行**：
```bash
./async_barrier
```

**学习要点**：
- Asynchronous Barrier 的创建和使用
- 异步同步模式
- 双缓冲技术
- 与传统 __syncthreads() 的对比

---

## 编译要求

- **CUDA Toolkit**: 11.8 或更高版本
- **GPU**: Hopper 架构 (Compute Capability 9.0) 或更高
- **编译器**: nvcc

## 编译选项说明

- `-arch=sm_90`: 指定 Hopper 架构 (Compute Capability 9.0)
- `-O3`: 启用最高级别优化
- `-use_fast_math`: 使用快速数学库
- `-lineinfo`: 包含行号信息，便于调试

## 运行环境

这些代码示例需要在 Hopper GPU 上运行才能体验完整功能。如果在较旧的 GPU 上运行，某些 Hopper 特定的功能将不可用。

## 故障排除

### 编译错误：`unsupported GPU architecture 'compute_90'`
**原因**：CUDA Toolkit 版本过低
**解决**：升级到 CUDA 11.8 或更高版本

### 运行时错误：`no kernel image is available for execution on the device`
**原因**：GPU 不支持 sm_90
**解决**：在 Hopper GPU 上运行，或修改编译选项为 `-arch=sm_80` (Ampere)

### 性能不如预期
**原因**：可能的原因包括：
- GPU 未运行在最高性能模式
- 数据传输成为瓶颈
- Kernel 配置不当

**解决**：
- 使用 `nvidia-smi -q -d PERFORMANCE` 检查 GPU 状态
- 使用 Nsight Compute 分析性能瓶颈
- 调整 Block 大小和 Grid 大小

## 参考资料

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [CUDA Runtime API Documentation](https://docs.nvidia.com/cuda/cuda-runtime-api/)

---

**最后更新**：2025-01-15

