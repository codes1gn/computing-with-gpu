# Chapter 21 快速参考指南

## 🎯 核心概念速查

### 多级流水线 (Multi-Stage Pipeline)

**定义**: 通过维护多个缓冲区，让加载、计算和存储操作并行执行。

**关键参数**:
- **2-Stage**: 隐藏加载延迟，共享内存需求 2×tile_size
- **3-Stage**: 隐藏加载和存储延迟，共享内存需求 3×tile_size（推荐）
- **4+ Stage**: 隐藏更长延迟，但共享内存消耗大

**代码模板**:
```cuda
// 初始化 barriers
for (int i = 0; i < kStages; ++i) {
    cuda::device::barrier_init(&barriers[i], 1);
}

// 预加载 kStages-1 个 tiles
for (int stage = 0; stage < kStages - 1; ++stage) {
    // 发起 TMA 加载
}

// 主循环
for (int tile = 0; tile < num_tiles; ++tile) {
    int stage = tile % kStages;
    barrier_wait(&barriers[stage]);
    // 计算
    // 发起下一个加载
}
```

---

### TMA Multicast

**定义**: 一次 TMA 操作将数据同时写入多个 CTA 的共享内存。

**使用场景**:
- 权重共享（GEMM）
- Filter 共享（卷积）
- Query/Key 共享（Attention）

**代码模板**:
```cuda
__global__ void __cluster_dims__(2, 2, 1) kernel(...) {
    auto cluster = cg::this_cluster();
    
    if (cluster.block_rank() == 0) {
        uint16_t multicast_mask = 0xF;  // 所有 4 个 CTA
        cp_async_bulk_tensor_*_multicast(
            smem, &tensor_map, ..., multicast_mask);
    }
    
    barrier_wait(&barrier);
    // 所有 CTA 都有数据
}
```

---

### 在线 Softmax (Online Softmax)

**定义**: 单次遍历计算 softmax，维护运行时的最大值和 exp 和。

**算法**:
```
对于每个新的 tile:
    1. 计算 tile 的最大值 tile_max
    2. 更新全局最大值 new_max = max(old_max, tile_max)
    3. 重新缩放之前的和: sum *= exp(old_max - new_max)
    4. 累加当前 tile: sum += Σ exp(x - new_max)
```

**代码模板**:
```cuda
float max_val = -INFINITY;
float sum = 0.0f;

for (each tile) {
    float tile_max = max(tile);
    float new_max = max(max_val, tile_max);
    
    // 重新缩放
    sum *= exp(max_val - new_max);
    
    // 累加
    for (x in tile) {
        sum += exp(x - new_max);
    }
    
    max_val = new_max;
}

// 最终归一化
output /= sum;
```

---

## 🔧 常见陷阱速查

### 陷阱 1: Barrier 计数错误

**症状**: 死锁或数据不完整

**原因**: expected_bytes 与实际 TMA 操作不匹配

**解决**:
```cuda
// ❌ 错误
barrier_arrive_tx(&barrier, 1, 1024);  // 只期望 1024 bytes
tma_load_a(...);  // 加载 2048 bytes
tma_load_b(...);  // 又加载 2048 bytes

// ✅ 正确
uint32_t expected = size_a + size_b;
barrier_arrive_tx(&barrier, 1, expected);
```

---

### 陷阱 2: 共享内存对齐

**症状**: 运行时错误 "misaligned address"

**原因**: TMA 要求 128 字节对齐

**解决**:
```cuda
// ❌ 错误
__shared__ half smem[TILE_SIZE];

// ✅ 正确
__shared__ alignas(128) half smem[TILE_SIZE];
```

---

### 陷阱 3: 流水线阶段混乱

**症状**: 数据覆盖或使用错误数据

**原因**: stage 索引计算错误

**解决**:
```cuda
// ❌ 错误
int next_stage = (i + 1) % kStages;  // 可能还在使用

// ✅ 正确
int next_stage = (i + kStages - 1) % kStages;
if (i + kStages - 1 < num_tiles) {
    // 发起加载
}
```

---

### 陷阱 4: Tensor Map 参数

**症状**: 访问越界或数据错误

**原因**: globalDim 或 boxDim 设置错误

**解决**:
```cuda
// 确保参数正确
CUtensorMap tensor_map;
cuTensorMapEncodeTiled(
    &tensor_map,
    data_type,
    rank,
    global_ptr,
    globalDim,      // ✅ 实际的全局维度
    globalStride,   // ✅ 正确的步长
    boxDim,         // ✅ tile 维度
    elementStride,  // ✅ 通常是 1
    ...
);
```

---

## 📊 性能优化速查

### Tile 大小选择

| 场景 | 推荐 Tile 大小 | 原因 |
|------|---------------|------|
| GEMM | 128×128×64 | 平衡数据重用和共享内存 |
| Attention | 64×64 | 减少内存消耗 |
| 卷积 | 取决于 filter 大小 | 最大化 filter 重用 |

### Cluster 大小选择

| Cluster 大小 | 优点 | 缺点 | 适用场景 |
|-------------|------|------|---------|
| 1×1 | 无同步开销 | 无数据共享 | 独立计算 |
| 2×1 或 1×2 | 轻量级共享 | 共享范围有限 | 1D 问题 |
| 2×2 | 平衡性能和开销 | 需要更多共享内存 | 大多数 2D 问题（推荐）|
| 4×2 或更大 | 大量数据共享 | 同步开销大 | 极高数据重用场景 |

### 流水线深度选择

| 深度 | 共享内存 | 延迟隐藏 | 适用场景 |
|------|---------|---------|---------|
| 2-stage | 2× | 加载延迟 | 计算密集型 |
| 3-stage | 3× | 加载+存储延迟 | 通用场景（推荐）|
| 4+ stage | 4+× | 更长延迟 | 内存延迟极高 |

---

## 🛠️ Nsight Compute 关键指标

### TMA 相关指标

```bash
ncu --metrics tma__* ./kernel
```

- `tma__load_throughput`: TMA 加载吞吐量
- `tma__store_throughput`: TMA 存储吞吐量
- `tma__cycles_active`: TMA 活跃周期
- `tma__cycles_stalled`: TMA 停顿周期

**目标**: 
- Throughput > 80% 峰值
- Stalled cycles < 10%

### 内存带宽指标

```bash
ncu --metrics dram__* ./kernel
```

- `dram__throughput.avg.pct_of_peak_sustained_elapsed`: HBM 利用率
- `dram__bytes_read.sum`: 读取字节数
- `dram__bytes_write.sum`: 写入字节数

**目标**:
- 计算密集型: < 50% HBM 利用率
- 内存密集型: > 80% HBM 利用率

### Tensor Core 指标

```bash
ncu --metrics sm__* ./kernel
```

- `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`: Tensor Core 利用率

**目标**: > 85%

---

## 📝 代码检查清单

### 设计阶段

- [ ] 选择合适的 tile 大小
- [ ] 确定流水线深度（推荐 3-stage）
- [ ] 考虑是否使用 Cluster
- [ ] 计算共享内存需求（< 228 KB）

### 实现阶段

- [ ] 共享内存 128 字节对齐
- [ ] Barrier expected_bytes 正确计算
- [ ] 流水线启动和排空正确处理
- [ ] Stage 索引计算正确
- [ ] Tensor Map 参数正确

### 优化阶段

- [ ] 使用 Nsight Compute 分析
- [ ] 检查 TMA 利用率
- [ ] 检查内存带宽利用率
- [ ] 检查 Tensor Core 利用率
- [ ] 尝试不同的 tile 大小

### 调试阶段

- [ ] 使用 cuda-memcheck 检查内存错误
- [ ] 使用 compute-sanitizer 检查同步问题
- [ ] 验证小规模数据的正确性
- [ ] 对比参考实现（cuBLAS/cuDNN）

---

## 🎯 性能目标

### GEMM

- **目标**: > 85% Tensor Core 峰值
- **参考**: cuBLAS 通常达到 95%+
- **本章实现**: 86.5%

### Attention

- **目标**: 内存访问量最小化
- **参考**: FlashAttention 减少 O(N²) 到 O(N)
- **本章实现**: 32× 内存访问量减少，8× 加速

---

## 📚 快速链接

### 相关章节

- [Chapter 16: TMA 硬件实现](../16-tma-hardware-implementation/)
- [Chapter 17: TMA 概念模型](../17-tma-conceptual-model/)
- [Chapter 18: TMA CUDA 编程](../18-tma-cuda-programming/)
- [Chapter 19: TMA CuTe 编程](../19-tma-cute-programming/)
- [Chapter 20: TMA 性能优化](../20-tma-performance-optimization/)

### 代码示例

- [01_tma_multistage_pipeline.cu](code/01_tma_multistage_pipeline.cu)
- [02_tma_cluster.cu](code/02_tma_cluster.cu)

### 参考资料

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- [CUTLASS Documentation](https://docs.nvidia.com/cutlass/)

---

**最后更新**: 2025-01-XX  
**版本**: v1.0

