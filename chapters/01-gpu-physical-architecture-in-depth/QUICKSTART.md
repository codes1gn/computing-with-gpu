# Chapter 01: 快速开始指南

> 5 分钟快速上手第 1 章内容

---

## 📖 阅读顺序

### 推荐路径（首次阅读）

1. **开始**: 阅读 [content.md](content.md) 的概述部分（5 分钟）
2. **代码**: 运行 `01_query_device_properties` 查看你的 GPU（2 分钟）
3. **深入**: 按顺序阅读 6 个章节（60-90 分钟）
4. **实践**: 运行 `02_simple_kernel` 和 Nsight Compute 分析（10 分钟）
5. **总结**: 回顾本章小结和关键要点（5 分钟）

### 快速路径（复习）

1. 查看 [PROGRESS_SUMMARY.md](PROGRESS_SUMMARY.md) 了解章节结构
2. 直接跳到感兴趣的章节
3. 运行代码示例验证理解

---

## 💻 运行代码示例

### 前置要求

```bash
# 检查 CUDA 安装
nvcc --version

# 检查 GPU
nvidia-smi

# 检查 Nsight Compute
ncu --version
```

### 编译和运行

```bash
# 进入代码目录
cd chapters/01-gpu-physical-architecture-in-depth/code

# 方法 1: 使用 CMake（推荐）
mkdir build && cd build
cmake ..
make
./01_query_device_properties
./02_simple_kernel

# 方法 2: 直接使用 nvcc
nvcc -o 01_query_device_properties 01_query_device_properties.cu
./01_query_device_properties

nvcc -o 02_simple_kernel 02_simple_kernel.cu
./02_simple_kernel

# 方法 3: 使用 Nsight Compute 分析
chmod +x 03_profile_with_ncu.sh
./03_profile_with_ncu.sh
```

### 预期输出

**01_query_device_properties**:
```
GPU Device 0: NVIDIA H100 PCIe
  Number of SMs:             132
  Total CUDA Cores:          16896
  Total Memory:              80.00 GB
  Memory Bandwidth:          3352.00 GB/s
  ...
```

**02_simple_kernel**:
```
Configuration:
  Vector size:       16777216 elements
  Block size:        256 threads
  Grid size:         65536 blocks

Performance Metrics:
  Average kernel time:    0.1234 ms
  Throughput:             136.00 GFLOPS
  Memory bandwidth:       1234.56 GB/s
  Bandwidth utilization:  36.84%
```

---

## 📚 章节导航

### Section 1: GPU 芯片物理布局
**文件**: [content/section_1_chip_layout.md](content/section_1_chip_layout.md)  
**时长**: 15 分钟  
**重点**: 
- GPC/TPC/SM 层次结构
- Crossbar 互连
- HBM3 物理连接

### Section 2: SM 深入解析
**文件**: [content/section_2_sm_architecture.md](content/section_2_sm_architecture.md)  
**时长**: 20 分钟  
**重点**:
- CUDA Core 和 Tensor Core
- Register File 和 Shared Memory
- Warp Scheduler

### Section 3: Memory Hierarchy
**文件**: [content/section_3_memory_hierarchy.md](content/section_3_memory_hierarchy.md)  
**时长**: 20 分钟  
**重点**:
- 5 级内存层次
- 延迟和带宽
- Bank Conflict

### Section 4: Hopper H100 规格
**文件**: [content/section_4_hopper_specs.md](content/section_4_hopper_specs.md)  
**时长**: 15 分钟  
**重点**:
- 完整硬件规格
- TMA、Cluster 等新特性
- 架构对比

### Section 5: 硬件-软件映射
**文件**: [content/section_5_hardware_software_mapping.md](content/section_5_hardware_software_mapping.md)  
**时长**: 15 分钟  
**重点**:
- Thread Block → SM
- Warp → Scheduler
- 性能优化基础

### Section 6: Nsight Compute
**文件**: [content/section_6_nsight_compute.md](content/section_6_nsight_compute.md)  
**时长**: 10 分钟  
**重点**:
- 基本使用
- 关键指标
- 性能分析

---

## 🎯 学习检查点

完成本章后，你应该能够回答以下问题：

### 基础问题
- [ ] Hopper H100 有多少个 SM？
- [ ] 每个 SM 有多少个 CUDA Cores？
- [ ] HBM3 的带宽是多少？
- [ ] L2 Cache 的容量是多少？

### 进阶问题
- [ ] SM 内部有哪些主要组件？
- [ ] 什么是 Bank Conflict？如何避免？
- [ ] Thread Block 如何映射到 SM？
- [ ] 如何使用 Nsight Compute 分析性能？

### 实践问题
- [ ] 如何查询 GPU 的硬件属性？
- [ ] 如何计算理论 Occupancy？
- [ ] 如何识别性能瓶颈（计算 vs. 内存）？
- [ ] 如何优化内存访问模式？

**答案**: 所有答案都在章节内容中 😊

---

## 🔧 故障排除

### 编译错误

**问题**: `nvcc: command not found`  
**解决**: 
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

**问题**: `No CUDA-capable device found`  
**解决**: 检查 GPU 驱动和 CUDA 安装

### 运行错误

**问题**: Nsight Compute 权限错误  
**解决**:
```bash
sudo sysctl -w kernel.perf_event_paranoid=0
# 或使用 sudo
sudo ncu ./program
```

**问题**: 性能异常低  
**解决**: 检查 GPU 是否被其他程序占用
```bash
nvidia-smi
# 如果有其他进程，先关闭
```

---

## 📖 推荐阅读顺序

### 对于初学者
1. 先阅读 Section 1（芯片布局）建立整体认知
2. 运行 `01_query_device_properties` 查看实际硬件
3. 阅读 Section 2（SM 结构）理解计算单元
4. 阅读 Section 5（硬件-软件映射）建立联系
5. 运行 `02_simple_kernel` 和 Nsight Compute
6. 阅读其他章节深入理解

### 对于有经验的开发者
1. 快速浏览 Section 1-3 复习基础
2. 重点阅读 Section 4（Hopper 新特性）
3. 深入学习 Section 6（Nsight Compute）
4. 运行代码示例验证理解

### 对于性能优化工程师
1. 直接跳到 Section 3（Memory Hierarchy）
2. 学习 Section 5（硬件-软件映射）
3. 精读 Section 6（Nsight Compute）
4. 使用自己的 kernel 进行实践

---

## 🎓 实践建议

### 动手实验

1. **实验 1: 查询不同 GPU**
   - 在不同的 GPU 上运行 `01_query_device_properties`
   - 对比 Volta、Ampere、Hopper 的规格差异

2. **实验 2: Block Size 对 Occupancy 的影响**
   - 修改 `02_simple_kernel` 的 Block Size
   - 观察 Occupancy 和性能变化
   - 理解资源限制

3. **实验 3: 内存访问模式**
   - 修改访问模式（连续 vs. 跨步）
   - 使用 Nsight Compute 分析带宽利用率
   - 理解合并访问的重要性

### 深入探索

1. **阅读官方文档**
   - CUDA C++ Programming Guide
   - Hopper Tuning Guide
   - Nsight Compute Documentation

2. **分析真实 Kernel**
   - 使用 Nsight Compute 分析你自己的 kernel
   - 识别性能瓶颈
   - 应用本章学到的优化技巧

3. **对比不同架构**
   - 研究 Volta、Ampere、Hopper 的差异
   - 理解架构演进的动机
   - 预测未来架构趋势

---

## 📝 笔记模板

建议在学习过程中记录以下内容：

```markdown
# 我的 GPU 规格
- GPU 型号: ___________
- SM 数量: ___________
- CUDA Cores: ___________
- 内存容量: ___________
- 内存带宽: ___________

# 关键概念
- GPC/TPC/SM 层次: ___________
- Warp 大小: ___________
- Bank 数量: ___________
- L2 Cache 大小: ___________

# 性能数据
- 向量加法带宽: ___________
- Occupancy: ___________
- 瓶颈类型: ___________

# 疑问和思考
- ___________
- ___________
```

---

## 🚀 下一步

完成本章后：

1. **巩固知识**: 完成实践练习
2. **深入学习**: 阅读参考资料
3. **继续前进**: 进入 Chapter 02（CUDA 与 CuTe 编程模型）

---

**祝学习愉快！** 🎉

如有问题，请参考：
- [README.md](README.md) - 完整章节指南
- [PROGRESS_SUMMARY.md](PROGRESS_SUMMARY.md) - 内容总结
- [code/README.md](code/README.md) - 代码详细说明

