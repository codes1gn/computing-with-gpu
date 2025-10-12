# Hopper 性能对比图表

## 图 5.16: Hopper vs Ampere 计算性能对比

```mermaid
%%{init: {'theme':'base'}}%%
graph LR
    subgraph H100["H100 (Hopper)"]
        H_FP8["FP8: 4000 TFLOPS"]
        H_FP16["FP16: 2000 TFLOPS"]
        H_TF32["TF32: 1000 TFLOPS"]
        H_FP32["FP32: 67 TFLOPS"]
        H_FP64["FP64: 34 TFLOPS"]
    end
    
    subgraph A100["A100 (Ampere)"]
        A_FP8["FP8: 不支持"]
        A_FP16["FP16: 624 TFLOPS"]
        A_TF32["TF32: 312 TFLOPS"]
        A_FP32["FP32: 19.5 TFLOPS"]
        A_FP64["FP64: 19.5 TFLOPS"]
    end
    
    H_FP8 -.->|"新增"| A_FP8
    H_FP16 -.->|"3.2x"| A_FP16
    H_TF32 -.->|"3.2x"| A_TF32
    H_FP32 -.->|"3.4x"| A_FP32
    H_FP64 -.->|"1.7x"| A_FP64
    
    style H100 fill:#c8e6c9
    style A100 fill:#ffccbc
    style H_FP8 fill:#c5e1a5
    style A_FP8 fill:#ef9a9a
```

## 图 5.17: 内存系统性能对比

```mermaid
%%{init: {'theme':'base', 'themeVariables': {'fontSize':'16px'}}}%%
graph TB
    subgraph Hopper["H100 内存系统"]
        H_HBM["HBM3<br/>3.35 TB/s<br/>80 GB"]
        H_L2["L2 Cache<br/>60 MB"]
        H_SMEM["Shared Memory<br/>228 KB/SM"]
        H_REG["Register File<br/>256 KB/SM"]
        
        H_HBM --> H_L2
        H_L2 --> H_SMEM
        H_SMEM --> H_REG
    end
    
    subgraph Ampere["A100 内存系统"]
        A_HBM["HBM2e<br/>1.935 TB/s<br/>80 GB"]
        A_L2["L2 Cache<br/>40 MB"]
        A_SMEM["Shared Memory<br/>164 KB/SM"]
        A_REG["Register File<br/>256 KB/SM"]
        
        A_HBM --> A_L2
        A_L2 --> A_SMEM
        A_SMEM --> A_REG
    end
    
    Hopper -.->|"带宽: +93%<br/>L2: +50%<br/>SMEM: +39%"| Ampere
    
    style Hopper fill:#c8e6c9
    style Ampere fill:#ffccbc
    style H_HBM fill:#c5e1a5
    style H_L2 fill:#c5e1a5
    style H_SMEM fill:#c5e1a5
```

## 图 5.18: 实际应用性能提升

```mermaid
%%{init: {'theme':'base'}}%%
xychart-beta
    title "H100 vs A100 实际应用性能提升"
    x-axis [GPT-3训练, BERT推理, ResNet-50, DLRM, GROMACS, WRF]
    y-axis "性能提升倍数" 0 --> 7
    bar [3.5, 5.0, 2.4, 2.5, 2.8, 3.0]
    line [3.5, 5.0, 2.4, 2.5, 2.8, 3.0]
```

## 图 5.19: 能效比对比

```mermaid
graph LR
    subgraph H100_Power["H100 能效比"]
        H_FP16_EFF["FP16: 2.86 TFLOPS/W<br/>(2000 TFLOPS / 700W)"]
        H_FP8_EFF["FP8: 5.71 TFLOPS/W<br/>(4000 TFLOPS / 700W)"]
    end
    
    subgraph A100_Power["A100 能效比"]
        A_FP16_EFF["FP16: 1.56 TFLOPS/W<br/>(624 TFLOPS / 400W)"]
    end
    
    H_FP16_EFF -.->|"1.83x"| A_FP16_EFF
    H_FP8_EFF -.->|"3.66x"| A_FP16_EFF
    
    style H100_Power fill:#c8e6c9
    style A100_Power fill:#ffccbc
    style H_FP8_EFF fill:#c5e1a5
```

## 图 5.20: SM 数量和 CUDA Core 对比

```mermaid
%%{init: {'theme':'base'}}%%
pie title H100 vs A100 SM 和 CUDA Core
    "H100 SM (132)" : 132
    "A100 SM (108)" : 108
```

```mermaid
%%{init: {'theme':'base'}}%%
pie title H100 vs A100 总 CUDA Core 数
    "H100 FP32 Core (16896)" : 16896
    "A100 FP32 Core (6912)" : 6912
```

## 图 5.21: 训练吞吐量对比 (GPT-3 175B)

```mermaid
sequenceDiagram
    participant Config as 配置
    participant H100 as H100 (8 GPUs)
    participant A100 as A100 (8 GPUs)
    
    Config->>H100: FP8 + Transformer Engine
    Config->>A100: FP16
    
    H100-->>Config: 240 samples/s
    A100-->>Config: 80 samples/s
    
    Note over H100,A100: H100 提升 3.0x
```

## 图 5.22: 推理延迟对比 (BERT-Large)

```mermaid
gantt
    title BERT-Large 推理延迟对比
    dateFormat X
    axisFormat %s
    
    section A100
    FP16 推理 :a1, 0, 10
    
    section H100
    FP8 推理 :h1, 0, 2.2
```

## 图 5.23: 内存带宽利用率

```mermaid
%%{init: {'theme':'base'}}%%
graph TB
    subgraph Bandwidth["内存带宽利用"]
        H100_BW["H100<br/>理论: 3.35 TB/s<br/>实际: ~3.0 TB/s<br/>利用率: 90%"]
        A100_BW["A100<br/>理论: 1.935 TB/s<br/>实际: ~1.7 TB/s<br/>利用率: 88%"]
        
        TMA["TMA 加速<br/>接近理论峰值"]
    end
    
    H100_BW -.-> TMA
    TMA -.->|"传统方法"| A100_BW
    
    style H100_BW fill:#c8e6c9
    style A100_BW fill:#ffccbc
    style TMA fill:#c5e1a5
```

## 图 5.24: Tensor Core 吞吐量演进

```mermaid
%%{init: {'theme':'base'}}%%
timeline
    title Tensor Core 性能演进 (FP16)
    section Volta V100
        2017 : 125 TFLOPS
    section Turing T4
        2018 : 65 TFLOPS (推理)
    section Ampere A100
        2020 : 312 TFLOPS (稀疏)
             : 624 TFLOPS (稀疏)
    section Hopper H100
        2022 : 1000 TFLOPS (FP16, 稀疏)
             : 2000 TFLOPS (FP16, 稀疏)
             : 4000 TFLOPS (FP8, 稀疏)
```

## 图 5.25: 多 GPU 扩展性 (NVLink)

```mermaid
graph TB
    subgraph H100_NVLink["H100 NVLink 4.0"]
        H_GPU0["GPU 0"]
        H_GPU1["GPU 1"]
        H_GPU2["GPU 2"]
        H_GPU3["GPU 3"]
        
        H_GPU0 <-->|"900 GB/s"| H_GPU1
        H_GPU1 <-->|"900 GB/s"| H_GPU2
        H_GPU2 <-->|"900 GB/s"| H_GPU3
        H_GPU3 <-->|"900 GB/s"| H_GPU0
    end
    
    subgraph A100_NVLink["A100 NVLink 3.0"]
        A_GPU0["GPU 0"]
        A_GPU1["GPU 1"]
        A_GPU2["GPU 2"]
        A_GPU3["GPU 3"]
        
        A_GPU0 <-->|"600 GB/s"| A_GPU1
        A_GPU1 <-->|"600 GB/s"| A_GPU2
        A_GPU2 <-->|"600 GB/s"| A_GPU3
        A_GPU3 <-->|"600 GB/s"| A_GPU0
    end
    
    H100_NVLink -.->|"带宽 +50%"| A100_NVLink
    
    style H100_NVLink fill:#c8e6c9
    style A100_NVLink fill:#ffccbc
```

## 图 5.26: TCO (总拥有成本) 对比

```mermaid
graph LR
    subgraph TCO["5年 TCO 对比 (归一化)"]
        H100_TCO["H100<br/>硬件: 1.5x<br/>功耗: 1.2x<br/>性能: 3.0x<br/>TCO: 0.6x"]
        A100_TCO["A100<br/>硬件: 1.0x<br/>功耗: 1.0x<br/>性能: 1.0x<br/>TCO: 1.0x"]
    end
    
    H100_TCO -.->|"TCO 降低 40%"| A100_TCO
    
    style H100_TCO fill:#c8e6c9
    style A100_TCO fill:#ffccbc
```

## 图 5.27: 不同工作负载的性能提升

```mermaid
%%{init: {'theme':'base'}}%%
quadrantChart
    title H100 vs A100 性能提升矩阵
    x-axis 计算密集 --> 内存密集
    y-axis 低提升 --> 高提升
    quadrant-1 高性能 + 内存密集
    quadrant-2 高性能 + 计算密集
    quadrant-3 中等性能 + 计算密集
    quadrant-4 中等性能 + 内存密集
    
    GPT-3训练: [0.3, 0.7]
    BERT推理: [0.4, 0.9]
    ResNet-50: [0.5, 0.5]
    DLRM: [0.7, 0.5]
    GROMACS: [0.4, 0.6]
    稀疏矩阵: [0.6, 0.8]
```

## 图 5.28: Hopper 架构优势总结

```mermaid
mindmap
  root((H100 vs A100<br/>性能优势))
    计算性能
      Tensor Core 3-6x
      FP32 3.4x
      FP64 1.7x
      FP8 新增
    内存性能
      HBM3 +93%
      L2 Cache +50%
      Shared Memory +39%
    能效比
      FP16 1.83x
      FP8 3.66x
      TCO -40%
    新特性
      TMA
      Thread Block Cluster
      Transformer Engine
      Inline Compression
    实际应用
      AI训练 2-4x
      AI推理 3-6x
      HPC 1.8-3x
```

---

**数据来源**：
- NVIDIA Hopper Architecture Whitepaper
- NVIDIA H100 Datasheet
- NVIDIA官方性能测试报告
- 第三方 Benchmark 结果

**说明**：
- 所有性能数据基于官方公布的数据
- 实际性能可能因具体应用和配置而异
- 性能提升倍数为相对于 A100 的提升
- 绿色表示 H100，橙色表示 A100

