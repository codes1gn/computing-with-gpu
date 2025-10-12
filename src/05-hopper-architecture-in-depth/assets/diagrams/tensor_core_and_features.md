# Tensor Core 和新特性架构图

## 图 5.7: 第 4 代 Tensor Core 数据流

```mermaid
graph TB
    subgraph Input["输入数据"]
        A["矩阵 A<br/>16×16 (FP8/FP16)"]
        B["矩阵 B<br/>16×16 (FP8/FP16)"]
        C["累加器 C<br/>16×16 (FP32)"]
    end
    
    subgraph TC["第 4 代 Tensor Core"]
        MMA["矩阵乘累加单元<br/>D = A × B + C"]
        FP8["FP8 支持<br/>E4M3 / E5M2"]
        TE["Transformer Engine<br/>动态范围管理"]
        SPARSE["2:4 稀疏加速"]
    end
    
    subgraph Output["输出数据"]
        D["矩阵 D<br/>16×16 (FP32)"]
    end
    
    A --> MMA
    B --> MMA
    C --> MMA
    MMA --> FP8
    FP8 --> TE
    TE --> SPARSE
    SPARSE --> D
    
    style Input fill:#e1f5ff
    style TC fill:#c8e6c9
    style Output fill:#fff9c4
    style FP8 fill:#c5e1a5
    style TE fill:#c5e1a5
    style SPARSE fill:#c5e1a5
```

## 图 5.8: Tensor Core 代际演进

```mermaid
timeline
    title Tensor Core 演进历史
    section 第 1 代 (Volta)
        2017 : FP16 支持
             : 4×4×4 矩阵
             : V100
    section 第 2 代 (Turing)
        2018 : INT8/INT4/INT1
             : 推理优化
             : T4, RTX 20
    section 第 3 代 (Ampere)
        2020 : TF32, BF16, FP64
             : 2:4 稀疏
             : A100
    section 第 4 代 (Hopper)
        2022 : FP8 支持
             : Transformer Engine
             : 更大矩阵
             : H100
```

## 图 5.9: FP8 数据类型格式

```mermaid
graph LR
    subgraph E4M3["E4M3 格式 (8 bits)"]
        S1["符号位<br/>1 bit"]
        E1["指数<br/>4 bits"]
        M1["尾数<br/>3 bits"]
        
        S1 --- E1 --- M1
    end
    
    subgraph E5M2["E5M2 格式 (8 bits)"]
        S2["符号位<br/>1 bit"]
        E2["指数<br/>5 bits"]
        M2["尾数<br/>2 bits"]
        
        S2 --- E2 --- M2
    end
    
    E4M3 -.->|"更高精度<br/>适合权重/激活"| Use1["训练/推理"]
    E5M2 -.->|"更大范围<br/>适合梯度"| Use2["训练"]
    
    style E4M3 fill:#c8e6c9
    style E5M2 fill:#bbdefb
    style S1 fill:#ffccbc
    style E1 fill:#fff9c4
    style M1 fill:#c5e1a5
    style S2 fill:#ffccbc
    style E2 fill:#fff9c4
    style M2 fill:#c5e1a5
```

## 图 5.10: Transformer Engine 工作流程

```mermaid
flowchart TD
    Start["输入数据<br/>(FP16/BF16)"]
    Check{"检查<br/>数值范围"}
    FP8_Path["转换为 FP8"]
    FP16_Path["保持 FP16"]
    TC_FP8["Tensor Core<br/>(FP8 模式)"]
    TC_FP16["Tensor Core<br/>(FP16 模式)"]
    Scale["动态缩放<br/>范围管理"]
    Output["输出<br/>(FP32)"]
    Convert["转换回<br/>FP16/BF16"]
    End["最终输出"]
    
    Start --> Check
    Check -->|"范围适合"| FP8_Path
    Check -->|"范围不适合"| FP16_Path
    FP8_Path --> Scale
    Scale --> TC_FP8
    FP16_Path --> TC_FP16
    TC_FP8 --> Output
    TC_FP16 --> Output
    Output --> Convert
    Convert --> End
    
    style Start fill:#e1f5ff
    style FP8_Path fill:#c8e6c9
    style FP16_Path fill:#fff9c4
    style TC_FP8 fill:#c5e1a5
    style Scale fill:#c5e1a5
    style End fill:#f8bbd0
```

## 图 5.11: TMA (Tensor Memory Accelerator) 架构

```mermaid
graph TB
    subgraph Global["全局内存 (HBM3)"]
        GM["张量数据<br/>1D-5D"]
    end
    
    subgraph TMA_Unit["TMA 单元"]
        TM["Tensor Map<br/>配置"]
        DMA["DMA 引擎"]
        BC["边界检查"]
        COMP["压缩/解压"]
    end
    
    subgraph Shared["共享内存"]
        SM["Shared Memory<br/>228 KB"]
    end
    
    subgraph Sync["同步机制"]
        BAR["Asynchronous<br/>Barrier"]
    end
    
    GM -->|"1. 配置 Tensor Map"| TM
    TM --> DMA
    DMA --> BC
    BC --> COMP
    COMP -->|"2. 异步传输"| SM
    SM -.->|"3. 通知完成"| BAR
    BAR -.->|"4. 唤醒线程"| Compute["计算单元"]
    
    style Global fill:#f8bbd0
    style TMA_Unit fill:#c8e6c9
    style Shared fill:#fff9c4
    style Sync fill:#bbdefb
    style TM fill:#c5e1a5
    style BAR fill:#c5e1a5
```

## 图 5.12: Thread Block Cluster 层次结构

```mermaid
graph TB
    subgraph Grid["Grid"]
        subgraph Cluster1["Cluster 0<br/>(最多 8 个 CTA)"]
            CTA0["CTA 0<br/>(Block)"]
            CTA1["CTA 1<br/>(Block)"]
            CTA2["CTA 2<br/>(Block)"]
            CTA3["CTA 3<br/>(Block)"]
            
            DSMEM["Distributed<br/>Shared Memory"]
            
            CTA0 <-.->|"可访问"| DSMEM
            CTA1 <-.->|"可访问"| DSMEM
            CTA2 <-.->|"可访问"| DSMEM
            CTA3 <-.->|"可访问"| DSMEM
        end
        
        subgraph Cluster2["Cluster 1<br/>(最多 8 个 CTA)"]
            CTA4["CTA 4"]
            CTA5["CTA 5"]
            CTA6["CTA 6"]
            CTA7["CTA 7"]
        end
    end
    
    subgraph CTA_Detail["CTA 内部"]
        Warp0["Warp 0<br/>(32 threads)"]
        Warp1["Warp 1<br/>(32 threads)"]
        WarpN["Warp N<br/>(32 threads)"]
        
        WG["Warp Group<br/>(128 threads)"]
        
        Warp0 -.-> WG
        Warp1 -.-> WG
        WarpN -.-> WG
    end
    
    Cluster1 -.->|"物理上相邻的 SM"| SM_Group["SM 0-7"]
    
    style Grid fill:#e1f5ff
    style Cluster1 fill:#c8e6c9
    style Cluster2 fill:#c8e6c9
    style DSMEM fill:#c5e1a5
    style CTA_Detail fill:#fff9c4
    style WG fill:#ffccbc
```

## 图 5.13: Distributed Shared Memory 访问模式

```mermaid
sequenceDiagram
    participant CTA0 as CTA 0
    participant DSMEM0 as DSMEM 0
    participant CTA1 as CTA 1
    participant DSMEM1 as DSMEM 1
    participant Barrier as Cluster Barrier
    
    CTA0->>DSMEM0: 1. 写入本地数据
    CTA1->>DSMEM1: 1. 写入本地数据
    
    CTA0->>Barrier: 2. 到达 Barrier
    CTA1->>Barrier: 2. 到达 Barrier
    
    Barrier-->>CTA0: 3. 同步完成
    Barrier-->>CTA1: 3. 同步完成
    
    CTA0->>DSMEM1: 4. 读取远程数据
    CTA1->>DSMEM0: 4. 读取远程数据
    
    CTA0->>CTA0: 5. 处理数据
    CTA1->>CTA1: 5. 处理数据
```

## 图 5.14: Asynchronous Barrier 工作流程

```mermaid
stateDiagram-v2
    [*] --> Initialized: init(barrier, count)
    Initialized --> Waiting: arrive()
    Waiting --> Waiting: 其他线程 arrive()
    Waiting --> Ready: 所有线程到达
    Ready --> Processing: wait() 返回
    Processing --> [*]: 继续执行
    
    note right of Waiting
        可以在等待期间
        执行其他工作
    end note
    
    note right of Ready
        硬件自动检测
        所有线程到达
    end note
```

## 图 5.15: Hopper 新特性总览

```mermaid
mindmap
  root((Hopper<br/>新特性))
    计算
      第 4 代 Tensor Core
        FP8 支持
        Transformer Engine
        更高吞吐量
      FP32 翻倍
      DPX 指令
    内存
      TMA
        多维张量传输
        异步操作
        硬件加速
      HBM3
        3.35 TB/s
        +93% 带宽
      L2 Cache 增大
        60 MB
      Inline Compression
    线程协作
      Thread Block Cluster
        新线程层次
        物理局部性
      Distributed Shared Memory
        跨 CTA 访问
        228 KB/SM
      Warp Group
        128 线程单位
    同步
      Asynchronous Barrier
        硬件加速
        Transaction-based
      与 TMA 协同
    互联
      NVLink 4.0
        900 GB/s
      PCIe Gen 5.0
        128 GB/s
```

---

**说明**：
- 所有图表基于 NVIDIA 官方文档和 Whitepaper
- 使用 Mermaid 语法，支持在 Markdown 渲染器中查看
- 颜色编码：绿色=新特性/改进，蓝色=标准功能，黄色=配置选项，粉色=外部接口

