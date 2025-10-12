# Hopper SM 内部结构图

本文档包含 Hopper SM 的架构图，使用 Mermaid 绘制。

## 图 5.1: Hopper SM 整体架构

```mermaid
graph TB
    subgraph SM["Hopper SM (Streaming Multiprocessor)"]
        subgraph PB0["Processing Block 0"]
            WS0["Warp Scheduler 0"]
            DU0["Dispatch Unit 0"]
            FP32_0["32× FP32 CUDA Core"]
            FP64_0["16× FP64 CUDA Core"]
            INT32_0["16× INT32 Core"]
            TC0["Tensor Core 0"]
            RF0["Register File<br/>64 KB"]
            
            WS0 --> DU0
            DU0 --> FP32_0
            DU0 --> FP64_0
            DU0 --> INT32_0
            DU0 --> TC0
            FP32_0 -.-> RF0
            FP64_0 -.-> RF0
            INT32_0 -.-> RF0
            TC0 -.-> RF0
        end
        
        subgraph PB1["Processing Block 1"]
            WS1["Warp Scheduler 1"]
            DU1["Dispatch Unit 1"]
            FP32_1["32× FP32 CUDA Core"]
            FP64_1["16× FP64 CUDA Core"]
            INT32_1["16× INT32 Core"]
            TC1["Tensor Core 1"]
            RF1["Register File<br/>64 KB"]
            
            WS1 --> DU1
            DU1 --> FP32_1
            DU1 --> FP64_1
            DU1 --> INT32_1
            DU1 --> TC1
        end
        
        subgraph PB2["Processing Block 2"]
            WS2["Warp Scheduler 2"]
            DU2["Dispatch Unit 2"]
            FP32_2["32× FP32 CUDA Core"]
            FP64_2["16× FP64 CUDA Core"]
            INT32_2["16× INT32 Core"]
            TC2["Tensor Core 2"]
            RF2["Register File<br/>64 KB"]
            
            WS2 --> DU2
            DU2 --> FP32_2
            DU2 --> FP64_2
            DU2 --> INT32_2
            DU2 --> TC2
        end
        
        subgraph PB3["Processing Block 3"]
            WS3["Warp Scheduler 3"]
            DU3["Dispatch Unit 3"]
            FP32_3["32× FP32 CUDA Core"]
            FP64_3["16× FP64 CUDA Core"]
            INT32_3["16× INT32 Core"]
            TC3["Tensor Core 3"]
            RF3["Register File<br/>64 KB"]
            
            WS3 --> DU3
            DU3 --> FP32_3
            DU3 --> FP64_3
            DU3 --> INT32_3
            DU3 --> TC3
        end
        
        SMEM["Shared Memory / L1 Cache<br/>228 KB (configurable)"]
        LSU["4× Load/Store Unit"]
        SFU["4× Special Function Unit"]
        TMA["4× TMA Unit"]
        TEX["Texture Unit"]
        
        PB0 -.-> SMEM
        PB1 -.-> SMEM
        PB2 -.-> SMEM
        PB3 -.-> SMEM
        
        SMEM <--> LSU
        LSU <--> L2["L2 Cache<br/>60 MB (shared)"]
        L2 <--> HBM["HBM3<br/>80 GB @ 3.35 TB/s"]
    end
    
    style SM fill:#e1f5ff
    style PB0 fill:#fff3e0
    style PB1 fill:#fff3e0
    style PB2 fill:#fff3e0
    style PB3 fill:#fff3e0
    style SMEM fill:#c8e6c9
    style L2 fill:#ffccbc
    style HBM fill:#f8bbd0
```

## 图 5.2: Hopper SM 资源配置

```mermaid
graph LR
    subgraph Resources["SM 资源配置"]
        A["CUDA Core<br/>128 FP32<br/>64 FP64<br/>64 INT32"]
        B["Tensor Core<br/>4× 第4代"]
        C["Warp Scheduler<br/>4×"]
        D["Register File<br/>256 KB<br/>65,536 × 32-bit"]
        E["Shared Memory<br/>228 KB max"]
        F["L1/Texture Cache<br/>256 KB total"]
        G["Load/Store Unit<br/>4×"]
        H["Special Function Unit<br/>4×"]
        I["TMA Unit<br/>4×"]
    end
    
    style A fill:#bbdefb
    style B fill:#c5e1a5
    style C fill:#ffccbc
    style D fill:#f8bbd0
    style E fill:#c8e6c9
    style F fill:#ffe0b2
    style G fill:#d1c4e9
    style H fill:#ffccbc
    style I fill:#b2dfdb
```

## 图 5.3: Hopper vs Ampere SM 对比

```mermaid
graph TB
    subgraph Hopper["Hopper H100 SM"]
        H_PB["4× Processing Block"]
        H_CUDA["128 FP32 Core"]
        H_TC["4× Tensor Core (Gen 4)"]
        H_SMEM["228 KB Shared Memory"]
        H_REG["256 KB Register File"]
        H_TMA["4× TMA Unit"]
        
        H_PB --> H_CUDA
        H_PB --> H_TC
        H_PB --> H_SMEM
        H_PB --> H_REG
        H_PB --> H_TMA
    end
    
    subgraph Ampere["Ampere A100 SM"]
        A_PB["4× Processing Block"]
        A_CUDA["64 FP32 Core"]
        A_TC["4× Tensor Core (Gen 3)"]
        A_SMEM["164 KB Shared Memory"]
        A_REG["256 KB Register File"]
        A_NO_TMA["No TMA"]
        
        A_PB --> A_CUDA
        A_PB --> A_TC
        A_PB --> A_SMEM
        A_PB --> A_REG
        A_PB --> A_NO_TMA
    end
    
    Hopper -.->|"FP32: 2x<br/>Tensor: 3x<br/>SMEM: +39%"| Ampere
    
    style Hopper fill:#e1f5ff
    style Ampere fill:#fff3e0
    style H_CUDA fill:#c5e1a5
    style A_CUDA fill:#ffccbc
    style H_TC fill:#c5e1a5
    style A_TC fill:#ffccbc
    style H_TMA fill:#c5e1a5
    style A_NO_TMA fill:#ffccbc
```

## 图 5.4: Shared Memory 配置选项

```mermaid
graph LR
    subgraph Config["Shared Memory 配置 (总计 256 KB)"]
        C1["0 KB SMEM<br/>256 KB L1"]
        C2["8 KB SMEM<br/>248 KB L1"]
        C3["16 KB SMEM<br/>240 KB L1"]
        C4["32 KB SMEM<br/>224 KB L1"]
        C5["64 KB SMEM<br/>192 KB L1"]
        C6["100 KB SMEM<br/>156 KB L1"]
        C7["132 KB SMEM<br/>124 KB L1"]
        C8["164 KB SMEM<br/>92 KB L1"]
        C9["228 KB SMEM<br/>28 KB L1"]
    end
    
    C1 -.->|"增加 SMEM"| C9
    
    style C1 fill:#ffccbc
    style C5 fill:#fff9c4
    style C9 fill:#c8e6c9
```

## 图 5.5: Warp Scheduler 工作流程

```mermaid
sequenceDiagram
    participant WS as Warp Scheduler
    participant WP as Warp Pool
    participant DU as Dispatch Unit
    participant EU as Execution Units
    
    WS->>WP: 1. 选择就绪的 Warp
    WP-->>WS: 返回 Warp ID
    WS->>WS: 2. 检查资源可用性
    WS->>DU: 3. 发射指令
    DU->>EU: 4. 分发到执行单元
    EU->>EU: 5. 执行指令
    EU-->>WS: 6. 完成通知
    WS->>WP: 7. 更新 Warp 状态
```

## 图 5.6: 内存层次结构

```mermaid
graph TB
    Thread["Thread<br/>(寄存器)"]
    Warp["Warp<br/>(32 线程)"]
    Block["Block<br/>(Shared Memory)"]
    SM["SM<br/>(L1 Cache)"]
    GPU["GPU<br/>(L2 Cache)"]
    System["System<br/>(HBM3)"]
    
    Thread --> Warp
    Warp --> Block
    Block --> SM
    SM --> GPU
    GPU --> System
    
    Thread -.->|"Register File<br/>256 KB/SM<br/>~1 cycle"| Thread
    Block -.->|"Shared Memory<br/>228 KB/SM<br/>~20 cycles"| Block
    SM -.->|"L1 Cache<br/>256 KB/SM<br/>~30 cycles"| SM
    GPU -.->|"L2 Cache<br/>60 MB<br/>~200 cycles"| GPU
    System -.->|"HBM3<br/>80 GB<br/>~400 cycles"| System
    
    style Thread fill:#c8e6c9
    style Block fill:#fff9c4
    style SM fill:#ffccbc
    style GPU fill:#f8bbd0
    style System fill:#d1c4e9
```

---

**说明**：
- 这些图表使用 Mermaid 语法绘制，可以在支持 Mermaid 的 Markdown 渲染器中查看
- 图表基于 NVIDIA Hopper Architecture Whitepaper 和 Tuning Guide
- 颜色编码：绿色表示改进/新增，橙色表示标准配置，红色表示限制

