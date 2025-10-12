# Chapter 08 图表集合

本文档包含 Chapter 08 的所有 Mermaid 图表定义。

---

## 图 8.1: 阻塞式 vs 非阻塞式同步时序图

```mermaid
sequenceDiagram
    participant T1 as Thread 1
    participant T2 as Thread 2
    participant T3 as Thread 3
    participant B as Barrier
    
    Note over T1,T3: 阻塞式同步 (__syncthreads)
    T1->>T1: Phase 1: Work
    T2->>T2: Phase 1: Work
    T3->>T3: Phase 1: Work
    T1->>B: Arrive & Block
    T2->>B: Arrive & Block
    T3->>B: Arrive & Block
    B-->>T1: All arrived, resume
    B-->>T2: All arrived, resume
    B-->>T3: All arrived, resume
    T1->>T1: Phase 2: Work
    T2->>T2: Phase 2: Work
    T3->>T3: Phase 2: Work
    
    Note over T1,T3: 非阻塞式同步 (Async Barrier)
    T1->>T1: Phase 1: Work
    T2->>T2: Phase 1: Work
    T3->>T3: Phase 1: Work
    T1->>B: Arrive (non-blocking)
    T2->>B: Arrive (non-blocking)
    T3->>B: Arrive (non-blocking)
    T1->>T1: Independent Work
    T2->>T2: Independent Work
    T3->>T3: Independent Work
    T1->>B: Wait
    T2->>B: Wait
    T3->>B: Wait
    B-->>T1: Phase complete
    B-->>T2: Phase complete
    B-->>T3: Phase complete
    T1->>T1: Phase 2: Work
    T2->>T2: Phase 2: Work
    T3->>T3: Phase 2: Work
```

---

## 图 8.2: Asynchronous Barrier 生命周期状态图

```mermaid
stateDiagram-v2
    [*] --> Uninitialized
    Uninitialized --> Phase0: init(expected_count)
    
    state "Phase N" as PhaseN {
        [*] --> Waiting: count = expected_count
        Waiting --> Counting: arrive()
        Counting --> Counting: arrive() (count > 1)
        Counting --> Complete: arrive() (count = 0)
        Complete --> [*]
    }
    
    Phase0 --> PhaseN: Phase 0 complete
    PhaseN --> PhaseN: Auto reset to Phase N+1
    
    note right of PhaseN
        Each Phase:
        1. Threads arrive()
        2. Count decrements
        3. When count = 0, Phase completes
        4. Auto reset to next Phase
    end note
```

---

## 图 8.3: Arrive-Wait 分离时序图

```mermaid
gantt
    title Arrive-Wait 分离：隐藏延迟
    dateFormat X
    axisFormat %L
    
    section Thread 1
    Load Data to Shared    :a1, 0, 400
    Arrive (non-blocking)  :milestone, a2, 400
    Independent Compute    :a3, 400, 200
    Wait                   :a4, 600, 50
    Use Shared Data        :a5, 650, 100
    
    section Thread 2
    Load Data to Shared    :b1, 0, 450
    Arrive (non-blocking)  :milestone, b2, 450
    Independent Compute    :b3, 450, 200
    Wait                   :b4, 650, 0
    Use Shared Data        :b5, 650, 100
    
    section Barrier
    Phase Active           :c1, 0, 650
    Phase Complete         :milestone, c2, 650
```

---

## 图 8.4: 双缓冲流水线流程图

```mermaid
flowchart TD
    Start([开始]) --> Init[初始化 Barrier 和双缓冲]
    Init --> Preload[预加载 Buffer 0]
    Preload --> Loop{更多 tiles?}
    
    Loop -->|是| LoadNext[异步加载 Buffer i%2]
    LoadNext --> Arrive[Arrive: 非阻塞]
    Arrive --> Wait[Wait: 等待前一个 Buffer]
    Wait --> Compute[计算前一个 Buffer]
    Compute --> Store[存储结果]
    Store --> UpdateToken[更新 Token]
    UpdateToken --> Loop
    
    Loop -->|否| ProcessLast[处理最后一个 Buffer]
    ProcessLast --> End([结束])
    
    style LoadNext fill:#90EE90
    style Compute fill:#FFB6C1
    style Wait fill:#FFD700
```

---

## 图 8.5: Warp Specialization 架构图

```mermaid
graph TB
    subgraph "Thread Block (256 threads)"
        subgraph "Producer Warp (Warp 0)"
            P1[Thread 0-31]
            P1 --> Load[Load Data from Global Memory]
            Load --> Buffer[Write to Shared Buffer]
        end
        
        subgraph "Consumer Warps (Warp 1-7)"
            C1[Warp 1: Thread 32-63]
            C2[Warp 2: Thread 64-95]
            C3[Warp 3: Thread 96-127]
            C4[Warp 4: Thread 128-159]
            C5[Warp 5: Thread 160-191]
            C6[Warp 6: Thread 192-223]
            C7[Warp 7: Thread 224-255]
            
            C1 --> Compute1[Compute]
            C2 --> Compute2[Compute]
            C3 --> Compute3[Compute]
            C4 --> Compute4[Compute]
            C5 --> Compute5[Compute]
            C6 --> Compute6[Compute]
            C7 --> Compute7[Compute]
        end
        
        Buffer --> Ready[Ready Barrier]
        Ready --> C1
        Ready --> C2
        Ready --> C3
        Ready --> C4
        Ready --> C5
        Ready --> C6
        Ready --> C7
        
        Compute1 --> Filled[Filled Barrier]
        Compute2 --> Filled
        Compute3 --> Filled
        Compute4 --> Filled
        Compute5 --> Filled
        Compute6 --> Filled
        Compute7 --> Filled
        Filled --> P1
    end
    
    style P1 fill:#90EE90
    style C1 fill:#FFB6C1
    style C2 fill:#FFB6C1
    style C3 fill:#FFB6C1
    style C4 fill:#FFB6C1
    style C5 fill:#FFB6C1
    style C6 fill:#FFB6C1
    style C7 fill:#FFB6C1
```

---

## 图 8.6: 多阶段流水线时序图

```mermaid
gantt
    title 3-Stage Pipeline: Load-Compute-Store
    dateFormat X
    axisFormat %L
    
    section Tile 0
    Load T0    :l0, 0, 100
    Compute T0 :c0, 100, 100
    Store T0   :s0, 200, 100
    
    section Tile 1
    Load T1    :l1, 100, 100
    Compute T1 :c1, 200, 100
    Store T1   :s1, 300, 100
    
    section Tile 2
    Load T2    :l2, 200, 100
    Compute T2 :c2, 300, 100
    Store T2   :s2, 400, 100
    
    section Tile 3
    Load T3    :l3, 300, 100
    Compute T3 :c3, 400, 100
    Store T3   :s3, 500, 100
```

---

## 图 8.7: Barrier 硬件架构图

```mermaid
graph TB
    subgraph "SM (Streaming Multiprocessor)"
        subgraph "Barrier Hardware Unit"
            Regs[Barrier Registers<br/>- Expected Count<br/>- Current Count<br/>- Phase<br/>- State]
            Counter[Atomic Counter]
            PhaseMgr[Phase Manager]
            Queue[Wait Queue]
        end
        
        subgraph "Warps"
            W1[Warp 1]
            W2[Warp 2]
            W3[Warp 3]
            W4[Warp 4]
        end
        
        W1 -->|arrive()| Counter
        W2 -->|arrive()| Counter
        W3 -->|arrive()| Counter
        W4 -->|arrive()| Counter
        
        Counter -->|count = 0| PhaseMgr
        PhaseMgr -->|Phase complete| Queue
        
        Queue -->|wake up| W1
        Queue -->|wake up| W2
        Queue -->|wake up| W3
        Queue -->|wake up| W4
        
        W1 -->|wait()| Queue
        W2 -->|wait()| Queue
        W3 -->|wait()| Queue
        W4 -->|wait()| Queue
    end
    
    subgraph "Shared Memory"
        BarObj[Barrier Object<br/>cuda::barrier]
    end
    
    BarObj -.->|maps to| Regs
    
    style Regs fill:#90EE90
    style Counter fill:#FFD700
    style PhaseMgr fill:#87CEEB
    style Queue fill:#FFB6C1
```

---

## 表 8.1: Barrier 操作性能开销

| 操作 | Ampere (软件) | Hopper (硬件) | 提升 |
|------|--------------|--------------|------|
| `init()` | ~15 cycles | ~10 cycles | 1.5× |
| `arrive()` | ~20 cycles | ~5 cycles | 4× |
| `wait()` (fast path) | ~10 cycles | ~2 cycles | 5× |
| `wait()` (slow path) | ~30 cycles + wait | ~10 cycles + wait | 3× |
| `arrive_and_wait()` | ~50 cycles | ~15 cycles | 3.3× |
| `arrive_and_drop()` | ~25 cycles | ~8 cycles | 3.1× |

---

## 表 8.2: 流水线深度性能对比

| 流水线深度 | 延迟 (cycles) | 吞吐量 (ops/cycle) | 内存占用 (KB) | 适用场景 |
|-----------|--------------|-------------------|--------------|---------|
| 1-stage (无流水线) | 700 | 0.0014 | 1 | 内存受限 |
| 2-stage | 500 | 0.0020 | 2 | Load ≈ Compute |
| 3-stage | 400 | 0.0025 | 3 | Load ≈ Compute ≈ Store |
| 4-stage | 400 | 0.0025 | 4 | 高延迟操作 |
| 5-stage | 400 | 0.0025 | 5 | 极端优化 |

**说明**：
- 延迟：单个操作的完成时间
- 吞吐量：稳态下的处理速率
- 内存占用：共享内存使用量
- 适用场景：推荐的使用场景

---

## 使用说明

### 在 Markdown 中渲染

这些 Mermaid 图表可以在支持 Mermaid 的 Markdown 渲染器中直接显示，例如：
- GitHub
- GitLab
- VS Code (with Mermaid extension)
- Typora
- Obsidian

### 导出为图片

使用 Mermaid CLI 导出为 PNG/SVG：

```bash
# 安装 Mermaid CLI
npm install -g @mermaid-js/mermaid-cli

# 导出图表
mmdc -i diagrams.md -o output.png
```

### 在线编辑

使用 Mermaid Live Editor 编辑和预览：
https://mermaid.live/

---

**最后更新**: 2025-01-15

