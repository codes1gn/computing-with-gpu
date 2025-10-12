# Chapter 09 图表集合

本文件包含第9章所有的图表和表格。

---

## 图 9.1：CuTe 核心抽象关系图

```mermaid
graph TB
    subgraph "CuTe Core Abstractions"
        Coord[Coord<br/>坐标<br/>表示多维空间中的位置]
        Shape[Shape<br/>形状<br/>定义每个维度的大小]
        Stride[Stride<br/>步长<br/>定义内存中的跨度]
        Layout[Layout<br/>布局<br/>Shape + Stride]
        Tensor[Tensor<br/>张量<br/>Pointer + Layout]
    end
    
    Coord -->|配合使用| Shape
    Shape -->|组合| Layout
    Stride -->|组合| Layout
    Layout -->|组合| Tensor
    Coord -->|索引| Tensor
    
    style Coord fill:#e1f5ff
    style Shape fill:#e1f5ff
    style Stride fill:#fff4e1
    style Layout fill:#ffe1f5
    style Tensor fill:#e1ffe1
```

**说明**：
- **Coord（坐标）**：表示多维空间中的一个点，可以是编译期常量或运行时变量
- **Shape（形状）**：定义数据的维度和每个维度的大小
- **Stride（步长）**：定义在内存中移动到下一个元素需要跨越的距离
- **Layout（布局）**：Shape 和 Stride 的组合，定义从逻辑坐标到物理地址的映射
- **Tensor（张量）**：数据指针和 Layout 的组合，提供类型安全的多维数组访问

---

## 图 9.2：Coord 的层次结构

```mermaid
graph TD
    subgraph "一维 Coord"
        C1D["make_coord(5)<br/>或 _5{}<br/>类型: Int&lt;5&gt; 或 int"]
    end
    
    subgraph "二维 Coord"
        C2D["make_coord(3, 7)<br/>类型: tuple&lt;int, int&gt;"]
        C2D_S["make_coord(_3{}, _7{})<br/>类型: tuple&lt;Int&lt;3&gt;, Int&lt;7&gt;&gt;"]
    end
    
    subgraph "嵌套 Coord"
        C_OUTER["外层 Coord"]
        C_INNER1["内层 Coord 1<br/>make_coord(2, 3)"]
        C_INNER2["内层 Coord 2<br/>make_coord(5, 7)"]
        C_NESTED["make_coord(<br/>  make_coord(2, 3),<br/>  make_coord(5, 7)<br/>)"]
        
        C_OUTER --> C_INNER1
        C_OUTER --> C_INNER2
        C_INNER1 --> C_NESTED
        C_INNER2 --> C_NESTED
    end
    
    subgraph "应用场景"
        APP1["分块矩阵<br/>((block_row, block_col),<br/> (elem_row, elem_col))"]
        APP2["层次化索引<br/>((grid_x, grid_y),<br/> (thread_x, thread_y))"]
    end
    
    C_NESTED -.->|用于| APP1
    C_NESTED -.->|用于| APP2
    
    style C1D fill:#e1f5ff
    style C2D fill:#e1f5ff
    style C2D_S fill:#e1ffe1
    style C_NESTED fill:#ffe1f5
    style APP1 fill:#fff4e1
    style APP2 fill:#fff4e1
```

**说明**：
- **一维 Coord**：最简单的形式，表示单一索引
- **二维 Coord**：表示平面上的点，可以是运行时或编译期
- **嵌套 Coord**：支持任意层次的嵌套，用于表达复杂的索引模式
- **应用场景**：分块矩阵、层次化线程索引等

---

## 图 9.3：Shape 的层次结构

```mermaid
graph TD
    subgraph "一维 Shape"
        S1D["make_shape(_32{})<br/>大小: 32"]
    end
    
    subgraph "二维 Shape"
        S2D["make_shape(_16{}, _32{})<br/>大小: 16 × 32 = 512"]
    end
    
    subgraph "三维 Shape"
        S3D["make_shape(_2{}, _3{}, _4{})<br/>大小: 2 × 3 × 4 = 24"]
    end
    
    subgraph "嵌套 Shape"
        S_GRID["Grid Shape<br/>make_shape(_4{}, _4{})"]
        S_TILE["Tile Shape<br/>make_shape(_16{}, _16{})"]
        S_NESTED["Nested Shape<br/>make_shape(<br/>  make_shape(_4{}, _4{}),<br/>  make_shape(_16{}, _16{})<br/>)<br/>总大小: (4×4) × (16×16) = 4096"]
        
        S_GRID --> S_NESTED
        S_TILE --> S_NESTED
    end
    
    subgraph "操作"
        OP1["size(): 计算总元素数"]
        OP2["rank(): 获取维度数"]
        OP3["get&lt;N&gt;(): 访问第N维"]
        OP4["flatten(): 展平嵌套"]
    end
    
    S_NESTED -.->|支持| OP1
    S_NESTED -.->|支持| OP2
    S_NESTED -.->|支持| OP3
    S_NESTED -.->|支持| OP4
    
    style S1D fill:#e1f5ff
    style S2D fill:#e1f5ff
    style S3D fill:#e1f5ff
    style S_NESTED fill:#ffe1f5
    style OP1 fill:#e1ffe1
    style OP2 fill:#e1ffe1
    style OP3 fill:#e1ffe1
    style OP4 fill:#e1ffe1
```

**说明**：
- **一维 Shape**：定义一维数组的大小
- **二维 Shape**：定义矩阵的行数和列数
- **三维 Shape**：定义三维张量的维度
- **嵌套 Shape**：表达层次化的数据结构，如分块矩阵
- **操作**：Shape 支持的核心操作

---

## 图 9.4：Coord 和 Shape 的协同工作流程

```mermaid
flowchart TD
    Start([开始]) --> DefineShape[定义 Shape<br/>描述数据边界]
    DefineShape --> DefineStride[定义 Stride<br/>描述内存布局]
    DefineStride --> CreateLayout[创建 Layout<br/>Layout = Shape + Stride]
    CreateLayout --> CreateTensor[创建 Tensor<br/>Tensor = Pointer + Layout]
    
    CreateTensor --> ComputeCoord[计算 Coord<br/>基于线程索引]
    ComputeCoord --> CheckBounds{Coord 在<br/>Shape 内?}
    
    CheckBounds -->|否| OutOfBounds[越界处理]
    CheckBounds -->|是| ComputeIndex[使用 Layout<br/>计算线性索引]
    
    ComputeIndex --> AccessMemory[访问内存<br/>Tensor coord]
    AccessMemory --> End([结束])
    OutOfBounds --> End
    
    style DefineShape fill:#e1f5ff
    style DefineStride fill:#fff4e1
    style CreateLayout fill:#ffe1f5
    style CreateTensor fill:#e1ffe1
    style ComputeCoord fill:#e1f5ff
    style CheckBounds fill:#ffcccc
    style ComputeIndex fill:#ffe1f5
    style AccessMemory fill:#e1ffe1
```

**说明**：
1. **定义 Shape**：确定数据的维度和大小
2. **定义 Stride**：确定内存布局（行主序、列主序等）
3. **创建 Layout**：组合 Shape 和 Stride
4. **创建 Tensor**：将 Layout 与数据指针关联
5. **计算 Coord**：基于线程索引或其他逻辑
6. **边界检查**：确保 Coord 在 Shape 定义的范围内
7. **计算索引**：使用 Layout 将 Coord 转换为线性索引
8. **访问内存**：通过 Tensor 安全地访问数据

---

## 表 9.1：Coord 操作完整列表

| 操作 | 函数签名 | 功能描述 | 示例 |
|------|---------|---------|------|
| **创建** | `make_coord(args...)` | 创建 Coord | `make_coord(3, 5)` |
| **编译期常量** | `_N{}` | 创建编译期整数 | `_16{}` |
| **访问元素** | `get<N>(coord)` | 获取第 N 个元素 | `get<0>(coord)` |
| **获取秩** | `rank(coord)` | 获取维度数 | `rank(coord) == 2` |
| **加法** | `coord1 + coord2` | 逐元素加法 | `(1,2) + (3,4) = (4,6)` |
| **减法** | `coord1 - coord2` | 逐元素减法 | `(5,7) - (2,3) = (3,4)` |
| **乘法** | `coord1 * coord2` | 逐元素乘法 | `(2,3) * (4,5) = (8,15)` |
| **标量乘法** | `coord * scalar` | 标量乘法 | `(2,3) * 2 = (4,6)` |
| **比较** | `coord1 < coord2` | 逐元素比较 | `(1,2) < (3,4) = (true,true)` |
| **相等** | `coord1 == coord2` | 逐元素相等 | `(1,2) == (1,2) = (true,true)` |
| **追加** | `append(coord, val)` | 追加元素 | `append((1,2), 3) = (1,2,3)` |
| **前置** | `prepend(val, coord)` | 前置元素 | `prepend(0, (1,2)) = (0,1,2)` |
| **连接** | `cat(coord1, coord2)` | 连接两个 Coord | `cat((1,2), (3,4)) = (1,2,3,4)` |
| **取前N个** | `take<N>(coord)` | 取前 N 个元素 | `take<2>((1,2,3)) = (1,2)` |
| **丢弃前N个** | `drop<N>(coord)` | 丢弃前 N 个元素 | `drop<1>((1,2,3)) = (2,3)` |
| **替换** | `replace<N>(coord, val)` | 替换第 N 个元素 | `replace<1>((1,2,3), 5) = (1,5,3)` |
| **展平** | `flatten(coord)` | 展平嵌套 Coord | `flatten(((1,2),3)) = (1,2,3)` |

**编译期 vs 运行时**：
- 使用 `_N{}` 创建的 Coord 是编译期常量，类型为 `Int<N>`
- 使用普通整数创建的 Coord 是运行时变量，类型为 `int`
- 编译期常量允许编译器进行更多优化

---

## 表 9.2：Shape 操作完整列表

| 操作 | 函数签名 | 功能描述 | 示例 |
|------|---------|---------|------|
| **创建** | `make_shape(args...)` | 创建 Shape | `make_shape(_16{}, _32{})` |
| **直接使用** | `_N{}` | 一维 Shape | `_32{}` |
| **访问维度** | `get<N>(shape)` | 获取第 N 维大小 | `get<0>(shape)` |
| **总大小** | `size(shape)` | 计算总元素数 | `size(make_shape(_4{},_8{})) = 32` |
| **获取秩** | `rank(shape)` | 获取维度数 | `rank(shape) == 2` |
| **互补大小** | `cosize<N>(shape)` | 除第 N 维外的乘积 | `cosize<0>(make_shape(_2{},_3{},_4{})) = 12` |
| **获取子形状** | `shape<N>(shape)` | 获取第 N 维的形状 | `shape<0>(nested_shape)` |
| **比较** | `shape1 == shape2` | 形状相等比较 | `(16,32) == (16,32) = true` |
| **逐元素比较** | `shape1 < shape2` | 逐元素比较 | `(16,32) < (32,64) = (true,true)` |
| **追加** | `append(shape, val)` | 追加维度 | `append((16,32), 8) = (16,32,8)` |
| **前置** | `prepend(val, shape)` | 前置维度 | `prepend(4, (16,32)) = (4,16,32)` |
| **连接** | `cat(shape1, shape2)` | 连接两个 Shape | `cat((16,32), (8,4)) = (16,32,8,4)` |
| **取前N维** | `take<N>(shape)` | 取前 N 维 | `take<2>((2,3,4)) = (2,3)` |
| **丢弃前N维** | `drop<N>(shape)` | 丢弃前 N 维 | `drop<1>((2,3,4)) = (3,4)` |
| **替换** | `replace<N>(shape, val)` | 替换第 N 维 | `replace<1>((16,32,8), 64) = (16,64,8)` |
| **展平** | `flatten(shape)` | 展平嵌套 Shape | `flatten(((_4{},_4{}),(_16{},_16{}))) = (_4{},_4{},_16{},_16{})` |

**静态 vs 动态**：
- **静态 Shape**：所有维度在编译期已知，使用 `_N{}` 语法
  - 优势：编译期计算、更好的优化、类型检查
  - 示例：`make_shape(_16{}, _32{})`
- **动态 Shape**：维度在运行时确定，使用普通整数
  - 优势：灵活性、支持运行时变化的大小
  - 示例：`make_shape(m, n)` 其中 `m, n` 是变量
- **混合 Shape**：部分维度静态，部分动态
  - 示例：`make_shape(_16{}, n)` - 第一维编译期，第二维运行时

---

## 图表使用说明

### 如何在文档中引用图表

在正文中引用图表时，使用以下格式：

```markdown
如图 9.1 所示，CuTe 的核心抽象包括五个主要组件...

表 9.1 列出了 Coord 的所有操作...
```

### Mermaid 图表渲染

本文档中的 Mermaid 图表可以通过以下方式渲染：
1. 在支持 Mermaid 的 Markdown 编辑器中查看（如 VS Code + Mermaid 插件）
2. 使用在线 Mermaid 编辑器：https://mermaid.live/
3. 在支持 Mermaid 的文档系统中（如 GitHub、GitLab）

### 图表更新

如需更新图表，请：
1. 修改本文件中的 Mermaid 代码或表格
2. 确保图表编号和标题与正文引用一致
3. 更新图表说明以反映最新内容

