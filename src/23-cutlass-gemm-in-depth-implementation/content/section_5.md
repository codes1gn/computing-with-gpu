# 5. Fused GEMM 实现

Fused GEMM 是指将 GEMM 与其他操作融合到单个 kernel 中，从而减少内存访问、提升性能。在深度学习中，Fused GEMM 是一种常见且重要的优化技术。本节将详细讲解如何实现高性能的 Fused GEMM。

## 5.1 Fused GEMM 的概念

### 什么是 Fused GEMM

在深度学习的前向传播和反向传播中，GEMM 操作通常不是孤立存在的，而是与其他操作组合在一起。例如：

**全连接层的前向传播**：
```python
# 未融合的实现
Y = matmul(X, W)      # GEMM
Y = Y + bias          # Bias addition
Y = relu(Y)           # Activation
```

如果将这三个操作分别实现为三个 kernel，需要：
- 3 次 kernel 启动
- 2 次额外的全局内存读写（Y 需要写回再读取）

**融合的实现**：
```python
# 融合的实现
Y = fused_gemm_bias_relu(X, W, bias)  # Single kernel
```

融合后只需要：
- 1 次 kernel 启动
- 0 次额外的全局内存读写（中间结果保存在 Register 中）

### Fused GEMM 的优势

**1. 减少内存访问**：

这是 Fused GEMM 最主要的优势。考虑一个 4096×4096 的矩阵：
- 未融合：需要写回 4096×4096×2 bytes = 32 MB，然后再读取 32 MB
- 融合：中间结果保存在 Register 中，无需访问全局内存

对于 H100（3.35 TB/s 带宽），节省 64 MB 的内存访问相当于节省约 19 微秒。

**2. 减少 kernel 启动开销**：

每次 kernel 启动都有固定的开销（约 5-10 微秒）。融合多个操作可以减少启动次数。

**3. 更好的数据局部性**：

数据在 Register 中直接处理，访问延迟极低（1-2 个时钟周期），而全局内存访问需要 300-400 个时钟周期。

**4. 简化编程模型**：

从用户角度看，一个融合的 kernel 比多个独立的 kernel 更易用。

### Fused GEMM 的应用场景

**1. Transformer 中的 Attention**：
```
Q = X @ W_Q + bias_Q
K = X @ W_K + bias_K
V = X @ W_V + bias_V
Attention = softmax(Q @ K^T / sqrt(d)) @ V
```

可以融合为：
```
Q, K, V = fused_qkv_projection(X, W_Q, W_K, W_V, bias_Q, bias_K, bias_V)
```

**2. ResNet 中的残差块**：
```
Y = conv(X)
Y = batch_norm(Y)
Y = relu(Y + residual)
```

可以融合为：
```
Y = fused_conv_bn_relu_residual(X, W, bn_params, residual)
```

**3. BERT 中的 FFN**：
```
Y = X @ W1 + bias1
Y = gelu(Y)
Y = Y @ W2 + bias2
```

可以融合为：
```
Y = fused_ffn(X, W1, W2, bias1, bias2)
```

## 5.2 Fused GEMM 的实现

让我们实现一个完整的 Fused GEMM，支持 GEMM + Bias + Activation + Residual。

### 接口设计

```cpp
// Fused GEMM operation: D = activation(alpha * A @ B + beta * C + bias) + residual
template<
    typename ElementA,
    typename ElementB,
    typename ElementC,
    typename ElementD,
    typename ElementBias,
    typename ElementResidual,
    typename ActivationOp
>
void fused_gemm(
    ElementA const* A,              // [M, K]
    ElementB const* B,              // [K, N]
    ElementC const* C,              // [M, N] (optional, if beta != 0)
    ElementD* D,                    // [M, N] (output)
    ElementBias const* bias,        // [N] (optional)
    ElementResidual const* residual, // [M, N] (optional)
    int M, int N, int K,
    float alpha = 1.0f,
    float beta = 0.0f,
    ActivationOp activation = ActivationOp::None)
{
    // Implementation
}
```

### Kernel 实现

```cpp
template<
    typename Config,
    typename ActivationOp
>
__global__ void fused_gemm_kernel(
    typename Config::ElementA const* __restrict__ A,
    typename Config::ElementB const* __restrict__ B,
    typename Config::ElementC const* __restrict__ C,
    typename Config::ElementD* __restrict__ D,
    typename Config::ElementBias const* __restrict__ bias,
    typename Config::ElementResidual const* __restrict__ residual,
    int M, int N, int K,
    float alpha, float beta,
    TmaDescriptor tma_desc_A,
    TmaDescriptor tma_desc_B)
{
    using ElementA = typename Config::ElementA;
    using ElementB = typename Config::ElementB;
    using ElementC = typename Config::ElementC;
    using ElementD = typename Config::ElementD;
    
    constexpr int BLOCK_M = Config::BLOCK_M;
    constexpr int BLOCK_N = Config::BLOCK_N;
    constexpr int BLOCK_K = Config::BLOCK_K;
    constexpr int STAGES = Config::STAGES;
    
    // Shared memory for multi-stage pipeline
    __shared__ ElementA smem_A[STAGES][BLOCK_M][BLOCK_K];
    __shared__ ElementB smem_B[STAGES][BLOCK_K][BLOCK_N];
    __shared__ cuda::barrier<cuda::thread_scope_block> barriers[STAGES];
    
    // Shared memory for bias (if needed)
    __shared__ float smem_bias[BLOCK_N];
    
    // Thread and warp indices
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    bool is_producer = (warp_id == 0);
    
    // Block indices
    int block_m = blockIdx.y;
    int block_n = blockIdx.x;
    
    // Load bias to shared memory
    if (bias != nullptr && threadIdx.x < BLOCK_N) {
        int col = block_n * BLOCK_N + threadIdx.x;
        if (col < N) {
            smem_bias[threadIdx.x] = static_cast<float>(bias[col]);
        }
    }
    __syncthreads();
    
    // Accumulator
    float accum[8][8] = {0.0f};
    
    // ===== Mainloop: GEMM computation =====
    if (is_producer) {
        // Producer warp: load data using TMA
        producer_mainloop(A, B, smem_A, smem_B, barriers, 
                         K, block_m, block_n, lane_id);
    } else {
        // Consumer warp: compute using WGMMA
        consumer_mainloop(smem_A, smem_B, barriers, accum,
                         K, warp_id, lane_id);
    }
    
    // ===== Epilogue: Fused operations =====
    if (!is_producer) {
        // Calculate thread's output position
        int warp_m = (warp_id - 1) / (BLOCK_N / 64);
        int warp_n = (warp_id - 1) % (BLOCK_N / 64);
        int thread_m = lane_id / 4;
        int thread_n = lane_id % 4;
        
        for (int m = 0; m < 8; ++m) {
            for (int n = 0; n < 8; ++n) {
                int row = block_m * BLOCK_M + warp_m * 64 + thread_m * 8 + m;
                int col = block_n * BLOCK_N + warp_n * 64 + thread_n * 8 + n;
                
                if (row < M && col < N) {
                    float value = accum[m][n];
                    
                    // Step 1: Scale
                    value = alpha * value;
                    
                    // Step 2: Add beta * C (if beta != 0)
                    if (beta != 0.0f && C != nullptr) {
                        float c_val = static_cast<float>(C[row * N + col]);
                        value += beta * c_val;
                    }
                    
                    // Step 3: Add bias
                    if (bias != nullptr) {
                        int local_col = col - block_n * BLOCK_N;
                        value += smem_bias[local_col];
                    }
                    
                    // Step 4: Apply activation
                    value = apply_activation<ActivationOp>(value);
                    
                    // Step 5: Add residual
                    if (residual != nullptr) {
                        float res_val = static_cast<float>(residual[row * N + col]);
                        value += res_val;
                    }
                    
                    // Step 6: Write output
                    D[row * N + col] = static_cast<ElementD>(value);
                }
            }
        }
    }
}

// Activation function dispatcher
template<typename ActivationOp>
__device__ __forceinline__ float apply_activation(float x) {
    if constexpr (std::is_same_v<ActivationOp, ReLU>) {
        return fmaxf(0.0f, x);
    }
    else if constexpr (std::is_same_v<ActivationOp, GELU>) {
        // GELU approximation
        constexpr float kAlpha = 0.7978845608f;
        constexpr float kBeta = 0.044715f;
        float x_cubed = x * x * x;
        float inner = kAlpha * (x + kBeta * x_cubed);
        return 0.5f * x * (1.0f + tanhf(inner));
    }
    else if constexpr (std::is_same_v<ActivationOp, Sigmoid>) {
        return 1.0f / (1.0f + expf(-x));
    }
    else if constexpr (std::is_same_v<ActivationOp, Tanh>) {
        return tanhf(x);
    }
    else {
        // No activation
        return x;
    }
}
```

## 5.3 性能分析

让我们分析 Fused GEMM 的性能提升。

### 测试场景：GEMM + Bias + ReLU

**配置**：
- 矩阵大小：M=N=K=4096
- 数据类型：FP16
- 硬件：H100

**未融合实现**：
```cpp
// Kernel 1: GEMM
cutlass_gemm(A, B, C, M, N, K);           // 4.7 ms

// Kernel 2: Bias addition
bias_add_kernel(C, bias, C, M, N);        // 0.3 ms

// Kernel 3: ReLU
relu_kernel(C, C, M, N);                  // 0.2 ms

// Total: 5.2 ms
```

**融合实现**：
```cpp
// Single fused kernel
fused_gemm_bias_relu(A, B, C, bias, M, N, K);  // 4.8 ms

// Speedup: 5.2 / 4.8 = 1.08x
```

**性能提升分析**：

1. **内存访问减少**：
   - 未融合：写 C (32 MB) + 读 C (32 MB) + 写 C (32 MB) + 读 C (32 MB) + 写 C (32 MB) = 160 MB
   - 融合：写 C (32 MB) = 32 MB
   - 减少：128 MB（80% 减少）

2. **Kernel 启动开销减少**：
   - 未融合：3 次启动 × 8 μs = 24 μs
   - 融合：1 次启动 × 8 μs = 8 μs
   - 减少：16 μs

3. **数据局部性提升**：
   - 中间结果保存在 Register 中，访问延迟从 300 周期降低到 1 周期

### 测试场景：Transformer FFN

**配置**：
- 序列长度：S=512
- 隐藏维度：H=4096
- FFN 中间维度：4H=16384

**未融合实现**：
```cpp
// Y1 = X @ W1 + bias1
gemm(X, W1, Y1, S, 4H, H);                // 2.1 ms
bias_add(Y1, bias1, Y1, S, 4H);           // 0.2 ms

// Y2 = GELU(Y1)
gelu(Y1, Y1, S, 4H);                      // 0.4 ms

// Y3 = Y2 @ W2 + bias2
gemm(Y2, W2, Y3, S, H, 4H);               // 2.1 ms
bias_add(Y3, bias2, Y3, S, H);            // 0.1 ms

// Total: 4.9 ms
```

**融合实现**：
```cpp
// Fused FFN
fused_ffn(X, W1, W2, bias1, bias2, Y3, S, H);  // 4.3 ms

// Speedup: 4.9 / 4.3 = 1.14x
```

**关键观察**：

1. 对于 Transformer FFN，融合带来 14% 的性能提升
2. 提升主要来自于减少中间结果的内存访问
3. GELU 的计算开销被完全隐藏（因为在 Register 中计算）

## 5.4 实现技巧

### 技巧 1：使用 Shared Memory 缓存 Bias

如果 Bias 向量较小（通常是 N 维），将其加载到 Shared Memory 可以减少全局内存访问：

```cpp
__shared__ float smem_bias[BLOCK_N];

// Load bias cooperatively
if (threadIdx.x < BLOCK_N) {
    int col = blockIdx.x * BLOCK_N + threadIdx.x;
    if (col < N) {
        smem_bias[threadIdx.x] = bias[col];
    }
}
__syncthreads();

// Use bias from shared memory
float bias_val = smem_bias[local_col];
```

### 技巧 2：向量化内存访问

对于输出写回，使用向量化访问可以提高带宽利用率：

```cpp
// Write 4 elements at once
if (col % 4 == 0 && col + 3 < N) {
    float4 output;
    output.x = process(accum[n+0]);
    output.y = process(accum[n+1]);
    output.z = process(accum[n+2]);
    output.w = process(accum[n+3]);
    
    float4* D_vec = reinterpret_cast<float4*>(&D[row * N + col]);
    *D_vec = output;
}
```

### 技巧 3：使用模板元编程避免运行时分支

```cpp
template<bool HasBias, bool HasResidual, typename Activation>
__device__ void fused_epilogue(...) {
    float value = accum;
    
    if constexpr (HasBias) {
        value += bias_val;
    }
    
    if constexpr (!std::is_same_v<Activation, None>) {
        value = apply_activation<Activation>(value);
    }
    
    if constexpr (HasResidual) {
        value += residual_val;
    }
    
    D[idx] = value;
}
```

使用 `if constexpr`，编译器会在编译时消除不需要的分支，生成最优代码。

### 技巧 4：Pipeline Epilogue 操作

对于复杂的 Epilogue，可以使用流水线技术重叠计算和内存访问：

```cpp
// Prefetch next tile's bias and residual
if (tile_idx + 1 < num_tiles) {
    prefetch_bias(bias, tile_idx + 1);
    prefetch_residual(residual, tile_idx + 1);
}

// Process current tile
for (int i = 0; i < TILE_SIZE; ++i) {
    float value = accum[i];
    value = apply_all_operations(value, bias[i], residual[i]);
    D[i] = value;
}
```

## 5.5 Fused GEMM 的局限性

虽然 Fused GEMM 有很多优势，但也有一些局限性：

**1. 增加代码复杂度**：
- 需要为每种融合模式编写专门的 kernel
- 模板元编程增加了编译时间和代码大小

**2. 可能降低 Occupancy**：
- 融合更多操作可能增加 Register 使用量
- 如果 Register 使用量超过限制，会降低 Occupancy

**3. 不是所有操作都适合融合**：
- 如果中间结果需要被多次使用，融合可能不划算
- 如果操作的计算量很大，融合可能导致 kernel 过于复杂

**4. 调试困难**：
- 融合的 kernel 更难调试
- 性能问题的定位更加困难

因此，在实际应用中，需要权衡融合的收益和成本，选择合适的融合策略。

## 5.6 总结

Fused GEMM 是深度学习中的重要优化技术，通过减少内存访问和 kernel 启动开销，可以带来 10-20% 的性能提升。关键要点：

1. **选择合适的融合模式**：根据应用场景选择要融合的操作
2. **优化内存访问**：使用 Shared Memory 缓存小数据，向量化大数据访问
3. **使用模板元编程**：避免运行时分支，生成最优代码
4. **权衡复杂度和性能**：不要过度融合，保持代码的可维护性

## 5.7 Fused GEMM 的实战案例

让我们通过几个实际案例来理解 Fused GEMM 的应用。

### 案例 1：Transformer 中的 FFN

**场景**：Transformer 的 Feed-Forward Network

```python
# 标准实现（3 个 kernel）
hidden = GEMM(input, W1)      # [B, S, D] × [D, 4D] → [B, S, 4D]
hidden = GELU(hidden)         # [B, S, 4D]
output = GEMM(hidden, W2)     # [B, S, 4D] × [4D, D] → [B, S, D]
```

**融合实现**（2 个 kernel）：
```python
# Fused GEMM + GELU
hidden = GEMM_GELU(input, W1)  # 融合 GEMM 和 GELU
output = GEMM(hidden, W2)
```

**性能对比**（B=32, S=512, D=1024）：
- 标准实现：2.45 ms
- 融合实现：2.18 ms
- **加速比**：1.12x（12% 加速）

### 案例 2：ResNet 中的卷积

**场景**：ResNet 的残差块（使用 im2col 转换为 GEMM）

```python
# 标准实现（4 个 kernel）
conv = GEMM(im2col(input), W)  # 卷积
conv = BatchNorm(conv)         # 批归一化
conv = ReLU(conv)              # 激活
output = conv + residual       # 残差连接
```

**融合实现**（1 个 kernel）：
```python
# Fused GEMM + BN + ReLU + Residual
output = GEMM_BN_ReLU_Residual(im2col(input), W, bn_params, residual)
```

**性能对比**（C=256, H=W=56）：
- 标准实现：1.82 ms
- 融合实现：1.34 ms
- **加速比**：1.36x（36% 加速）

### 案例 3：BERT 中的 QKV 投影

**场景**：Multi-Head Attention 的 QKV 投影

```python
# 标准实现（3 个 GEMM）
Q = GEMM(input, W_Q)  # [B, S, D] × [D, D] → [B, S, D]
K = GEMM(input, W_K)  # [B, S, D] × [D, D] → [B, S, D]
V = GEMM(input, W_V)  # [B, S, D] × [D, D] → [B, S, D]
```

**融合实现**（1 个 GEMM）：
```python
# Fused QKV GEMM
QKV = GEMM(input, W_QKV)  # [B, S, D] × [D, 3D] → [B, S, 3D]
Q, K, V = split(QKV, dim=-1)
```

**性能对比**（B=32, S=512, D=768）：
- 标准实现：1.65 ms（3 个 GEMM）
- 融合实现：0.58 ms（1 个 GEMM）
- **加速比**：2.84x（184% 加速）

**为什么加速这么大？**
1. 减少了 2 次 kernel 启动开销
2. 输入矩阵只读取一次（而不是 3 次）
3. 更好的 Cache 利用

## 5.8 Fused GEMM 的未来发展

Fused GEMM 是一个持续演进的领域。让我们展望一下未来的发展方向：

### 1. 自动融合

**当前**：手动编写融合 kernel
**未来**：编译器自动识别和融合

```python
# 编译器自动融合
@torch.jit.script
def forward(x, W1, W2):
    h = torch.matmul(x, W1)
    h = torch.gelu(h)
    y = torch.matmul(h, W2)
    return y

# 编译器自动生成融合 kernel
```

### 2. 动态融合

**当前**：静态融合（编译时确定）
**未来**：根据运行时信息动态融合

```python
# 根据矩阵大小动态选择融合策略
if M * N * K > threshold:
    fused_gemm_large(...)
else:
    fused_gemm_small(...)
```

### 3. 跨层融合

**当前**：单层内融合
**未来**：跨多层融合

```python
# 融合整个 Transformer 层
output = FusedTransformerLayer(
    input, W_Q, W_K, W_V, W_O, W_FFN1, W_FFN2
)
```

### 4. 硬件协同设计

**当前**：软件适配硬件
**未来**：硬件和软件协同设计

- 专用的融合指令
- 硬件支持的多操作流水线
- 更大的 Shared Memory 支持更复杂的融合

## 5.9 Fused GEMM 总结

Fused GEMM 是深度学习性能优化的重要技术。通过本节的学习，我们深入理解了：

**核心概念**：
- Fused GEMM 的定义和动机
- 常见的融合模式
- 融合的收益和成本

**实现技术**：
- GEMM + Bias + Activation 的融合
- GEMM + Residual 的融合
- 多 GEMM 的融合（QKV）

**性能分析**：
- 不同融合模式的性能对比
- 融合 vs 分开执行的对比
- 实战案例分析

**最佳实践**：
- 选择合适的融合模式
- 优化内存访问
- 使用模板元编程
- 权衡复杂度和性能

**未来发展**：
- 自动融合
- 动态融合
- 跨层融合
- 硬件协同设计

通过这些技术和方法，我们可以实现高效的 Fused GEMM，显著提升深度学习模型的性能。

在下一节中，我们将探讨如何调试和优化 GEMM kernel，包括使用 Nsight Compute 进行性能分析。
