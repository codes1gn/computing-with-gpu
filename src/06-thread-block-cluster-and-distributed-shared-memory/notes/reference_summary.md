# Chapter 06 - Reference Materials Summary

> **Created**: 2025-01-XX  
> **Purpose**: Summary of key information from reference materials for Chapter 06

---

## 📚 Key References

### 1. CUDA C++ Programming Guide - Thread Block Clusters

**Source**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters

#### Core Concepts

**Thread Block Cluster Definition**:
- Introduced with NVIDIA Compute Capability 9.0 (Hopper architecture)
- Optional hierarchy level between Grid and Block
- Thread blocks in a cluster are guaranteed to be co-scheduled on a GPU Processing Cluster (GPC)
- Maximum of 8 thread blocks per cluster (portable cluster size)
- Can be organized in 1D, 2D, or 3D configurations

**Key Specifications**:
- Maximum portable cluster size: 8 thread blocks
- On smaller GPU configurations (< 8 SMs), max cluster size is reduced accordingly
- Larger configurations may support > 8 thread blocks (architecture-specific)
- Query max cluster size using: `cudaOccupancyMaxPotentialClusterSize` API

#### Programming Model

**Cluster Launch Methods**:

1. **Compile-time using kernel attribute**:
```cuda
__global__ void __cluster_dims__(2, 1, 1) cluster_kernel(float *input, float* output) {
    // kernel code
}

// Launch with standard <<<>>> syntax
cluster_kernel<<<numBlocks, threadsPerBlock>>>(input, output);
```

2. **Runtime using cudaLaunchKernelEx**:
```cuda
cudaLaunchConfig_t config = {0};
config.gridDim = numBlocks;
config.blockDim = threadsPerBlock;

cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeClusterDimension;
attribute[0].val.clusterDim.x = 2;  // Cluster size in X-dimension
attribute[0].val.clusterDim.y = 1;
attribute[0].val.clusterDim.z = 1;
config.attrs = attribute;
config.numAttrs = 1;

cudaLaunchKernelEx(&config, cluster_kernel, input, output);
```

**Important Notes**:
- Grid dimension is still enumerated using number of blocks (not clusters)
- Grid dimension must be a multiple of cluster size
- `gridDim` variable still denotes size in terms of number of thread blocks

#### Cooperative Groups API

**Cluster Group Functions**:
- `cluster_group cluster = this_cluster()` - Get cluster group handle
- `cluster.sync()` - Hardware-supported synchronization across cluster
- `cluster.num_threads()` - Total threads in cluster
- `cluster.num_blocks()` - Total blocks in cluster
- `cluster.dim_threads()` - Cluster dimensions in threads
- `cluster.dim_blocks()` - Cluster dimensions in blocks
- `cluster.block_rank()` - Rank of block within cluster
- `cluster.thread_rank()` - Rank of thread within cluster

---

### 2. Distributed Shared Memory

**Source**: CUDA C++ Programming Guide Section 6.2.5

#### Core Concepts

**Definition**:
- Partitioned shared memory accessible across thread blocks in a cluster
- Threads can read, write, or perform atomics in distributed address space
- Works regardless of whether address belongs to local or remote thread block

**Memory Size**:
- Shared memory size specifications remain per thread block
- Total distributed shared memory = (number of blocks per cluster) × (shared memory per block)

**Key Requirements**:
1. All thread blocks must exist before accessing distributed shared memory
2. Use `cluster.sync()` to guarantee all blocks have started
3. Ensure all distributed shared memory operations complete before thread block exit
4. Remote thread blocks must complete reads before source block can exit

#### Programming Interface

**Accessing Remote Shared Memory**:
```cuda
// Get pointer to remote block's shared memory
int *dst_smem = cluster.map_shared_rank(smem, dst_block_rank);

// Perform atomic update on remote shared memory
atomicAdd(dst_smem + dst_offset, 1);
```

**Query Functions**:
- `cluster.query_shared_rank(const void *addr)` - Get block rank owning an address
- `cluster.map_shared_rank(T *addr, int rank)` - Get address in remote block's shared memory

#### Use Cases

**Histogram Example** (from Programming Guide):
- Standard approach: Compute in local shared memory, then global atomics
- Limitation: Shared memory capacity
- With Distributed Shared Memory: Intermediate step between shared and global memory
- Benefits: Larger effective shared memory capacity across cluster

---

### 3. NVIDIA Hopper Architecture Details

**Source**: NVIDIA Hopper Architecture In-Depth Blog

#### Hardware Implementation

**Thread Block Cluster Hardware**:
- Co-scheduled on single GPU Processing Cluster (GPC)
- Direct SM-to-SM communication enabled
- Hardware-supported synchronization via `cluster.sync()`
- New NVLink Switch System for multi-node clusters

**Performance Characteristics**:
- SM-to-SM network latency: ~180 cycles (approximate)
- Distributed shared memory access faster than L2 cache
- Enables efficient cross-block data sharing

#### Key Features

**New Capabilities**:
1. **Distributed Shared Memory**: Direct SM-to-SM memory access
2. **Cluster-level Synchronization**: Hardware barrier across multiple SMs
3. **Improved Locality Control**: Explicit control over SM co-scheduling
4. **Scalability**: Up to 256 GPUs with NVLink Switch System

---

### 4. Hopper Tuning Guide

**Source**: https://docs.nvidia.com/cuda/hopper-tuning-guide/

#### Performance Optimization

**Thread Block Cluster Sizing**:
- Consider occupancy impact
- Balance between parallelism and resource usage
- Larger clusters may reduce occupancy
- Query optimal size with occupancy calculator

**Distributed Shared Memory Best Practices**:
1. **Alignment**: Ensure proper memory alignment for coalesced access
2. **Access Patterns**: Minimize remote accesses when possible
3. **Synchronization**: Use `cluster.sync()` judiciously
4. **Occupancy**: Monitor impact on SM occupancy

**Memory Access Patterns**:
- Local shared memory access: ~20-30 cycles
- Remote shared memory access: ~180 cycles
- Global memory access: ~200-400 cycles
- L2 cache access: ~200 cycles

---

### 5. Cooperative Groups Details

**Source**: CUDA C++ Programming Guide Chapter 11

#### Cluster Group Type

**Class Definition**:
```cuda
class cluster_group;
```

**Construction**:
```cuda
cluster_group g = this_cluster();
```

**Public Member Functions**:
- `static void sync()` - Synchronize all threads in cluster
- `static cluster_group::arrival_token barrier_arrive()` - Arrive at barrier
- `static void barrier_wait(cluster_group::arrival_token&& t)` - Wait at barrier
- `static unsigned int thread_rank()` - Thread rank in cluster [0, num_threads)
- `static unsigned int block_rank()` - Block rank in cluster [0, num_blocks)
- `static unsigned int num_threads()` - Total threads in cluster
- `static unsigned int num_blocks()` - Total blocks in cluster
- `static dim3 dim_threads()` - Cluster dimensions in threads
- `static dim3 dim_blocks()` - Cluster dimensions in blocks
- `static dim3 block_index()` - 3D index of block within cluster
- `static unsigned int query_shared_rank(const void *addr)` - Get block rank for address
- `static T* map_shared_rank(T *addr, int rank)` - Map to remote shared memory

**Availability**:
- Compute Capability 9.0+ (Hopper and later)
- On non-cluster grids, APIs assume 1x1x1 cluster

---

### 6. Cluster Launch Control (Compute Capability 10.0+)

**Source**: CUDA C++ Programming Guide Chapter 12

#### Advanced Features

**Thread Block Cancellation**:
- Allows cancelling thread blocks or clusters
- Useful for variable-size problems
- Enables work-stealing patterns

**Cluster-specific Considerations**:
- Cancellation submitted by single cluster thread
- Result multicasted to all thread blocks in cluster
- Synchronization per thread block using local barriers
- Requires all thread blocks to exist (use `cluster.sync()`)

---

## 🔑 Key Takeaways

### Technical Specifications

1. **Cluster Size**: Maximum 8 blocks (portable), architecture-dependent maximum
2. **Compute Capability**: 9.0+ (Hopper architecture)
3. **Memory Model**: Distributed shared memory across cluster
4. **Synchronization**: Hardware-supported `cluster.sync()`
5. **Launch Methods**: Compile-time attribute or runtime API

### Programming Model

1. **Hierarchy**: Grid → Cluster → Block → Warp → Thread
2. **Co-scheduling**: Guaranteed on single GPC
3. **Memory Access**: Read/write/atomic to any block's shared memory in cluster
4. **Synchronization**: Cluster-wide barriers available

### Performance Considerations

1. **Occupancy**: Larger clusters may reduce occupancy
2. **Memory Latency**: Remote shared memory ~180 cycles vs local ~20-30 cycles
3. **Use Cases**: Algorithms requiring cross-block communication
4. **Optimization**: Balance cluster size with occupancy and memory access patterns

---

## 📊 Important Numbers

- **Max Portable Cluster Size**: 8 thread blocks
- **Compute Capability**: 9.0 (Hopper H100)
- **SM-to-SM Latency**: ~180 cycles
- **Local Shared Memory Latency**: ~20-30 cycles
- **Grid Dimension**: Must be multiple of cluster size

---

## 🎯 Code Examples to Develop

Based on reference materials, we should create:

1. **Basic Cluster Launch**: Demonstrating both compile-time and runtime launch
2. **Distributed Shared Memory Access**: Cross-block communication
3. **Cluster Synchronization**: Using `cluster.sync()` and barriers
4. **Histogram with Distributed Shared Memory**: Practical use case
5. **Performance Comparison**: Local vs remote shared memory access

---

**Last Updated**: 2025-01-XX  
**Status**: Initial summary complete

