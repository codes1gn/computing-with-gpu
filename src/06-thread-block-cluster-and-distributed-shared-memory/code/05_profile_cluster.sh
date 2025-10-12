#!/bin/bash

# Nsight Compute profiling script for Thread Block Cluster kernels
# This script demonstrates how to profile and analyze cluster performance

echo "========================================="
echo "Thread Block Cluster Performance Analysis"
echo "========================================="
echo ""

# Check if ncu is available
if ! command -v ncu &> /dev/null; then
    echo "ERROR: Nsight Compute (ncu) not found"
    echo "Please install CUDA Toolkit with Nsight Compute"
    exit 1
fi

# Build directory
BUILD_DIR="build"
if [ ! -d "$BUILD_DIR" ]; then
    echo "ERROR: Build directory not found"
    echo "Please run: mkdir build && cd build && cmake .. && make"
    exit 1
fi

# Output directory for reports
REPORT_DIR="profiling_reports"
mkdir -p $REPORT_DIR

echo "1. Profiling basic cluster operations..."
echo "----------------------------------------"
ncu --set full \
    --target-processes all \
    --export $REPORT_DIR/01_cluster_basic \
    $BUILD_DIR/bin/01_cluster_basic

echo ""
echo "2. Profiling distributed shared memory access..."
echo "------------------------------------------------"
ncu --set full \
    --target-processes all \
    --export $REPORT_DIR/02_distributed_smem \
    $BUILD_DIR/bin/02_distributed_smem

echo ""
echo "3. Profiling cluster synchronization..."
echo "---------------------------------------"
ncu --set full \
    --target-processes all \
    --export $REPORT_DIR/03_cluster_sync \
    $BUILD_DIR/bin/03_cluster_sync

echo ""
echo "4. Profiling cluster GEMM..."
echo "----------------------------"
ncu --set full \
    --target-processes all \
    --export $REPORT_DIR/04_cluster_gemm \
    $BUILD_DIR/bin/04_cluster_gemm

echo ""
echo "5. Collecting cluster-specific metrics..."
echo "-----------------------------------------"
ncu --metrics \
    smsp__inst_executed_op_shared_ld.sum,\
    smsp__inst_executed_op_shared_st.sum,\
    smsp__cycles_active.sum,\
    smsp__cycles_stalled_barrier.sum,\
    sm__warps_active.avg.pct_of_peak \
    --target-processes all \
    --export $REPORT_DIR/cluster_metrics \
    $BUILD_DIR/bin/04_cluster_gemm

echo ""
echo "========================================="
echo "Profiling Complete!"
echo "========================================="
echo ""
echo "Reports saved to: $REPORT_DIR/"
echo ""
echo "To view reports:"
echo "  ncu-ui $REPORT_DIR/01_cluster_basic.ncu-rep"
echo ""
echo "To compare traditional vs cluster GEMM:"
echo "  ncu-ui $REPORT_DIR/04_cluster_gemm.ncu-rep"
echo ""
echo "Key metrics to examine:"
echo "  - Memory Throughput (Global vs Shared)"
echo "  - Occupancy (sm__warps_active)"
echo "  - Barrier Stalls (smsp__cycles_stalled_barrier)"
echo "  - Cluster Efficiency"
echo ""

