#!/bin/bash
# File: 03_profile_with_ncu.sh
# Description: Nsight Compute profiling script for vector addition kernel
# Chapter: 01 - GPU Physical Architecture In-Depth
#
# This script demonstrates how to use Nsight Compute to analyze
# GPU hardware utilization and performance metrics.

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored message
print_msg() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_section() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

# Check if ncu is available
if ! command -v ncu &> /dev/null; then
    print_error "Nsight Compute (ncu) not found!"
    print_msg "Please install CUDA Toolkit with Nsight Compute"
    print_msg "Download from: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

# Check if executable exists
EXECUTABLE="./02_simple_kernel"
if [ ! -f "$EXECUTABLE" ]; then
    print_error "Executable not found: $EXECUTABLE"
    print_msg "Please compile first: nvcc -o 02_simple_kernel 02_simple_kernel.cu"
    exit 1
fi

print_section "Nsight Compute Profiling Demo"
print_msg "Chapter 01: GPU Physical Architecture In-Depth"
echo ""

# Create output directory
OUTPUT_DIR="ncu_reports"
mkdir -p "$OUTPUT_DIR"
print_msg "Output directory: $OUTPUT_DIR"
echo ""

# Profile 1: Basic metrics
print_section "Profile 1: Basic Hardware Metrics"
print_msg "Collecting SM utilization, memory bandwidth, and compute throughput..."
ncu --set basic \
    --export "$OUTPUT_DIR/basic_metrics" \
    --force-overwrite \
    "$EXECUTABLE" 2>&1 | grep -E "(vectorAdd|Duration|Compute|Memory|SM)"

echo ""
print_msg "Report saved to: $OUTPUT_DIR/basic_metrics.ncu-rep"
print_msg "View with: ncu-ui $OUTPUT_DIR/basic_metrics.ncu-rep"
echo ""

# Profile 2: Memory workload analysis
print_section "Profile 2: Memory Workload Analysis"
print_msg "Analyzing memory access patterns and bandwidth utilization..."
ncu --set memory \
    --export "$OUTPUT_DIR/memory_analysis" \
    --force-overwrite \
    "$EXECUTABLE" 2>&1 | grep -E "(vectorAdd|Memory|Bandwidth|L1|L2|DRAM)"

echo ""
print_msg "Report saved to: $OUTPUT_DIR/memory_analysis.ncu-rep"
echo ""

# Profile 3: Compute workload analysis
print_section "Profile 3: Compute Workload Analysis"
print_msg "Analyzing compute utilization and instruction throughput..."
ncu --set compute \
    --export "$OUTPUT_DIR/compute_analysis" \
    --force-overwrite \
    "$EXECUTABLE" 2>&1 | grep -E "(vectorAdd|Compute|Instructions|Warp|SM)"

echo ""
print_msg "Report saved to: $OUTPUT_DIR/compute_analysis.ncu-rep"
echo ""

# Profile 4: Full metrics (detailed)
print_section "Profile 4: Full Metrics Collection"
print_warn "This may take longer as it collects all available metrics..."
ncu --set full \
    --export "$OUTPUT_DIR/full_metrics" \
    --force-overwrite \
    "$EXECUTABLE" > /dev/null 2>&1

print_msg "Report saved to: $OUTPUT_DIR/full_metrics.ncu-rep"
print_msg "View with: ncu-ui $OUTPUT_DIR/full_metrics.ncu-rep"
echo ""

# Profile 5: Specific metrics
print_section "Profile 5: Custom Metrics - Hardware Utilization"
print_msg "Collecting specific hardware utilization metrics..."
ncu --metrics \
    sm__throughput.avg.pct_of_peak_sustained_elapsed,\
    dram__throughput.avg.pct_of_peak_sustained_elapsed,\
    l1tex__throughput.avg.pct_of_peak_sustained_elapsed,\
    sm__warps_active.avg.pct_of_peak_sustained_active \
    --export "$OUTPUT_DIR/hw_utilization" \
    --force-overwrite \
    "$EXECUTABLE" 2>&1 | grep -E "(vectorAdd|sm__|dram__|l1tex__)"

echo ""
print_msg "Report saved to: $OUTPUT_DIR/hw_utilization.ncu-rep"
echo ""

# Profile 6: Occupancy analysis
print_section "Profile 6: Occupancy Analysis"
print_msg "Analyzing warp occupancy and resource utilization..."
ncu --metrics \
    sm__warps_active.avg.pct_of_peak_sustained_active,\
    sm__maximum_warps_per_active_cycle_pct \
    --export "$OUTPUT_DIR/occupancy" \
    --force-overwrite \
    "$EXECUTABLE" 2>&1 | grep -E "(vectorAdd|occupancy|warps)"

echo ""
print_msg "Report saved to: $OUTPUT_DIR/occupancy.ncu-rep"
echo ""

# Generate summary
print_section "Profiling Summary"
print_msg "All reports have been generated in: $OUTPUT_DIR/"
echo ""
echo "Generated reports:"
ls -lh "$OUTPUT_DIR"/*.ncu-rep | awk '{print "  - " $9 " (" $5 ")"}'
echo ""

print_msg "To view reports in GUI:"
echo "  ncu-ui $OUTPUT_DIR/<report_name>.ncu-rep"
echo ""

print_msg "To view reports in CLI:"
echo "  ncu --import $OUTPUT_DIR/<report_name>.ncu-rep"
echo ""

print_msg "Key metrics to examine:"
echo "  1. SM Throughput (%)          - How well SMs are utilized"
echo "  2. Memory Throughput (%)      - Memory bandwidth utilization"
echo "  3. Warp Occupancy (%)         - Active warps vs. maximum"
echo "  4. L1/L2 Cache Hit Rate (%)   - Cache efficiency"
echo "  5. DRAM Throughput (GB/s)     - Actual memory bandwidth"
echo ""

print_section "Profiling Complete!"
print_msg "Refer to Chapter 01, Section 6 for detailed interpretation"
echo ""

