#!/bin/bash
#
# @file 05_profile_async.sh
# @brief Nsight Compute profiling script for Asynchronous Barrier kernels
#
# This script profiles all example kernels and generates detailed reports
# focusing on barrier efficiency, memory throughput, and warp stalls.
#
# Usage: ./05_profile_async.sh [example_number]
#   example_number: 1-4 (optional, profiles all if not specified)
#
# Requirements:
#   - NVIDIA Nsight Compute (ncu)
#   - Compiled example binaries
#   - CUDA-capable GPU

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
OUTPUT_DIR="profile_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Check if ncu is available
if ! command -v ncu &> /dev/null; then
    echo -e "${RED}Error: Nsight Compute (ncu) not found${NC}"
    echo "Please install NVIDIA Nsight Compute and add it to PATH"
    exit 1
fi

# Create output directory
mkdir -p ${OUTPUT_DIR}

echo -e "${GREEN}=== Nsight Compute Profiling Script ===${NC}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Timestamp: ${TIMESTAMP}"
echo ""

# Function to profile a kernel
profile_kernel() {
    local binary=$1
    local name=$2
    local output_file="${OUTPUT_DIR}/${name}_${TIMESTAMP}"
    
    if [ ! -f "${binary}" ]; then
        echo -e "${YELLOW}Warning: ${binary} not found, skipping${NC}"
        return
    fi
    
    echo -e "${GREEN}Profiling: ${name}${NC}"
    
    # Basic metrics
    echo "  - Collecting basic metrics..."
    ncu --set full \
        --section SpeedOfLight \
        --section MemoryWorkloadAnalysis \
        --section SchedulerStats \
        --section WarpStateStats \
        -o ${output_file}_full \
        ${binary} > /dev/null 2>&1
    
    # Barrier-specific metrics
    echo "  - Collecting barrier metrics..."
    ncu --metrics sm__barrier_efficiency,\
smsp__warp_issue_stalled_barrier_per_warp_active,\
smsp__average_warps_issue_stalled_barrier_per_issue_active \
        -o ${output_file}_barrier \
        ${binary} > /dev/null 2>&1
    
    # Memory metrics
    echo "  - Collecting memory metrics..."
    ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct \
        -o ${output_file}_memory \
        ${binary} > /dev/null 2>&1
    
    # Compute metrics
    echo "  - Collecting compute metrics..."
    ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,\
smsp__sass_thread_inst_executed_op_fadd_pred_on.sum,\
smsp__sass_thread_inst_executed_op_fmul_pred_on.sum,\
smsp__sass_thread_inst_executed_op_ffma_pred_on.sum \
        -o ${output_file}_compute \
        ${binary} > /dev/null 2>&1
    
    echo -e "  ${GREEN}✓ Complete${NC}"
    echo "  Reports saved to: ${output_file}_*.ncu-rep"
    echo ""
}

# Function to generate summary report
generate_summary() {
    local output_file="${OUTPUT_DIR}/summary_${TIMESTAMP}.txt"
    
    echo -e "${GREEN}Generating summary report...${NC}"
    
    {
        echo "=== Nsight Compute Profiling Summary ==="
        echo "Timestamp: ${TIMESTAMP}"
        echo ""
        
        for rep in ${OUTPUT_DIR}/*_${TIMESTAMP}_full.ncu-rep; do
            if [ -f "${rep}" ]; then
                echo "----------------------------------------"
                basename ${rep} .ncu-rep
                echo "----------------------------------------"
                
                # Extract key metrics
                ncu --import ${rep} --page raw --csv 2>/dev/null | \
                    grep -E "Duration|SOL|Memory|Warp" | head -20
                
                echo ""
            fi
        done
    } > ${output_file}
    
    echo -e "${GREEN}✓ Summary saved to: ${output_file}${NC}"
    echo ""
}

# Function to compare two profiles
compare_profiles() {
    local baseline=$1
    local optimized=$2
    local output_file="${OUTPUT_DIR}/comparison_${TIMESTAMP}.txt"
    
    if [ ! -f "${baseline}" ] || [ ! -f "${optimized}" ]; then
        echo -e "${YELLOW}Warning: Cannot compare, files not found${NC}"
        return
    fi
    
    echo -e "${GREEN}Comparing profiles...${NC}"
    
    ncu --import ${baseline} ${optimized} \
        --page SpeedOfLight \
        > ${output_file} 2>&1
    
    echo -e "${GREEN}✓ Comparison saved to: ${output_file}${NC}"
    echo ""
}

# Main profiling logic
if [ $# -eq 0 ]; then
    # Profile all examples
    echo "Profiling all examples..."
    echo ""
    
    profile_kernel "./01_async_barrier_basic" "01_basic"
    profile_kernel "./02_memcpy_async_barrier" "02_memcpy_async"
    profile_kernel "./03_multi_stage_pipeline" "03_pipeline"
    profile_kernel "./04_warp_specialization" "04_warp_spec"
    
    generate_summary
    
    # Compare baseline vs optimized
    if [ -f "${OUTPUT_DIR}/01_basic_${TIMESTAMP}_full.ncu-rep" ] && \
       [ -f "${OUTPUT_DIR}/02_memcpy_async_${TIMESTAMP}_full.ncu-rep" ]; then
        compare_profiles \
            "${OUTPUT_DIR}/01_basic_${TIMESTAMP}_full.ncu-rep" \
            "${OUTPUT_DIR}/02_memcpy_async_${TIMESTAMP}_full.ncu-rep"
    fi
    
else
    # Profile specific example
    case $1 in
        1)
            profile_kernel "./01_async_barrier_basic" "01_basic"
            ;;
        2)
            profile_kernel "./02_memcpy_async_barrier" "02_memcpy_async"
            ;;
        3)
            profile_kernel "./03_multi_stage_pipeline" "03_pipeline"
            ;;
        4)
            profile_kernel "./04_warp_specialization" "04_warp_spec"
            ;;
        *)
            echo -e "${RED}Error: Invalid example number${NC}"
            echo "Usage: $0 [1-4]"
            exit 1
            ;;
    esac
fi

echo -e "${GREEN}=== Profiling Complete ===${NC}"
echo ""
echo "To view reports:"
echo "  ncu-ui ${OUTPUT_DIR}/*_${TIMESTAMP}_full.ncu-rep"
echo ""
echo "Key metrics to examine:"
echo "  - Speed of Light (SOL): Overall performance"
echo "  - Barrier Efficiency: Barrier synchronization overhead"
echo "  - Warp Stall Reasons: Why warps are stalled"
echo "  - Memory Throughput: DRAM bandwidth utilization"
echo "  - Compute Throughput: SM utilization"
echo ""
echo "Optimization tips:"
echo "  - If barrier stalls are high: Reduce sync frequency or add work between arrive-wait"
echo "  - If memory throughput is low: Use memcpy_async or improve coalescing"
echo "  - If compute throughput is low: Increase arithmetic intensity"
echo "  - If occupancy is low: Reduce register/shared memory usage"

