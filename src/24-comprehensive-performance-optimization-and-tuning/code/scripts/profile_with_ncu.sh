#!/bin/bash
# File: profile_with_ncu.sh
# Description: Comprehensive Nsight Compute profiling script
# Chapter: 24 - Comprehensive Performance Optimization and Tuning

set -e

# Configuration
PROGRAM="${1:-./bin/03_matmul_baseline}"
OUTPUT_DIR="./profiling_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "Nsight Compute Profiling Script"
echo "========================================"
echo "Program: $PROGRAM"
echo "Output Directory: $OUTPUT_DIR"
echo "Timestamp: $TIMESTAMP"
echo ""

# Check if ncu is available
if ! command -v ncu &> /dev/null; then
    echo "ERROR: ncu (Nsight Compute) not found in PATH"
    echo "Please install CUDA Toolkit and add ncu to your PATH"
    exit 1
fi

# Check if program exists
if [ ! -f "$PROGRAM" ]; then
    echo "ERROR: Program not found: $PROGRAM"
    echo "Usage: $0 <program_path>"
    exit 1
fi

echo "Step 1: Speed of Light Analysis"
echo "--------------------------------"
ncu --set speed_of_light \
    --export "$OUTPUT_DIR/sol_$TIMESTAMP" \
    --force-overwrite \
    "$PROGRAM"
echo "✓ Speed of Light analysis complete"
echo ""

echo "Step 2: Roofline Analysis"
echo "--------------------------------"
ncu --set roofline \
    --export "$OUTPUT_DIR/roofline_$TIMESTAMP" \
    --force-overwrite \
    "$PROGRAM"
echo "✓ Roofline analysis complete"
echo ""

echo "Step 3: Detailed Analysis"
echo "--------------------------------"
ncu --set detailed \
    --export "$OUTPUT_DIR/detailed_$TIMESTAMP" \
    --force-overwrite \
    "$PROGRAM"
echo "✓ Detailed analysis complete"
echo ""

echo "Step 4: Memory Workload Analysis"
echo "--------------------------------"
ncu --set full \
    --section MemoryWorkloadAnalysis \
    --export "$OUTPUT_DIR/memory_$TIMESTAMP" \
    --force-overwrite \
    "$PROGRAM"
echo "✓ Memory workload analysis complete"
echo ""

echo "Step 5: Compute Workload Analysis"
echo "--------------------------------"
ncu --set full \
    --section ComputeWorkloadAnalysis \
    --export "$OUTPUT_DIR/compute_$TIMESTAMP" \
    --force-overwrite \
    "$PROGRAM"
echo "✓ Compute workload analysis complete"
echo ""

echo "Step 6: Generating CSV Reports"
echo "--------------------------------"
ncu --import "$OUTPUT_DIR/detailed_$TIMESTAMP.ncu-rep" \
    --csv > "$OUTPUT_DIR/metrics_$TIMESTAMP.csv"
echo "✓ CSV report generated"
echo ""

echo "========================================"
echo "Profiling Complete!"
echo "========================================"
echo "Reports generated in: $OUTPUT_DIR"
echo ""
echo "Files:"
echo "  - sol_$TIMESTAMP.ncu-rep (Speed of Light)"
echo "  - roofline_$TIMESTAMP.ncu-rep (Roofline)"
echo "  - detailed_$TIMESTAMP.ncu-rep (Detailed)"
echo "  - memory_$TIMESTAMP.ncu-rep (Memory)"
echo "  - compute_$TIMESTAMP.ncu-rep (Compute)"
echo "  - metrics_$TIMESTAMP.csv (CSV)"
echo ""
echo "To view in GUI:"
echo "  ncu-ui $OUTPUT_DIR/detailed_$TIMESTAMP.ncu-rep"
echo "========================================"

