#!/bin/bash
# File: profile_with_nsys.sh
# Description: Comprehensive Nsight Systems profiling script
# Chapter: 24 - Comprehensive Performance Optimization and Tuning

set -e

# Configuration
PROGRAM="${1:-./bin/03_matmul_baseline}"
OUTPUT_DIR="./profiling_results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "Nsight Systems Profiling Script"
echo "========================================"
echo "Program: $PROGRAM"
echo "Output Directory: $OUTPUT_DIR"
echo "Timestamp: $TIMESTAMP"
echo ""

# Check if nsys is available
if ! command -v nsys &> /dev/null; then
    echo "ERROR: nsys (Nsight Systems) not found in PATH"
    echo "Please install CUDA Toolkit and add nsys to your PATH"
    exit 1
fi

# Check if program exists
if [ ! -f "$PROGRAM" ]; then
    echo "ERROR: Program not found: $PROGRAM"
    echo "Usage: $0 <program_path>"
    exit 1
fi

echo "Step 1: Basic Timeline Analysis"
echo "--------------------------------"
nsys profile \
    --trace=cuda,nvtx \
    --output="$OUTPUT_DIR/timeline_$TIMESTAMP" \
    --force-overwrite=true \
    --stats=true \
    "$PROGRAM"
echo "✓ Timeline analysis complete"
echo ""

echo "Step 2: CUDA API Analysis"
echo "--------------------------------"
nsys profile \
    --trace=cuda,nvtx,cudnn,cublas \
    --cuda-memory-usage=true \
    --output="$OUTPUT_DIR/cuda_api_$TIMESTAMP" \
    --force-overwrite=true \
    --stats=true \
    "$PROGRAM"
echo "✓ CUDA API analysis complete"
echo ""

echo "Step 3: CPU Sampling Analysis"
echo "--------------------------------"
nsys profile \
    --trace=cuda,nvtx \
    --sample=cpu \
    --sampling-frequency=1000 \
    --backtrace=dwarf \
    --output="$OUTPUT_DIR/cpu_sample_$TIMESTAMP" \
    --force-overwrite=true \
    --stats=true \
    "$PROGRAM"
echo "✓ CPU sampling analysis complete"
echo ""

echo "Step 4: Generating Statistics"
echo "--------------------------------"
nsys stats "$OUTPUT_DIR/timeline_$TIMESTAMP.nsys-rep" \
    > "$OUTPUT_DIR/stats_$TIMESTAMP.txt"
echo "✓ Statistics generated"
echo ""

echo "========================================"
echo "Profiling Complete!"
echo "========================================"
echo "Reports generated in: $OUTPUT_DIR"
echo ""
echo "Files:"
echo "  - timeline_$TIMESTAMP.nsys-rep (Timeline)"
echo "  - cuda_api_$TIMESTAMP.nsys-rep (CUDA API)"
echo "  - cpu_sample_$TIMESTAMP.nsys-rep (CPU Sampling)"
echo "  - stats_$TIMESTAMP.txt (Statistics)"
echo ""
echo "To view in GUI:"
echo "  nsys-ui $OUTPUT_DIR/timeline_$TIMESTAMP.nsys-rep"
echo "========================================"

