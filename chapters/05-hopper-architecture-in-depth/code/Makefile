# Makefile for Chapter 05 Code Examples
# Hopper Architecture In-Depth

# Compiler and flags
NVCC = nvcc
ARCH = sm_90
CXXFLAGS = -std=c++17
OPTFLAGS = -O3
DEBUGFLAGS = -g -G -lineinfo
INCLUDES = 
LIBS = 

# Targets
TARGETS = query_hopper \
          tensor_core_wmma \
          cluster_demo \
          async_barrier

# Default target
all: $(TARGETS)

# Individual targets
query_hopper: 01_query_hopper_features.cu
	$(NVCC) -arch=$(ARCH) $(OPTFLAGS) -o $@ $<

tensor_core_wmma: 02_tensor_core_wmma.cu
	$(NVCC) -arch=$(ARCH) $(OPTFLAGS) -o $@ $<

cluster_demo: 03_thread_block_cluster.cu
	$(NVCC) -arch=$(ARCH) $(CXXFLAGS) $(OPTFLAGS) -o $@ $<

async_barrier: 04_async_barrier_demo.cu
	$(NVCC) -arch=$(ARCH) $(CXXFLAGS) $(OPTFLAGS) -o $@ $<

# Debug builds
debug: OPTFLAGS = $(DEBUGFLAGS)
debug: $(TARGETS)

# Clean
clean:
	rm -f $(TARGETS) *.o

# Run all examples
run: all
	@echo "========================================="
	@echo "Running all Chapter 05 examples"
	@echo "========================================="
	@echo ""
	@echo "1. Query Hopper Features"
	@echo "-----------------------------------------"
	./query_hopper
	@echo ""
	@echo "2. Tensor Core WMMA Demo"
	@echo "-----------------------------------------"
	./tensor_core_wmma
	@echo ""
	@echo "3. Thread Block Cluster Demo"
	@echo "-----------------------------------------"
	./cluster_demo
	@echo ""
	@echo "4. Asynchronous Barrier Demo"
	@echo "-----------------------------------------"
	./async_barrier
	@echo ""
	@echo "========================================="
	@echo "All examples completed!"
	@echo "========================================="

# Check CUDA installation
check:
	@echo "Checking CUDA installation..."
	@which nvcc > /dev/null && echo "✓ nvcc found: $$(which nvcc)" || echo "✗ nvcc not found"
	@nvcc --version 2>/dev/null || echo "✗ Cannot run nvcc"
	@echo ""
	@echo "Checking GPU..."
	@nvidia-smi -L 2>/dev/null || echo "✗ No NVIDIA GPU found"
	@echo ""
	@echo "Checking compute capability..."
	@nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || echo "✗ Cannot query GPU"

# Help
help:
	@echo "Chapter 05 Code Examples - Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  all              - Build all examples (default)"
	@echo "  query_hopper     - Build GPU feature query tool"
	@echo "  tensor_core_wmma - Build Tensor Core WMMA demo"
	@echo "  cluster_demo     - Build Thread Block Cluster demo"
	@echo "  async_barrier    - Build Asynchronous Barrier demo"
	@echo "  debug            - Build all with debug symbols"
	@echo "  clean            - Remove all built files"
	@echo "  run              - Build and run all examples"
	@echo "  check            - Check CUDA installation and GPU"
	@echo "  help             - Show this help message"
	@echo ""
	@echo "Requirements:"
	@echo "  - CUDA Toolkit 11.8 or higher"
	@echo "  - Hopper GPU (Compute Capability 9.0) for full features"
	@echo "  - C++17 compatible compiler"
	@echo ""
	@echo "Examples:"
	@echo "  make              # Build all examples"
	@echo "  make run          # Build and run all examples"
	@echo "  make check        # Check environment"
	@echo "  make clean        # Clean build artifacts"

.PHONY: all debug clean run check help

