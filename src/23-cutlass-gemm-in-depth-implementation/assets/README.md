# Chapter 23 Assets

This directory contains diagrams and figures for Chapter 23: CUTLASS GEMM In-Depth Implementation.

## Required Figures

### Performance Diagrams

1. **figure_23_1_performance_evolution.png**
   - Type: Line chart
   - Content: Performance evolution from V0 to V7
   - X-axis: GEMM version (V0-V7)
   - Y-axis: Performance (TFLOPS)
   - Shows progressive performance improvement

2. **figure_23_2_roofline_model.png**
   - Type: Roofline diagram
   - Content: Different GEMM versions plotted on Roofline Model
   - Shows transition from memory-bound to compute-bound

### Architecture Diagrams

3. **figure_23_3_tiling_strategy.png**
   - Type: Schematic diagram
   - Content: Block Tiling, Warp Tiling, Thread Tiling visualization
   - Shows hierarchical tiling structure

4. **figure_23_4_double_buffering.png**
   - Type: Timeline diagram
   - Content: Double buffering pipeline timing
   - Shows overlap of data loading and computation

5. **figure_23_5_warp_specialization.png**
   - Type: Architecture diagram
   - Content: Producer-Consumer warp specialization
   - Shows data flow between producer and consumer warps

6. **figure_23_6_mainloop_dataflow.png**
   - Type: Data flow diagram
   - Content: TMA → Shared Memory → WGMMA → Register File
   - Shows complete mainloop data path

7. **figure_23_7_epilogue_dataflow.png**
   - Type: Data flow diagram
   - Content: Register File → Epilogue Operations → Global Memory
   - Shows epilogue processing pipeline

### Performance Tables

8. **table_23_1_version_comparison.md**
   - Type: Performance comparison table
   - Content: V0-V7 performance metrics
   - Columns: Version, Time, TFLOPS, Efficiency, Occupancy, Bandwidth

9. **table_23_2_optimization_impact.md**
   - Type: Optimization impact table
   - Content: Performance impact of each optimization technique
   - Columns: Optimization, Speedup, Efficiency Gain, Key Benefit

10. **table_23_3_matrix_size_performance.md**
    - Type: Performance vs matrix size table
    - Content: Performance for different matrix sizes
    - Columns: M, N, K, Time, TFLOPS, Efficiency

## Diagram Descriptions

### Figure 23.1: Performance Evolution

```
Performance (TFLOPS)
2000 |                                              * V7 (1900)
     |                                          * V6 (1800)
1500 |                                      * V5 (1700)
     |                                  * V4 (1500)
1000 |                          * V3 (1200)
     |                  * V2 (900)
 500 |          * V1 (600)
     |  * V0 (200)
   0 +--------------------------------------------------
      V0   V1   V2   V3   V4   V5   V6   V7
```

### Figure 23.3: Tiling Strategy

```
+-----------------------------------+
|         Block Tile (128x128)      |
|  +-------------+  +-------------+ |
|  | Warp Tile   |  | Warp Tile   | |
|  | (64x64)     |  | (64x64)     | |
|  |  +--+  +--+ |  |  +--+  +--+ | |
|  |  |TT|  |TT| |  |  |TT|  |TT| | |
|  |  +--+  +--+ |  |  +--+  +--+ | |
|  +-------------+  +-------------+ |
|  +-------------+  +-------------+ |
|  | Warp Tile   |  | Warp Tile   | |
|  | (64x64)     |  | (64x64)     | |
|  +-------------+  +-------------+ |
+-----------------------------------+

TT = Thread Tile (8x8)
```

### Figure 23.4: Double Buffering

```
Time →
Buffer 0: [Load 0] [Compute 0]     [Load 2]     [Compute 2]
Buffer 1:          [Load 1]     [Compute 1]     [Load 3]
          ↑        ↑            ↑               ↑
          Start    Overlap      Overlap         Overlap
```

## Notes

- All diagrams should be created in high resolution (at least 1920x1080)
- Use consistent color scheme across all diagrams
- Include clear labels and legends
- Ensure diagrams are readable when printed in grayscale
- Save in PNG format for raster images, SVG for vector graphics

## Tools for Creating Diagrams

- **Performance charts**: Python (matplotlib), Excel, or Google Sheets
- **Architecture diagrams**: draw.io, Lucidchart, or PowerPoint
- **Timeline diagrams**: draw.io or specialized timeline tools
- **Tables**: Markdown tables (already in text format)

