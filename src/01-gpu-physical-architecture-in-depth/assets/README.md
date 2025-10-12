# Chapter 01 Assets

This directory contains images and diagrams for Chapter 01: GPU Physical Architecture In-Depth.

## Required Diagrams

Based on the chapter content, the following diagrams need to be created:

### images/
- `hopper_h100_chip_layout.png` - Hopper H100 chip layout showing GPC, TPC, SM distribution
- `sm_internal_structure.png` - SM internal structure with CUDA Cores, Tensor Cores, etc.
- `memory_hierarchy_layout.png` - Memory hierarchy physical layout (Register → L1 → L2 → HBM)
- `sm_to_hbm_access_path.png` - Data access path from SM to HBM

### diagrams/
- `hopper_h100_chip_layout.mermaid` - Source file for chip layout diagram
- `sm_internal_structure.mermaid` - Source file for SM structure diagram
- `memory_hierarchy_layout.mermaid` - Source file for memory hierarchy diagram
- `sm_to_hbm_access_path.mermaid` - Source file for data access path diagram

## Diagram Specifications

All diagrams should:
- Be clear and easy to understand
- Include proper labels and annotations
- Show component quantities and capacities where relevant
- Follow consistent visual style
- Be optimized for web viewing

## References

- NVIDIA Hopper Architecture Whitepaper
- NVIDIA Developer Documentation
- Official NVIDIA architecture diagrams (for reference, not copying)
