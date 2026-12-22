# PRPLL CUDA planning sources

This snapshot comes from PRPLL commit `6dd3d86112bc40f74fb4d280b830eae5c847b07d` and retains the upstream GPL-3.0 license and source notices. The Stage1 build links the CUDA planning library with a separate C++20 target. The upstream command-line entry point and standalone experiments are excluded.

The embedded sources also include the NTT weight-table changes from [b621749](https://github.com/gwoltman/gpuowl/commit/b621749defea43d3c0c1279bd7d5639f1d75994f) in Gpu.cpp and the OpenCL kernels, and the read-only tail multiplier loads from [13f370c](https://github.com/gwoltman/gpuowl/commit/13f370c57729f420675b2fbba8e01a536d398570). Both GPU backends use the same kernel sources. The local tuning driver tests weight modes 0, 1 and 2. The kernels accept mode 3 as mode 2.

The local bridge in `src/cuda/stage1/ntt/prpll_builtin.inc` builds FFT3161 and FFT323161 kernels and constant tables and records four Edwards arithmetic phases. The upstream GPU and CUDA shim carry the entry point and capture hooks. Upstream console logging is suppressed for the embedded target.
