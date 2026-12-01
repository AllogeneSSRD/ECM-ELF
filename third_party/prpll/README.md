# PRPLL CUDA planning sources

This snapshot comes from PRPLL commit `6dd3d86112bc40f74fb4d280b830eae5c847b07d` and retains the upstream GPL-3.0 license and source notices. The Stage1 build links the CUDA planning library with a separate C++20 target. The upstream command-line entry point and standalone experiments are excluded.

The local bridge in `src/ecm/stage1/cuda/ntt/prpll_builtin.inc` builds FFT3161 kernels and constant tables and records four Edwards arithmetic phases. The upstream GPU and CUDA shim carry the entry point and capture hooks. Upstream console logging is suppressed for the embedded target.
