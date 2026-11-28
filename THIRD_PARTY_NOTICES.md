# Third-Party Notices & License Boundaries

This repository (`rtx3080-cuda135-kernels`) is licensed under the **MIT License** (see `LICENSE`) for all first-party CUDA kernels, C++ host code, CMake build files, and scripts.

## Integrated Git Submodule: `third_party/gpu-unlock`

- **Repository**: https://github.com/zapabob/gpu-unlock (upstream: `Zagitta/gpu-unlock`)
- **License**: **GPL-2.0-only** (Linux kernel module & packaging; NVIDIA firmware artifacts remain under NVIDIA's own terms)
- **Boundary**: `third_party/gpu-unlock` is included strictly as an independent Git submodule and is **not** linked into or compiled together with the MIT-licensed CUDA 13.5 user-space kernels in `src/`.
- Users who build or distribute the `gpu-unlock` Linux kernel module must comply with **GPL-2.0-only** and the notices inside `third_party/gpu-unlock/licenses/` and `third_party/gpu-unlock/firmware/NOTICE.md`.
