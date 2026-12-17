// Qwen4 CUDA dispatch on GB10. A split model can have stages on different cards.
#pragma once

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "strata/core/per_device_flag.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/sm120_series.hpp"
#include <cuda_runtime_api.h>
#endif

namespace strata::core {

inline bool gb10_q4_active() {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (!q4_opt_enabled() || !sm121_series() || qwen_defaults_026()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static PerDeviceFlag<> gb10;
    return gb10.get(dev, [](int d) {
        int major = 0, minor = 0;
        return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess &&
               is_sm121(major, minor);
    });
#else
    return false;
#endif
}

}  // namespace strata::core
