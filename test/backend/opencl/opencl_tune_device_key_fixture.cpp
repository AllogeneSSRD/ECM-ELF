#include "opencl/stage1/ntt/tune_device.h"

#include <cassert>

int main() {
    using ecm_opencl::ntt::DeviceInfo;
    using ecm_opencl_stage1::tune_device_key;

    DeviceInfo first;
    first.vendor_id = 0x10de;
    first.vendor = "NVIDIA Corporation";
    first.name = "NVIDIA GeForce RTX 4060 Laptop GPU";
    first.compute_units = 24;
    first.platform = "NVIDIA CUDA";
    first.driver = "610.88";
    first.version = "OpenCL 3.0 CUDA";
    first.global_bytes = 8ULL << 30;
    first.local_bytes = 48U << 10;
    first.max_work_group = 1024;
    const auto key = tune_device_key(first);

    auto second = first;
    second.index = 2;
    second.name = "  nvidia GeForce RTX 4060 Laptop GPU ";
    second.vendor = "NVIDIA";
    second.platform = "NVIDIA OpenCL";
    second.driver = "620.10";
    second.version = "OpenCL 3.0";
    second.global_bytes -= 256ULL << 20;
    second.local_bytes /= 2;
    second.max_work_group /= 2;
    assert(tune_device_key(second) == key);

    second = first;
    second.name = "NVIDIA GeForce RTX 4060";
    assert(tune_device_key(second) != key);
    second = first;
    second.vendor_id = 0x1002;
    assert(tune_device_key(second) != key);
    second = first;
    --second.compute_units;
    assert(tune_device_key(second) != key);
}
