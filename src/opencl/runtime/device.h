#pragma once

namespace ecm_opencl {
// Select a flattened device index. Listing also validates it against the current devices.
bool configure_device_index(int device_index, bool print_devices);
bool configure_first_amd_gpu(bool print_devices);
} // namespace ecm_opencl
