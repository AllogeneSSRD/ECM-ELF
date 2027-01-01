#include "device.h"

#include "ecm/application/configuration/runtime.h"
#include <CL/cl.h>

#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>
#include <vector>

namespace ecm_opencl {
namespace {
struct DeviceScan {
    int count = 0;
    int first_amd_gpu = -1;
};

bool is_amd_gpu(std::string platform, std::string device) {
    const auto lower = [](unsigned char c) { return static_cast<char>(std::tolower(c)); };
    std::transform(platform.begin(), platform.end(), platform.begin(), lower);
    std::transform(device.begin(), device.end(), device.begin(), lower);
    return platform.find("amd") != std::string::npos || device.find("amd") != std::string::npos ||
           device.find("gfx") != std::string::npos || device.find("radeon") != std::string::npos;
}

// The AMD diagnostic tools stop their listing at the selected device.
DeviceScan scan_devices(bool print_devices, bool stop_at_amd) {
    DeviceScan scan;
    cl_uint num_platforms = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &num_platforms);
    if (err != CL_SUCCESS || num_platforms == 0) {
        if (print_devices)
            std::cerr << "No OpenCL platforms found." << std::endl;
        return scan;
    }

    std::vector<cl_platform_id> platforms(num_platforms);
    err = clGetPlatformIDs(num_platforms, platforms.data(), nullptr);
    if (err != CL_SUCCESS) {
        if (print_devices)
            std::cerr << "Failed to enumerate OpenCL platforms, err=" << err << std::endl;
        return scan;
    }

    if (print_devices)
        std::cout << "Available OpenCL devices:" << std::endl;
    for (cl_uint i = 0; i < num_platforms; i++) {
        char pname[1024] = {0};
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, sizeof(pname), pname, nullptr);

        cl_uint num_devices = 0;
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 0, nullptr, &num_devices);
        if (err == CL_DEVICE_NOT_FOUND || num_devices == 0)
            continue;
        if (err != CL_SUCCESS)
            continue;

        std::vector<cl_device_id> devices(num_devices);
        err =
            clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, num_devices, devices.data(), nullptr);
        if (err != CL_SUCCESS)
            continue;

        for (cl_uint j = 0; j < num_devices; j++) {
            char dname[1024] = {0};
            char dver[256] = {0};
            cl_device_type dtype = 0;
            clGetDeviceInfo(devices[j], CL_DEVICE_NAME, sizeof(dname), dname, nullptr);
            clGetDeviceInfo(devices[j], CL_DEVICE_VERSION, sizeof(dver), dver, nullptr);
            clGetDeviceInfo(devices[j], CL_DEVICE_TYPE, sizeof(dtype), &dtype, nullptr);
            const char* kind = (dtype & CL_DEVICE_TYPE_GPU)   ? "GPU"
                               : (dtype & CL_DEVICE_TYPE_CPU) ? "CPU"
                                                              : "OTHER";
            if (print_devices) {
                std::cout << "  [" << scan.count << "] " << pname << " | " << dname << " | " << kind
                          << " | " << dver << std::endl;
            }

            const int index = scan.count++;
            if (stop_at_amd && (dtype & CL_DEVICE_TYPE_GPU) && is_amd_gpu(pname, dname)) {
                scan.first_amd_gpu = index;
                return scan;
            }
        }
    }
    if (!stop_at_amd && !scan.count)
        std::cerr << "No OpenCL devices found." << std::endl;
    return scan;
}
} // namespace

bool configure_device_index(int device_index, bool print_devices) {
    if (print_devices) {
        const int count = scan_devices(true, false).count;
        if (count == 0)
            return false;
        if (device_index < 0 || device_index >= count) {
            std::cerr << "Invalid -d index: " << device_index << ", available range: [0, "
                      << (count - 1) << "]" << std::endl;
            return false;
        }
    }
    ecm_runtime_config().device_index = device_index;
    return true;
}

bool configure_first_amd_gpu(bool print_devices) {
    const int idx = scan_devices(print_devices, true).first_amd_gpu;
    if (idx < 0) {
        std::cerr << "No AMD GPU OpenCL device found." << std::endl;
        return false;
    }
    return configure_device_index(idx, false);
}
} // namespace ecm_opencl
