#include <CL/cl.h>
#include "opencl/runtime/cgbn_opencl.h"
#include "opencl_low_risk_tests.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#define CHECK_CL(err, msg)                                                                         \
    if (err != CL_SUCCESS) {                                                                       \
        std::cerr << msg << " Error: " << err << std::endl;                                        \
        exit(EXIT_FAILURE);                                                                        \
    }

namespace {
// Print device information.
void print_device_info(cl_device_id device) {
    cl_int err;

    char buffer[1024];

    // Device name
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(buffer), buffer, NULL);
    std::cout << "    Device Name: " << buffer << std::endl;

    // Device type
    cl_device_type devType;
    clGetDeviceInfo(device, CL_DEVICE_TYPE, sizeof(devType), &devType, NULL);
    std::cout << "    Device Type: "
              << ((devType & CL_DEVICE_TYPE_GPU)   ? "GPU"
                  : (devType & CL_DEVICE_TYPE_CPU) ? "CPU"
                                                   : "Other")
              << std::endl;

    // Compute unit count
    cl_uint computeUnits;
    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(computeUnits), &computeUnits, NULL);
    std::cout << "    Compute Units: " << computeUnits << std::endl;

    // Max frequency
    cl_uint freq;
    clGetDeviceInfo(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(freq), &freq, NULL);
    std::cout << "    Clock Frequency: " << freq << " MHz" << std::endl;

    // Work-group dimensions
    cl_uint dims;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS, sizeof(dims), &dims, NULL);
    std::cout << "    Work Item Dimensions: " << dims << std::endl;

    // Max work-item sizes per dimension
    std::vector<size_t> sizes(dims);
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(size_t) * dims, sizes.data(),
                    NULL);

    std::cout << "    Max Work Item Sizes: ";
    for (auto s : sizes)
        std::cout << s << " ";
    std::cout << std::endl;

    // Max work-group size
    size_t wgSize;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wgSize), &wgSize, NULL);
    std::cout << "    Max Work Group Size: " << wgSize << std::endl;

    // Global memory
    cl_ulong globalMem;
    clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(globalMem), &globalMem, NULL);
    std::cout << "    Global Memory: " << globalMem / (1024 * 1024) << " MB" << std::endl;

    // Local memory
    cl_ulong localMem;
    clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(localMem), &localMem, NULL);
    std::cout << "    Local Memory: " << localMem << " Bytes" << std::endl;
}

// Main probe function.
void probe_platforms() {
    cl_uint numPlatforms;
    cl_int err = clGetPlatformIDs(0, NULL, &numPlatforms);
    CHECK_CL(err, "Failed to get platform count");

    std::vector<cl_platform_id> platforms(numPlatforms);
    err = clGetPlatformIDs(numPlatforms, platforms.data(), NULL);
    CHECK_CL(err, "Failed to get platforms");

    std::cout << "Number of platforms: " << numPlatforms << std::endl;

    for (cl_uint i = 0; i < numPlatforms; i++) {
        char buffer[1024];

        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME, sizeof(buffer), buffer, NULL);

        std::cout << "\nPlatform " << i << ": " << buffer << std::endl;

        // Enumerate devices
        cl_uint numDevices;
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 0, NULL, &numDevices);
        CHECK_CL(err, "Failed to get device count");

        std::vector<cl_device_id> devices(numDevices);
        err = clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, numDevices, devices.data(), NULL);
        CHECK_CL(err, "Failed to get devices");

        for (cl_uint j = 0; j < numDevices; j++) {
            std::cout << "\n  Device " << j << ":\n";
            print_device_info(devices[j]);
        }
    }
}

} // namespace

int main() {
    probe_platforms();

    bool ok = runOpenClLowRiskOperatorTests();
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
