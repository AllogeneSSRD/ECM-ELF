#pragma once

#include <android/log.h>
#include <CL/cl.h>
#include <dlfcn.h>

#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#define LOG_TAG "ECM-OpenCL"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

struct OpenCLApi {
    void* lib = nullptr;
    decltype(&::clGetPlatformIDs) clGetPlatformIDs = nullptr;
    decltype(&::clGetPlatformInfo) clGetPlatformInfo = nullptr;
    decltype(&::clGetDeviceIDs) clGetDeviceIDs = nullptr;
    decltype(&::clGetDeviceInfo) clGetDeviceInfo = nullptr;
    decltype(&::clCreateContext) clCreateContext = nullptr;
    decltype(&::clReleaseContext) clReleaseContext = nullptr;
    decltype(&::clCreateCommandQueue) clCreateCommandQueue = nullptr;
    decltype(&::clReleaseCommandQueue) clReleaseCommandQueue = nullptr;
    decltype(&::clCreateBuffer) clCreateBuffer = nullptr;
    decltype(&::clReleaseMemObject) clReleaseMemObject = nullptr;
    decltype(&::clEnqueueWriteBuffer) clEnqueueWriteBuffer = nullptr;
    decltype(&::clEnqueueReadBuffer) clEnqueueReadBuffer = nullptr;
    decltype(&::clFinish) clFinish = nullptr;
    decltype(&::clCreateProgramWithSource) clCreateProgramWithSource = nullptr;
    decltype(&::clCreateProgramWithBinary) clCreateProgramWithBinary = nullptr;
    decltype(&::clBuildProgram) clBuildProgram = nullptr;
    decltype(&::clGetProgramInfo) clGetProgramInfo = nullptr;
    decltype(&::clGetProgramBuildInfo) clGetProgramBuildInfo = nullptr;
    decltype(&::clRetainProgram) clRetainProgram = nullptr;
    decltype(&::clReleaseProgram) clReleaseProgram = nullptr;
    decltype(&::clCreateKernel) clCreateKernel = nullptr;
    decltype(&::clSetKernelArg) clSetKernelArg = nullptr;
    decltype(&::clEnqueueNDRangeKernel) clEnqueueNDRangeKernel = nullptr;
    decltype(&::clReleaseKernel) clReleaseKernel = nullptr;
    decltype(&::clRetainContext) clRetainContext = nullptr;
    decltype(&::clRetainCommandQueue) clRetainCommandQueue = nullptr;
    decltype(&::clRetainMemObject) clRetainMemObject = nullptr;
    decltype(&::clGetMemObjectInfo) clGetMemObjectInfo = nullptr;
    decltype(&::clCompileProgram) clCompileProgram = nullptr;
    decltype(&::clLinkProgram) clLinkProgram = nullptr;
    decltype(&::clEnqueueCopyBuffer) clEnqueueCopyBuffer = nullptr;
    decltype(&::clEnqueueFillBuffer) clEnqueueFillBuffer = nullptr;
    decltype(&::clEnqueueMapBuffer) clEnqueueMapBuffer = nullptr;
    decltype(&::clEnqueueUnmapMemObject) clEnqueueUnmapMemObject = nullptr;
    decltype(&::clEnqueueMarkerWithWaitList) clEnqueueMarkerWithWaitList = nullptr;
    decltype(&::clFlush) clFlush = nullptr;
    decltype(&::clGetCommandQueueInfo) clGetCommandQueueInfo = nullptr;
    decltype(&::clGetEventInfo) clGetEventInfo = nullptr;
    decltype(&::clGetEventProfilingInfo) clGetEventProfilingInfo = nullptr;
    decltype(&::clGetExtensionFunctionAddressForPlatform) clGetExtensionFunctionAddressForPlatform = nullptr;
    decltype(&::clGetKernelArgInfo) clGetKernelArgInfo = nullptr;
    decltype(&::clGetKernelInfo) clGetKernelInfo = nullptr;
    decltype(&::clGetKernelWorkGroupInfo) clGetKernelWorkGroupInfo = nullptr;
    decltype(&::clReleaseEvent) clReleaseEvent = nullptr;
    decltype(&::clRetainEvent) clRetainEvent = nullptr;
    decltype(&::clWaitForEvents) clWaitForEvents = nullptr;
};

bool load_opencl_api(OpenCLApi& api, bool& own_lib, std::ostringstream& log);
bool load_opencl_ntt_api(OpenCLApi& api, std::ostringstream& log);
void unload_opencl_api(OpenCLApi& api, bool own_lib);

std::string query_platform_string(OpenCLApi& api, cl_platform_id plat, cl_uint param);
std::string query_device_string(OpenCLApi& api, cl_device_id dev, cl_uint param);
const char* cl_err_str(cl_int err);
bool collect_devices(
        OpenCLApi& api,
        cl_platform_id plat,
        cl_ulong dev_type,
        const char* label,
        std::vector<cl_device_id>& devices,
        std::ostringstream& out);
const char* device_type_str(cl_ulong type);

bool acquire_gpu_device(OpenCLApi& api, cl_device_id& dev, std::ostringstream& log);
bool create_context_queue(
        OpenCLApi& api,
        cl_device_id dev,
        cl_context& ctx,
        cl_command_queue& queue,
        std::ostringstream& log);
