"""Load the packaged NVRTC pair and run its PTX through the installed Windows driver."""
import argparse
import ctypes as C
import json
from pathlib import Path
import re


def checked(library, name, *args):
    result = getattr(library, name)(*args)
    if result:
        raise RuntimeError(f'{name} returned {result}')


def probe(folder, device, architecture):
    runtime, = folder.glob('nvrtc64_*_0.dll')
    builtins, = folder.glob('nvrtc-builtins64_*.dll')
    builtins_handle = C.WinDLL(str(builtins))  # Keep the matching DLL loaded for NVRTC.
    nvrtc = C.WinDLL(str(runtime))
    major, minor = C.c_int(), C.c_int()
    checked(nvrtc, 'nvrtcVersion', C.byref(major), C.byref(minor))
    program = C.c_void_p()
    checked(nvrtc, 'nvrtcCreateProgram', C.byref(program),
            b'extern "C" __global__ void ecm_nvrtc_probe() {}', b'ecm_nvrtc_probe.cu', 0, None, None)
    try:
        options = (C.c_char_p * 1)(f'--gpu-architecture=compute_{architecture}'.encode())
        checked(nvrtc, 'nvrtcCompileProgram', program, len(options), options)
        size = C.c_size_t()
        checked(nvrtc, 'nvrtcGetPTXSize', program, C.byref(size))
        ptx = C.create_string_buffer(size.value)
        checked(nvrtc, 'nvrtcGetPTX', program, ptx)
    finally:
        checked(nvrtc, 'nvrtcDestroyProgram', C.byref(program))

    driver = C.WinDLL('nvcuda.dll')
    driver_version, ordinal = C.c_int(), C.c_int()
    context, module, kernel = C.c_void_p(), C.c_void_p(), C.c_void_p()
    checked(driver, 'cuInit', 0)
    checked(driver, 'cuDriverGetVersion', C.byref(driver_version))
    checked(driver, 'cuDeviceGet', C.byref(ordinal), device)
    checked(driver, 'cuDevicePrimaryCtxRetain', C.byref(context), ordinal)
    try:
        checked(driver, 'cuCtxSetCurrent', context)
        checked(driver, 'cuModuleLoadData', C.byref(module), ptx)
        try:
            checked(driver, 'cuModuleGetFunction', C.byref(kernel), module, b'ecm_nvrtc_probe')
            checked(driver, 'cuLaunchKernel', kernel, 1, 1, 1, 1, 1, 1, 0, None, None, None)
            checked(driver, 'cuCtxSynchronize')
        finally:
            checked(driver, 'cuModuleUnload', module)
    finally:
        checked(driver, 'cuDevicePrimaryCtxRelease_v2', ordinal)
    return dict(runtime=runtime.name, builtins=builtins.name,
                nvrtc=f'{major.value}.{minor.value}', driver_api=driver_version.value,
                ptx=re.search(rb'(?m)^\.version ([^\r\n]+)', ptx.value)[1].decode(),
                architecture=f'compute_{architecture}', device=device, kernel='passed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--architecture', type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.package.resolve(strict=True), args.device, args.architecture)))


if __name__ == '__main__':
    main()
