# Shared native OpenCL NTT and Stage2 operators.
get_filename_component(_ocl_repo "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
if(NOT TARGET ecm_opencl_ntt)
    add_library(ecm_opencl_ntt STATIC
        "${_ocl_repo}/src/opencl/ntt/runtime.cpp"
        "${_ocl_repo}/src/opencl/ntt/mersenne.cpp")
    target_include_directories(ecm_opencl_ntt PRIVATE "${_ocl_repo}/include")
    add_library(ecm_opencl_stage2_ops STATIC
        "${_ocl_repo}/src/opencl/stage2/polynomial.cpp"
        "${_ocl_repo}/src/opencl/stage2/arithmetic.cpp"
        "${_ocl_repo}/src/opencl/stage2/tree.cpp"
        "${_ocl_repo}/src/opencl/stage2/points.cpp")
    target_link_libraries(ecm_opencl_stage2_ops PUBLIC ecm_opencl_ntt)
    foreach(_target ecm_opencl_ntt ecm_opencl_stage2_ops)
        target_compile_features(${_target} PUBLIC cxx_std_17)
        target_include_directories(${_target} PUBLIC "${_ocl_repo}/src")
        target_link_libraries(${_target} PRIVATE OpenCL::OpenCL)
        target_compile_definitions(${_target} PRIVATE CL_TARGET_OPENCL_VERSION=120)
        if(MSVC)
            target_compile_options(${_target} PRIVATE /O2 /utf-8)
        endif()
    endforeach()
endif()
