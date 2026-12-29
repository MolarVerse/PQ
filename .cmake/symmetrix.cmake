set(SYMMETRIX_TAG b907f04026f2dda4c43d66511a7c37db8a82a7d4)

include(FetchContent)
FetchContent_Declare(
    Symmetrix
    GIT_REPOSITORY https://github.com/wcwitt/symmetrix.git
    GIT_TAG ${SYMMETRIX_TAG}
    GIT_SUBMODULES ""
    PATCH_COMMAND git apply ${CMAKE_CURRENT_LIST_DIR}/symmetrix.patch
    UPDATE_DISCONNECTED TRUE
)
FetchContent_MakeAvailable(Symmetrix)

# FETCHCONTENT_SOURCE_DIR_SYMMETRIX and an older checkout skip the patch step
set(SYMMETRIX_DIR ${symmetrix_SOURCE_DIR}/symmetrix/source/cpp/mace_foundation)
if(NOT EXISTS ${SYMMETRIX_DIR}/cpu_preset.cpp)
    message(FATAL_ERROR "Apply .cmake/symmetrix.patch to ${symmetrix_SOURCE_DIR}, or delete it to fetch it again")
endif()

# PQ converts MACE models with Symmetrix's own code (src/QM/scripts/symmetrix_export.py)
configure_file(
    ${symmetrix_SOURCE_DIR}/symmetrix/source/symmetrix/extract_mace_data.py
    ${PROJECT_BINARY_DIR}/src/QM/scripts/symmetrix_extract_mace_data.py
    COPYONLY
)
install(
    FILES ${PROJECT_BINARY_DIR}/src/QM/scripts/symmetrix_extract_mace_data.py
    DESTINATION share/PQ/scripts
    COMPONENT qm-scripts
)
install(FILES ${symmetrix_SOURCE_DIR}/LICENSE DESTINATION share/PQ/symmetrix)

# only the json header of the submodule, not its 330 MB history
file(DOWNLOAD
    https://github.com/nlohmann/json/releases/download/v3.12.0/json.hpp
    ${symmetrix_SOURCE_DIR}/libsymmetrix/external/json/single_include/nlohmann/json.hpp
    EXPECTED_HASH SHA256=aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63
)

# the neighbor list without the Python module, plus the GPU or the CPU evaluator below
add_library(symmetrix_foundation STATIC ${SYMMETRIX_DIR}/bindings.cpp)
target_include_directories(symmetrix_foundation SYSTEM PUBLIC
    ${symmetrix_SOURCE_DIR}/symmetrix/source/cpp
    ${symmetrix_SOURCE_DIR}/libsymmetrix/source
)
target_compile_definitions(symmetrix_foundation PRIVATE SYMMETRIX_NO_PYTHON)
set_target_properties(symmetrix_foundation PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# clang caps fold expression nesting at 256, the Symmetrix tables need 413+
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(symmetrix_foundation PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-fbracket-depth=2048>
    )
endif()

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(symmetrix_foundation PRIVATE OpenMP::OpenMP_CXX)
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    # like Symmetrix: the GPUs of this machine, all major ones without a GPU
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        execute_process(COMMAND nvidia-smi -L RESULT_VARIABLE nvidiaSmiResult OUTPUT_QUIET ERROR_QUIET)
        if(nvidiaSmiResult EQUAL 0)
            set(CMAKE_CUDA_ARCHITECTURES native)
        else()
            set(CMAKE_CUDA_ARCHITECTURES all-major)
        endif()
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    target_sources(symmetrix_foundation PRIVATE ${SYMMETRIX_DIR}/cuda.cu)
    target_compile_options(symmetrix_foundation PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    )
    set_target_properties(symmetrix_foundation PROPERTIES
        CUDA_STANDARD 20
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    )
    target_link_libraries(symmetrix_foundation PUBLIC CUDA::cudart CUDA::cublas)
    add_definitions(-DWITH_SYMMETRIX_CUDA)
    message(STATUS "mace_mode = ultrafast: Symmetrix on the GPU (CUDA)")
else()
    # the kernels of each of the 8 presets (mace_foundation_tables.hpp) compile in parallel
    target_sources(symmetrix_foundation PRIVATE ${SYMMETRIX_DIR}/cpu.cpp)
    foreach(preset RANGE 7)
        set(source ${symmetrix_BINARY_DIR}/cpu_preset_${preset}.cpp)
        file(CONFIGURE OUTPUT ${source} CONTENT
            "#define SYMMETRIX_PRESET ${preset}\n#include \"mace_foundation/cpu_preset.cpp\"\n"
        )
        target_sources(symmetrix_foundation PRIVATE ${source})
    endforeach()
    message(STATUS "mace_mode = ultrafast: Symmetrix on the CPU, no CUDA compiler found")
endif()
