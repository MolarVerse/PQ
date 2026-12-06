set(source_files
    testExecutablePath.cpp
    testStringUtilities.cpp
    testIndexList.cpp
    testMathUtilities.cpp
    testCollectionUtilities.cpp
    testProgressbar.cpp
    testInterrupt.cpp
    testSerialWorker.cpp
    testSystemMemory.cpp
)

if(BUILD_WITH_PYBIND11)
    list(APPEND source_files testEmbeddedPython.cpp)
endif()

foreach(source_file ${source_files})
    get_filename_component(test_name ${source_file} NAME_WE)
    add_executable(${test_name} ${source_file})
    target_include_directories(${test_name}
        PRIVATE
        ${PROJECT_SOURCE_DIR}/tests/include/utilities
        ${PROJECT_SOURCE_DIR}/tests/include/macros
        PRIVATE
        ${PROJECT_SOURCE_DIR}/external/progressbar/include
    )
    target_link_libraries(${test_name}
        PRIVATE
        utilities
        gtest
        gmock
        pq_test_main
    )
    add_test_with_gcda_cleanup(${test_name} ${test_name})
    target_precompile_headers(${test_name} REUSE_FROM pq_test_pch)
    target_link_libraries(${test_name} PRIVATE pq_test_pch)
    set_property(TEST ${test_name} PROPERTY LABELS utilties)
endforeach()

target_link_libraries(testInterrupt PRIVATE interrupt)

if(BUILD_WITH_PYBIND11)
    target_link_libraries(testEmbeddedPython PRIVATE embeddedPython interrupt)
    target_compile_definitions(testEmbeddedPython
        PRIVATE
        PQ_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}"
    )
endif()
target_link_libraries(testSerialWorker PRIVATE serialWorker)
target_link_libraries(testMathUtilities PRIVATE config_headers)

target_include_directories(testProgressbar
    PRIVATE
    ${PROJECT_SOURCE_DIR}/external/progressbar/include
)

if(${BUILD_WITH_GCOVR})
    include(CodeCoverage)
    setup_target_for_coverage_gcovr_html(
        NAME coverage_utilties
        EXCLUDE ${EXCLUDE_FOR_GCOVR}

        # DEPENDENCIES ${CMAKE_BUILD_DIR}/src/utilties
        EXECUTABLE "ctest"
        EXECUTABLE_ARGS "-L;utilties"
        OUTPUT_PATH "coverage"
    )
endif()
