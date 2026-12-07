set(source_files
    testRestartFileReader.cpp
    testMoldescriptorReader.cpp
    testGuffDatReader.cpp
    testInputFileReader.cpp
    testInputValidation.cpp
    testIntraNonBondedReader.cpp
    testMShakeReader.cpp
    testRingPolymerRestartFileReader.cpp
)

foreach(source_file ${source_files})
    get_filename_component(test_name ${source_file} NAME_WE)
    add_executable(${test_name} ${source_file})
    target_include_directories(${test_name}
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/include/input/
        ${PROJECT_SOURCE_DIR}/tests/include/input
        ${PROJECT_SOURCE_DIR}/tests/include/macros
    )
    target_link_libraries(${test_name}
        PRIVATE
        PQ_input
        restartFileReader
        ringPolymerRestartFileReader
        potential
        engine
        gtest
        gmock
        pq_test_main
        testUtils
    )
    add_test_with_gcda_cleanup(${test_name} ${test_name})
    target_precompile_headers(${test_name} REUSE_FROM pq_test_pch)
    target_link_libraries(${test_name} PRIVATE pq_test_pch)

    set_property(TEST ${test_name} PROPERTY LABELS input)
endforeach()

if(${BUILD_WITH_GCOVR})
    include(CodeCoverage)
    setup_target_for_coverage_gcovr_html(
        NAME coverage_input
        EXCLUDE ${EXCLUDE_FOR_GCOVR}

        EXECUTABLE "ctest"
        EXECUTABLE_ARGS "-L;input"
        OUTPUT_PATH "coverage"
    )
endif()

add_subdirectory(common)
add_subdirectory(inputFileParsing)
add_subdirectory(topologyReader)
add_subdirectory(parameterFileReader)
add_subdirectory(restartFileSection)
add_subdirectory(cvFileReader)
