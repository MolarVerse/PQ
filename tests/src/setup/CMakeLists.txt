set(source_files
    testSimulationBoxSetup.cpp
    testCelllistSetup.cpp
    testThermostatSetup.cpp
    testManostatSetup.cpp
    testResetKineticsSetup.cpp
    testPotentialSetup.cpp
    testIntegratorSetup.cpp
    testConstraintsSetup.cpp
    testForceFieldSetup.cpp
    testIntraNonBondedSetup.cpp
    testQMSetup.cpp
    testQMSetupAse.cpp
    testRandomNumberGeneratorSetup.cpp
    testOptimizerSetup.cpp
    testHybridSetup.cpp
    testOutputFilesSetup.cpp
    testRingPolymerSetup.cpp
    testWaterModelSetup.cpp
    testCVSetup.cpp
)

foreach(source_file ${source_files})
    get_filename_component(test_name ${source_file} NAME_WE)
    add_executable(${test_name} ${source_file})
    target_include_directories(${test_name}
        PRIVATE
        ${PROJECT_SOURCE_DIR}/tests/include/setup
        ${PROJECT_SOURCE_DIR}/tests/include/macros
        ${PROJECT_SOURCE_DIR}/tests/include/output
    )
    target_link_libraries(${test_name}
        PRIVATE
        setup
        gtest
        gmock
        pq_test_main
        testUtils
    )
    add_test_with_gcda_cleanup(${test_name} ${test_name})
    target_precompile_headers(${test_name}
        REUSE_FROM pq_test_pch
    )

    set_property(TEST ${test_name} PROPERTY LABELS setup)
endforeach()

if(${BUILD_WITH_GCOVR})
    include(CodeCoverage)
    setup_target_for_coverage_gcovr_html(
        NAME coverage_setup
        EXCLUDE ${EXCLUDE_FOR_GCOVR}

        # DEPENDENCIES ${CMAKE_BUILD_DIR}/src/setup
        EXECUTABLE "ctest"
        EXECUTABLE_ARGS "-L;setup"
        OUTPUT_PATH "coverage"
    )
endif()

if(BUILD_WITH_PYTHON_BINDINGS)
    add_definitions(-DPYTHON_ENABLED)
endif()

# Static and Singularity builds reject 'qm_script', so bundled scripts are not
# looked up there.
if(NOT BUILD_SHARED_LIBS OR BUILD_WITH_SINGULARITY)
    target_compile_definitions(testQMSetup PRIVATE PQ_TEST_NO_BUNDLED_SCRIPTS)
endif()
