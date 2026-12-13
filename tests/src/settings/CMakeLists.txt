set(source_files
    testHybridSettings.cpp
    testPotentialSettings.cpp
    testQMSettings.cpp
    testSettings.cpp
    testExternalQMScripts.cpp
    testOutputFileSettings.cpp
    testThermostatSettings.cpp
    testManostatSettings.cpp
    testConstraintSettings.cpp
    testFileSettings.cpp
    testConvergenceSettings.cpp
    testHessianSettings.cpp
    testWaterModelSettings.cpp
    testReferenceSettings.cpp
    testSetting.cpp
    testSettingsBuilder.cpp
    testOptimizerSettings.cpp
    testUnitSettings.cpp
    testGeneralSettings.cpp
)

foreach(source_file ${source_files})
    get_filename_component(test_name ${source_file} NAME_WE)
    add_executable(${test_name} ${source_file})
    target_include_directories(${test_name}
        PRIVATE
        ${PROJECT_SOURCE_DIR}/tests/include/macros
    )
    target_link_libraries(${test_name}
        PRIVATE
        settings
        gtest
        gmock
        pq_test_main
    )
    add_test_with_gcda_cleanup(${test_name} ${test_name})
    target_precompile_headers(${test_name} REUSE_FROM pq_test_pch)
    target_link_libraries(${test_name} PRIVATE pq_test_pch)

    set_property(TEST ${test_name} PROPERTY LABELS settings)
endforeach()

target_include_directories(testExternalQMScripts
    PRIVATE
    ${PROJECT_SOURCE_DIR}/apps
)

if(${BUILD_WITH_GCOVR})
    include(CodeCoverage)
    setup_target_for_coverage_gcovr_html(
        NAME coverage_settings
        EXCLUDE ${EXCLUDE_FOR_GCOVR}

        # DEPENDENCIES ${CMAKE_BUILD_DIR}/src/settings
        EXECUTABLE "ctest"
        EXECUTABLE_ARGS "-L;settings"
        OUTPUT_PATH "coverage"
    )
endif()
