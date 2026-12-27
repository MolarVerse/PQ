set(source_files
    testDistanceCV.cpp
    testAngleCV.cpp
    testDihedralCV.cpp
    testHarmonicBias.cpp
    testBiasFactory.cpp
    testBiasManager.cpp
    testCVSpec.cpp
    testCVRestrictions.cpp
    testCVForces.cpp
    testGyrationRadiusCV.cpp
    testCVCache.cpp
)

foreach(source_file ${source_files})
    get_filename_component(test_name ${source_file} NAME_WE)
    add_executable(${test_name} ${source_file})
    target_include_directories(${test_name}
        PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/tests/include/cvs
        ${PROJECT_SOURCE_DIR}/tests/include/macros
    )
    target_link_libraries(${test_name}
        PRIVATE
        cvs
        gtest
        gmock
        pq_test_main
    )
    add_test_with_gcda_cleanup(${test_name} ${test_name})
    target_precompile_headers(${test_name} REUSE_FROM pq_test_pch)
    target_link_libraries(${test_name} PRIVATE pq_test_pch)
    set_property(TEST ${test_name} PROPERTY LABELS cvs)
endforeach()
