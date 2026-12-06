
add_library(commonInput
    beginEndReader.cpp
    beginEndSection.cpp
)

target_include_directories(commonInput
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(commonInput
    PUBLIC
    utilities
    output
)

install(TARGETS commonInput
    DESTINATION lib
)

target_precompile_headers(commonInput REUSE_FROM pq_pch)
