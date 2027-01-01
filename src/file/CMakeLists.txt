add_library(file
    fileExtensions.cpp
    fileInfo.cpp
)

target_include_directories(file
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/file
)

target_link_libraries(file
    PUBLIC
    config_headers
)

install(TARGETS file
    DESTINATION ${CMAKE_INSTALL_PREFIX}/lib/
)
