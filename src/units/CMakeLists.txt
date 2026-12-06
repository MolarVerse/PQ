add_library(units
    temperature.cpp
)

target_include_directories(units
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(units
    PUBLIC
    mstd
    linearAlgebra
)

install(TARGETS units
    DESTINATION lib
)
