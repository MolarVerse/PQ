add_library(symmetrixQM
    symmetrixMaceRunner.cpp
)

target_include_directories(symmetrixQM
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/QM/symmetrix
)

target_link_libraries(symmetrixQM
    PUBLIC
    QM
    symmetrix_foundation
    PRIVATE
    embeddedPython
    pybind11::embed
)

target_compile_definitions(symmetrixQM PRIVATE SYMMETRIX_TAG="${SYMMETRIX_TAG}")

install(TARGETS symmetrixQM
    DESTINATION lib
)
