
add_library(cvFileReader
    cvFileReader.cpp
    cvSection.cpp
    biasSection.cpp
    utils.cpp
    cvFileFinalizer.cpp
    cvFileAtomsSection.cpp
    cvFileMassWeightedSection.cpp
    cvFileCvsSection.cpp
    rawCvSpecManager.cpp
)

target_include_directories(cvFileReader
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(cvFileReader
    PUBLIC
    commonInput
    settings
    cvs
    PRIVATE
    inputFileParser
)

install(TARGETS cvFileReader
    DESTINATION lib
)

target_precompile_headers(cvFileReader REUSE_FROM pq_pch)
