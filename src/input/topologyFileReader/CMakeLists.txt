
add_library(topologyFileReader
    topologyReader.cpp
    shakeSection.cpp
    bondSection.cpp
    angleSection.cpp
    dihedralSection.cpp
    improperDihedralSection.cpp
    jCouplingSection.cpp
    distanceConstraintsSection.cpp

    topologyFileForceFieldSection.cpp
    topologyFileConstraintsSection.cpp
)

target_include_directories(topologyFileReader
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/input/topologyFileReader
)

target_link_libraries(topologyFileReader
    PUBLIC
    forceField
    constraints
    engine
    commonInput
)

install(TARGETS topologyFileReader
    DESTINATION lib
)

target_precompile_headers(topologyFileReader REUSE_FROM pq_pch)
