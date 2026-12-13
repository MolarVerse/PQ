set(setup_source_files
    setupBase.cpp
    setup.cpp
    simulationBoxSetup.cpp
    celllistSetup.cpp
    thermostatSetup.cpp
    manostatSetup.cpp
    resetKineticsSetup.cpp
    potentialSetup.cpp
    constraintsSetup.cpp
    forceFieldSetup.cpp
    intraNonBondedSetup.cpp
    qmSetup.cpp
    hybridSetup.cpp
    ringPolymerSetup.cpp
    outputFilesSetup.cpp
    optimizerSetup.cpp
    randomNumberGeneratorSetup.cpp
    waterModelSetup.cpp
)

add_library(setup
    ${setup_source_files}
    cvSetup.cpp
)

target_include_directories(setup
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/setup
)

target_link_libraries(setup
    PUBLIC
    PQ_input
    topologyFileReader
    restartFileReader
    parameterFileReader
    ringPolymerRestartFileReader

    engine
    settings
    utilities
    output
    potential
    coulombPotential
    nonCoulombPotential
    maxwellBoltzmann
    optimization
    config_headers
    PRIVATE
    intraWater
    file
    cvFileReader
)

if(BUILD_WITH_MPI)
    target_link_libraries(setup
        PRIVATE
        PQ_mpi
    )
endif()

install(TARGETS setup
    DESTINATION lib
)
