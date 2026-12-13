add_library(cvs
    cv/collectiveVariable.cpp
    cv/distanceCV.cpp
    cv/angleCV.cpp
    cv/dihedralCV.cpp
    
    bias/harmonicBias.cpp
    bias/biasFactory.cpp
    cv/cvUtils.cpp
    bias/biasSpec.cpp
    cv/cvSpec.cpp
    bias/biasManager.cpp
    bias/bias.cpp
)

target_include_directories(cvs
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(cvs
    PUBLIC
    molsys
    connectivity
    linearAlgebra
    utilities
    physicalData
    potential
    coulombPotential
    nonCoulombPotential
    settings
)

install(TARGETS cvs
    DESTINATION lib
)
