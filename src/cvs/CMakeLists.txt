add_library(cvs
    cv/collectiveVariable.cpp
    cv/distanceCV.cpp
    cv/angleCV.cpp
    cv/dihedralCV.cpp
    cv/gyrationRadiusCV.cpp
    cv/differenceCV.cpp
    cv/vectorAngleCV.cpp
    cv/planeAngleCV.cpp
    
    cvInfo/cvRestrictions.cpp
    cvInfo/cvValueInfo.cpp
    cvInfo/cvSpecManager.cpp
    
    bias/harmonicBias.cpp
    bias/biasFactory.cpp
    bias/biasSpec.cpp
    bias/biasManager.cpp
    cvInfo/cvSettings.cpp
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
