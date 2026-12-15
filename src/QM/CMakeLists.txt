add_library(QM
    qmRunner.cpp
)

target_include_directories(QM
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/QM
)

target_link_libraries(QM
    PUBLIC
    config_headers
    molsys
    settings
    utilities
    physicalData
    exceptions
    virial
)

if(BUILD_SHARED_LIBS)
    set(BUILD_STATIC "OFF")
else()
    set(BUILD_STATIC "ON")
endif()

install(TARGETS QM
    DESTINATION lib
)

add_subdirectory(external)

if(BUILD_WITH_ASE)
    add_subdirectory(ase)
    add_subdirectory(symmetrix)
endif()
