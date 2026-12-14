add_library(thermostat
    thermostat.cpp
    berendsenThermostat.cpp
    velocityRescalingThermostat.cpp
    langevinThermostat.cpp
    noseHooverChainThermostat.cpp
    noseHooverThermostat.cpp
    noseHooverMTKThermostat.cpp
)

target_include_directories(thermostat
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include/thermostat
)

target_link_libraries(thermostat
    PUBLIC
    molsys
    physicalData
    settings
    timings
    randomNumberGenerator
)

install(TARGETS thermostat
    DESTINATION lib
)
