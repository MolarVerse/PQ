add_library(utilities
    executablePath.cpp
    stringUtilities.cpp
    mathUtilities.cpp
    strongTypes.cpp
    systemMemory.cpp
    terminalProgressBar.cpp
    indexSelection.cpp
)

target_include_directories(utilities
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include/utilities
    ${PROJECT_SOURCE_DIR}/external/progressbar/include
    ${PROJECT_SOURCE_DIR}/include/enums
)

target_link_libraries(utilities
    PUBLIC
    linearAlgebra
    exceptions
    mstd
    units
)

install(TARGETS utilities
    DESTINATION lib
)

find_package(Threads REQUIRED)

add_library(serialWorker
    serialWorker.cpp
)

target_include_directories(serialWorker
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/utilities
)

target_link_libraries(serialWorker
    PUBLIC
    Threads::Threads
    mstd
)

install(TARGETS serialWorker
    DESTINATION lib
)

add_library(interrupt
    interrupt.cpp
)

target_include_directories(interrupt
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include/utilities
)

if(BUILD_WITH_PYTHON_BINDINGS)
    add_definitions(-DPYTHON_ENABLED)

    target_link_libraries(interrupt
        PUBLIC
        pq_python
    )
endif()


if(BUILD_WITH_PYBIND11)
    target_link_libraries(interrupt
        PRIVATE
        pybind11::embed
    )
endif()

install(TARGETS interrupt
    DESTINATION lib
)

if(BUILD_WITH_PYBIND11)
    add_library(embeddedPython
        embeddedPython.cpp
    )

    target_include_directories(embeddedPython
        PUBLIC
        ${PROJECT_SOURCE_DIR}/include/utilities
    )

    target_compile_definitions(embeddedPython
        PRIVATE
        PQ_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}"
    )

    target_link_libraries(embeddedPython
        PUBLIC
        pybind11::embed
        PRIVATE
        interrupt
        utilities
    )

    install(TARGETS embeddedPython
        DESTINATION lib
    )
endif()
