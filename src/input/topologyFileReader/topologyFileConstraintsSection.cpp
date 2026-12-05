#include "topologyFileConstraintsSection.hpp"

#include <utility>

namespace input::topology
{
    /**
     * @brief Constructor for TopologyFileConstraintsSection class
     *
     * @param fileName Name of the topology file
     * @param simulationBox Reference to the simulation box
     * @param constraints Reference to the constraints
     */
    TopologyFileConstraintsSection::TopologyFileConstraintsSection(
        std::string               fileName,
        molsys::SimulationBox    &simulationBox,
        constraints::Constraints &constraints
    )
        : BeginEndSection<ExceptionType::TopologyError>(std::move(fileName)),
          _simulationBox(simulationBox),
          _constraints(constraints)
    {
    }
}   // namespace input::topology
