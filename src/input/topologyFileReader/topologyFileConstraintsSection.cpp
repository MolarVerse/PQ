#include "topologyFileConstraintsSection.hpp"

#include <utility>

namespace input::topology
{
    /**
     * @brief Constructor for TopologyFileConstraintsSection class
     *
     * @param fileName Name of the topology file
     * @param simBox Reference to the simulation box
     * @param constraints Reference to the constraints
     */
    TopologyFileConstraintsSection::TopologyFileConstraintsSection(
        std::string               fileName,
        molsys::SimulationBox    &simBox,
        constraints::Constraints &constraints
    )
        : BeginEndSection<ExceptionType::TopologyError>(std::move(fileName)),
          _simulationBox(simBox),
          _constraints(constraints)
    {
    }
}   // namespace input::topology
