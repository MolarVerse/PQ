#include "topologyFileForceFieldSection.hpp"

#include <utility>

namespace input::topology
{
    /**
     * @brief Constructor for TopologyFileForceFieldSection
     *
     * @param fileName Name of the topology file
     * @param simBox Reference to the simulation box
     * @param forceField Reference to the force field
     */
    TopologyFileForceFieldSection::TopologyFileForceFieldSection(
        std::string            fileName,
        molsys::SimulationBox &simBox,
        ff::ForceField        &forceField
    )
        : BeginEndSection<ExceptionType::TopologyError>(std::move(fileName)),
          _simulationBox(simBox),
          _forceField(forceField)
    {
    }
}   // namespace input::topology
