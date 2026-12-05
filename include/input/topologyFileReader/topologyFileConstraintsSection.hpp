#ifndef INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_FILE_CONSTRAINTS_SECTION_HPP
#define INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_FILE_CONSTRAINTS_SECTION_HPP

#include <mstd/types.hpp>
#include <mstd/utils/members.hpp>

#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace constraints
{
    class Constraints;
}   // namespace constraints

namespace input::topology
{
    /**
     * @brief Common base class for handling the constraints sections of a
     * topology file. It maintains references to the simulation box and the
     * constraint objects.
     */
    class TopologyFileConstraintsSection
        : public BeginEndSection<ExceptionType::TopologyError>
    {
       private:
        mstd::Ref<molsys::SimulationBox>    _simulationBox;
        mstd::Ref<constraints::Constraints> _constraints;

       public:
        TopologyFileConstraintsSection(
            std::string               fileName,
            molsys::SimulationBox    &simulationBox,
            constraints::Constraints &constraints
        );

       protected:
        INTERNAL_MSTD_REF_GETTER(_simulationBox);
        INTERNAL_MSTD_REF_GETTER(_constraints);
    };
}   // namespace input::topology

#endif   // INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_FILE_CONSTRAINTS_SECTION_HPP
