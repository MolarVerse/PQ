#ifndef INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_FILE_FORCE_FIELD_SECTION_HPP
#define INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_FILE_FORCE_FIELD_SECTION_HPP

#include <mstd/types.hpp>
#include <mstd/utils/members.hpp>

#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

namespace ff
{
    class ForceField;
}   // namespace ff

namespace input::topology
{
    /**
     * @brief Common base class for handling the force field sections of a
     * topology file. It maintains references to the simulation box and the
     * force field objects.
     */
    class TopologyFileForceFieldSection
        : public BeginEndSection<ExceptionType::TopologyError>
    {
       private:
        mstd::Ref<molsys::SimulationBox> _simulationBox;
        mstd::Ref<ff::ForceField>        _forceField;

       public:
        TopologyFileForceFieldSection(
            std::string            fileName,
            molsys::SimulationBox &simulationBox,
            ff::ForceField        &forceField
        );

       protected:
        INTERNAL_MSTD_REF_GETTER(_simulationBox);
        INTERNAL_MSTD_REF_GETTER(_forceField);
    };
}   // namespace input::topology

#endif   // INPUT__TOPOLOGY_FILE_READER__TOPOLOGY_FILE_FORCE_FIELD_SECTION_HPP
