#ifndef ENGINE__ENGINE_UTILS_HPP
#define ENGINE__ENGINE_UTILS_HPP

#include "units/unit_types.hpp"

namespace opt
{
    class Evaluator;   // forward declaration
}   // namespace opt

namespace constraints
{
    class Constraints;   // forward declaration
}   // namespace constraints

namespace molsys
{
    class SimulationBox;   // forward declaration
    class CellList;        // forward declaration
}   // namespace molsys

namespace intraNonBonded
{
    class IntraNonBonded;   // forward declaration
}   // namespace intraNonBonded

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace pot
{
    class Potential;   // forward declaration
}   // namespace pot

namespace ff
{
    class ForceField;   // forward declaration
}   // namespace ff

namespace engine
{
    /**
     * @class EngineUtils
     *
     * @brief Utility class for engine-related operations
     *
     */
    class EngineUtils
    {
       public:
        static EnergyPerMol evaluateOptConstrained(
            opt::Evaluator                 &evaluator,
            constraints::Constraints       &constraints,
            molsys::SimulationBox          &simulationBox,
            intraNonBonded::IntraNonBonded &intraNonBonded,
            physicalData::PhysicalData     &physicalData,
            const pot::Potential           &potential,
            molsys::CellList               &cellList,
            ff::ForceField                 &forceField
        );

        static EnergyPerMol optimizedEnergy(
            const physicalData::PhysicalData &physicalData
        );
    };
}   // namespace engine

#endif   // ENGINE__ENGINE_UTILS_HPP
