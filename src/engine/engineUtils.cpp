#include "engineUtils.hpp"

#include "evaluator.hpp"

namespace engine
{
    /**
     * @brief evaluate the forces with all constraints of a geometry
     * optimization
     *
     * @details adds the distance constraint penalties and projects the forces
     * onto the SHAKE or M-SHAKE constraints, so the convergence checks see the
     * constrained forces
     *
     * @param evaluator
     * @param constraints
     * @param simulationBox
     * @param intraNonBonded
     * @param physicalData
     * @param potential
     *
     * @return EnergyPerMol the energy to minimize
     */
    EnergyPerMol EngineUtils::evaluateOptConstrained(
        opt::Evaluator                 &evaluator,
        constraints::Constraints       &constraints,
        molsys::SimulationBox          &simulationBox,
        intraNonBonded::IntraNonBonded &intraNonBonded,
        physicalData::PhysicalData     &physicalData,
        const pot::Potential           &potential,
        molsys::CellList               &cellList,
        ff::ForceField                 &forceField
    )
    {
        evaluator.evaluate(
            physicalData,
            simulationBox,
            intraNonBonded,
            potential,
            cellList,
            forceField
        );

        constraints.applyStaticDistanceConstraints(simulationBox, physicalData);
        constraints.projectForces(simulationBox);

        return EngineUtils::optimizedEnergy(physicalData);
    }

    /**
     * @brief compute the energy of a geometry optimization with constraints
     *
     * @details adds the distance constraint penalties to the total energy
     *
     * @param physicalData
     *
     * @return EnergyPerMol the energy to minimize
     */
    EnergyPerMol EngineUtils::optimizedEnergy(
        const physicalData::PhysicalData &physicalData
    )
    {
        return physicalData.getTotalEnergy() +
               physicalData.get_lowerDistanceConstraints() +
               physicalData.get_upperDistanceConstraints();
    }
}   // namespace engine
