#include "cvs/cv/gyrationRadiusCV.hpp"

#include "cvs/cv/cvSettings.hpp"
#include "kernels/distanceKernels.hpp"
#include "simulationBox.hpp"

namespace cv
{
    /**
     * @brief Calculate the center of mass or geometrical center of the group of
     * atoms
     *
     * @param simulationBox The simulation box containing the atoms
     * @return Pos3D The calculated center position
     */
    Pos3D GyrationRadiusCV::_calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto settings = std::get<GyrationRadiusSettings>(_get_settings());

        if (settings.massWeighted)
            return kernel::calcCenterOfMass(get_atoms(), simulationBox);

        return kernel::calcGeometricalCenter(get_atoms(), simulationBox);
    }
    /**
     * @brief Calculate the radius of gyration of the group of atoms
     *
     * @param simulationBox The simulation box containing the atoms
     * @return Pos The calculated radius of gyration
     */
    Pos GyrationRadiusCV::calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        return norm(_calculate(simulationBox));
    }

    /**
     * @brief Apply the bias force associated with the radius of gyration
     *
     * @param simulationBox The simulation box containing the atoms
     * @param dEdCV The derivative of the energy with respect to the collective
     * variable
     */
    void GyrationRadiusCV::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const Force                 &dEdCV
    ) const
    {
        const auto center   = _calculate(simulationBox);
        const auto distance = norm(center);

        // force = -dE/dR = -dEdCV * dCV/dR
        const auto forcePerAtom = -dEdCV / distance;

        const auto settings = std::get<GyrationRadiusSettings>(_get_settings());
        // const auto totalMass = std::accumulate(
        //     get_atoms().begin(),
        //     get_atoms().end(),
        //     Mass::zero(),
        //     [](double sum, const auto *atom) { return sum + atom->get_mass();
        //     }
        // );
        const auto totalMass = Mass::zero();

        for (auto *atom : get_atoms())
        {
            auto displacement = atom->get_position() - center;
            simulationBox.applyPBC(displacement);

            if (settings.massWeighted)
                displacement *= atom->get_mass() / totalMass;

            atom->add_force(forcePerAtom * displacement);
        }
    }

    /**
     * @brief Calculate the difference between two radius of gyration values
     *
     * @param valueA The first radius of gyration value
     * @param valueB The second radius of gyration value
     * @return Pos The difference between the two values
     */
    Pos GyrationRadiusCV::difference(const Pos &valueA, const Pos &valueB) const
    {
        return valueA - valueB;
    }

}   // namespace cv
