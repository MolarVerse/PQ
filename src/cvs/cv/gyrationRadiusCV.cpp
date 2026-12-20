#include "cvs/cv/gyrationRadiusCV.hpp"

#include "cvs/cv/cvSettings.hpp"
#include "kernels/distanceKernels.hpp"
#include "mathUtilities.hpp"
#include "molsysUtils.hpp"
#include "simulationBox.hpp"

namespace cv
{
    /**
     * @brief Calculate the center of mass or geometrical center of the group of
     * atoms
     *
     * @param simulationBox The simulation box containing the atoms
     * @return GyrationRadiusResult The result containing the center and radius
     * of gyration
     */
    GyrationRadiusResult GyrationRadiusCV::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto settings = std::get<GyrationRadiusSettings>(_get_settings());

        GyrationRadiusResult result;
        if (settings.massWeighted)
        {
            result.centerResult = calcCenterFullBlown<CenterType::CenterOfMass>(
                get_atoms(),
                *simulationBox.get_box(),
                Pos3D::zero()
            );
        }
        else
        {
            result.centerResult =
                calcCenterFullBlown<CenterType::GeometricalCenter>(
                    get_atoms(),
                    *simulationBox.get_box(),
                    Pos3D::zero()
                );
        }

        const auto      center       = result.centerResult.center;
        DistanceSquared sumDistances = DistanceSquared::zero();
        for (size_t i = 0; i < result.centerResult.displacements.size(); ++i)
        {
            const auto &displacement = result.centerResult.displacements[i];
            const auto &weight       = result.centerResult.weights[i];
            sumDistances += weight * normSquared(displacement - center);
        }

        result.radius = sqrt(sumDistances);

        return result;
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
        return _getCache(simulationBox).radius;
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
        const auto gyrationRadius = _getCache(simulationBox);
        const auto distance       = calculate(simulationBox);

        if (utilities::isZero(distance))
            return;

        // force = -dE/dR = -dEdCV * dCV/dR
        const auto forcePerAtom = -dEdCV / distance;

        for (size_t i = 0; i < get_atoms().size(); ++i)
        {
            const auto &displacement =
                gyrationRadius.centerResult.displacements[i];
            const auto weight = gyrationRadius.centerResult.weights[i];

            get_atoms()[i]->add_force(forcePerAtom * weight * displacement);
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
