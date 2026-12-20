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
     * @return Pos3D The calculated center position
     */
    molsys::CenterResult GyrationRadiusCV::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto settings = std::get<GyrationRadiusSettings>(_get_settings());

        molsys::CenterResult centerResult;
        if (settings.massWeighted)
        {
            centerResult = calcCenterFullBlown<CenterType::CenterOfMass>(
                get_atoms(),
                *simulationBox.get_box(),
                _getRefPosition()
            );
        }
        else
        {
            centerResult = calcCenterFullBlown<CenterType::GeometricalCenter>(
                get_atoms(),
                *simulationBox.get_box(),
                _getRefPosition()
            );
        }

        centerResult.center -= _getRefPosition();
        return centerResult;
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
        return norm(
            _getCache(simulationBox).center -
            get_atoms().front()->get_position()
        );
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
        const auto centerResult = _getCache(simulationBox);
        const auto distance     = calculate(simulationBox);

        if (utilities::isZero(distance))
            return;

        // force = -dE/dR = -dEdCV * dCV/dR
        const auto forcePerAtom = -dEdCV / distance;

        for (size_t i = 0; i < get_atoms().size(); ++i)
        {
            const auto &displacement = centerResult.displacements[i];
            const auto  weight       = centerResult.weights[i];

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

    /**
     * @brief Get the reference position used for the radius of gyration
     * calculation
     *
     * @return const Pos3D& The reference position
     */
    const Pos3D &GyrationRadiusCV::_getRefPosition() const
    {
        return get_atoms().front()->get_position();
    }

}   // namespace cv
