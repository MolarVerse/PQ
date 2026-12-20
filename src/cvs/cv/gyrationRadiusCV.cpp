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
                _getReferencePoint()
            );
        }
        else
        {
            result.centerResult =
                calcCenterFullBlown<CenterType::GeometricalCenter>(
                    get_atoms(),
                    *simulationBox.get_box(),
                    _getReferencePoint()
                );
        }

        // center in the frame of the displacements (both relative to ref)
        auto center = result.centerResult.center - _getReferencePoint();
        simulationBox.applyPBC(center);

        DistanceSquared sum = DistanceSquared::zero();
        for (size_t idx = 0; idx < result.centerResult.displacements.size();
             ++idx)
        {
            auto &disp  = result.centerResult.displacements[idx];
            disp       -= center;   // now: r_i - r_center, what the force needs
            sum        += result.centerResult.weights[idx] * normSquared(disp);
        }

        result.radius = sqrt(sum);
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

            get_atoms()[i]->add_force(
                forcePerAtom * weight *
                (displacement - gyrationRadius.centerResult.center)
            );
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
     * @brief Get the reference point for the radius of gyration calculation
     *
     * @return Pos3D The reference point (position of the first atom in the
     * group)
     */
    Pos3D GyrationRadiusCV::_getReferencePoint() const
    {
        return get_atoms().front()->get_position();
    }

}   // namespace cv
