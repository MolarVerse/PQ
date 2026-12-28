/*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
******************************************************************************/

#include "cvs/cv/gyrationRadiusCV.hpp"

#include "cvs/cv/cvSettings.hpp"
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
        Pos3D                center;

        {
            const auto &refPoint = _getReferencePoint();

            molsys::CenterResult centerResult;
            if (settings.massWeighted)
            {
                centerResult = calcCenterFullBlown<CenterType::CenterOfMass>(
                    get_atoms(),
                    *simulationBox.get_box(),
                    refPoint
                );
            }
            else
            {
                centerResult =
                    calcCenterFullBlown<CenterType::GeometricalCenter>(
                        get_atoms(),
                        *simulationBox.get_box(),
                        refPoint
                    );
            }

            // center in the frame of the displacements (both relative to ref)
            center = centerResult.center - refPoint;
            simulationBox.applyPBC(center);

            result.displacements = std::move(centerResult.displacements);
            result.weights       = std::move(centerResult.weights);
        }

        DistanceSquared sum = DistanceSquared::zero();
        for (size_t idx = 0; idx < result.displacements.size(); ++idx)
        {
            auto &disp  = result.displacements[idx];
            disp       -= center;   // now: r_i - r_center, what the force needs
            sum        += result.weights[idx] * normSquared(disp);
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
        const auto &gyrationRadius = _getCache(simulationBox);
        const auto &distance       = calculate(simulationBox);

        if (utilities::isZero(distance))
            return;

        // force = -dE/dR = -dEdCV * dCV/dR
        const auto forcePerAtom = -dEdCV / distance;

        for (size_t i = 0; i < get_atoms().size(); ++i)
        {
            const auto &displacement = gyrationRadius.displacements[i];
            const auto  weight       = gyrationRadius.weights[i];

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
     * @brief Get the reference point for the radius of gyration calculation
     *
     * @return Pos3D The reference point (position of the first atom in the
     * group)
     */
    Pos3D GyrationRadiusCV::_getReferencePoint() const
    {
        return get_atoms().front()->get_position();
    }

    /**
     * @brief Describe the radius of gyration collective variable
     *
     * @return std::string A string describing the CV and the atoms involved
     */
    std::string GyrationRadiusCV::describe() const
    {
        auto result = std::format(
            "{}, gyration radius CV between atoms:\n",
            get_label().get()
        );
        for (const auto &atom : get_atoms())
        {
            result += std::format(
                " - {} {}\n",
                atom->get_name(),
                atom->get_externalAtomType().toString()
            );
        }
        return result;
    }

}   // namespace cv
