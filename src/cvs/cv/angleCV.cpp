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

#include "cvs/cv/angleCV.hpp"

#include "atom.hpp"
#include "constants.hpp"
#include "cvs/cv/collectiveVariable.hpp"
#include "mathUtilities.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace cv
{

    /**
     * @brief Compute the cached value for this angle collective variable
     *
     * @param simulationBox The simulation box containing the atoms
     * @return Angle The computed bond angle at the vertex atom (atoms[0])
     */
    Angle AngleCV::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        auto dPosition12 =
            get_atoms()[0]->get_position() - get_atoms()[1]->get_position();
        auto dPosition13 =
            get_atoms()[0]->get_position() - get_atoms()[2]->get_position();

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition13);

        return angle(dPosition12, dPosition13);
    }

    /**
     * @brief calculate the bond angle at the vertex atom (atoms[0])
     *
     * @param simulationBox
     * @return double angle in radians
     */
    Angle AngleCV::calculate(const molsys::SimulationBox &simulationBox) const
    {
        return _getCache(simulationBox);
    }

    /**
     * @brief apply dEBias/dR onto all three atoms
     *
     * @details reuses the same normal-vector construction as
     * AngleForceField::calculateEnergyAndForces, with the bias-supplied dEdCV
     * (= dEBias/dAlpha) taking the place of the harmonic force field's own
     * -forceConstant*deltaAngle term. Near-collinear geometries (sin(alpha)
     * below constants::COLINEAR_SINALPHA_THRESHOLD) skip force application
     * entirely, matching AngleForceField's own guard -- the derivative is
     * genuinely singular there.
     *
     * @param simulationBox
     * @param dEdCV
     */
    void AngleCV::_addForces(
        const molsys::SimulationBox &simulationBox,
        const AngleForce            &dEdCV
    ) const
    {
        auto dPosition12 =
            get_atoms()[0]->get_position() - get_atoms()[1]->get_position();
        auto dPosition13 =
            get_atoms()[0]->get_position() - get_atoms()[2]->get_position();

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition13);

        const auto distance12Squared = normSquared(dPosition12);
        const auto distance13Squared = normSquared(dPosition13);

        const auto distance12 = mstd::sqrt(distance12Squared);
        const auto distance13 = mstd::sqrt(distance13Squared);

        const auto alpha    = angle(dPosition12, dPosition13);
        const auto sinAlpha = mstd::sin(alpha);

        if (std::fabs(sinAlpha) < COLINEAR_SINALPHA_THRESHOLD)
            return;

        const auto normalDistance = distance12 * distance13 * sinAlpha;

        const auto normalPosition =
            cross(dPosition13, dPosition12) / normalDistance;

        // force = -dEBias/dR = -dEdCV * dAlpha/dR, expressed via the same
        // cross-product normal-vector construction as AngleForceField

        // dα/dr for the two arm atoms: the angle changes by rad per length
        const auto gradient1 =
            (cross(dPosition12, normalPosition) / distance12Squared) * rad;
        const auto gradient2 =
            (cross(normalPosition, dPosition13) / distance13Squared) * rad;

        // kcal/mol/rad × rad/Å = kcal/mol/Å
        const auto force1 = -dEdCV * gradient1;
        const auto force2 = -dEdCV * gradient2;

        // vertex atom: forces sum to zero
        get_atoms()[1]->add_force(force1);
        get_atoms()[2]->add_force(force2);
        get_atoms()[0]->add_force(-(force1 + force2));
    }

    /**
     * @brief Computes the difference between two angles, taking into account
     * periodicity
     *
     * @param AngleA The first angle
     * @param AngleB The second angle
     * @return Angle the difference (AngleA - AngleB) wrapped to [-pi, pi]
     */
    Angle AngleCV::difference(const Angle &AngleA, const Angle &AngleB) const
    {
        return -utilities::angleDifference(AngleA, AngleB, true);
    }

    /**
     * @brief human-readable description
     *
     * @return std::string
     */
    std::string AngleCV::describe() const
    {
        return std::format(
            R"({}, Angle CV between atoms, vertex atom "{}", arm atoms "{}" and "{}")",
            get_label().get(),
            get_atoms()[0]->get_name(),
            get_atoms()[1]->get_name(),
            get_atoms()[2]->get_name()
        );
    }
}   // namespace cv
