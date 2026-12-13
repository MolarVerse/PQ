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

namespace cv
{

    /**
     * @brief Construct a new Angle CV:: Angle CV object
     *
     * @param vertexAtom the central atom forming the angle
     * @param atom2 the first neighboring atom
     * @param atom3 the second neighboring atom
     * @param label the label for this collective variable
     */
    AngleCV::AngleCV(
        molsys::Atom *vertexAtom,
        molsys::Atom *atom2,
        molsys::Atom *atom3,
        CVLabel       label
    )
        : CollectiveVariable({vertexAtom, atom2, atom3}, std::move(label))
    {
    }

    /**
     * @brief calculate the bond angle at the vertex atom (atoms[0])
     *
     * @param simulationBox
     * @return double angle in radians
     */
    Angle AngleCV::calculate(const molsys::SimulationBox &simulationBox) const
    {
        auto dPosition12 =
            get_atoms()[0]->getPosition() - get_atoms()[1]->getPosition();
        auto dPosition13 =
            get_atoms()[0]->getPosition() - get_atoms()[2]->getPosition();

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition13);

        return angle(dPosition12, dPosition13);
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
    void AngleCV::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const AngleForce            &dEdCV
    ) const
    {
        auto dPosition12 =
            get_atoms()[0]->getPosition() - get_atoms()[1]->getPosition();
        auto dPosition13 =
            get_atoms()[0]->getPosition() - get_atoms()[2]->getPosition();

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

        // force = -dEBias/dR = -dEdCV * dAlpha/dR, expressed via the same
        // cross-product normal-vector construction as AngleForceField
        const auto forceMagnitude = -dEdCV;

        const auto normalDistance = distance12 * distance13 * sinAlpha;

        const auto normalPosition =
            cross(dPosition13, dPosition12) / normalDistance;

        auto force    = forceMagnitude / distance12Squared;
        auto forcexyz = force * cross(dPosition12, normalPosition);

        get_atoms()[0]->addForce(-forcexyz);
        get_atoms()[1]->addForce(forcexyz);

        force    = forceMagnitude / distance13Squared;
        forcexyz = force * cross(normalPosition, dPosition13);

        get_atoms()[0]->addForce(-forcexyz);
        get_atoms()[2]->addForce(forcexyz);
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
            get_label().toString(),
            get_atoms()[0]->getName(),
            get_atoms()[1]->getName(),
            get_atoms()[2]->getName()
        );
    }
}   // namespace cv
