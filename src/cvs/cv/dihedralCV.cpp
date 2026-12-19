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

#include "cvs/cv/dihedralCV.hpp"

#include <format>

#include "atom.hpp"
#include "constants.hpp"
#include "mathUtilities.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    /**
     * @brief Construct a new Dihedral CV:: Dihedral CV object
     *
     * @param atom1
     * @param atom2
     * @param atom3
     * @param atom4
     * @param label the label identifying this collective variable
     */
    DihedralCV::DihedralCV(
        molsys::Atom *atom1,
        molsys::Atom *atom2,
        molsys::Atom *atom3,
        molsys::Atom *atom4,
        CVLabel       label
    )
        : CollectiveVariable({atom1, atom2, atom3, atom4}, std::move(label))
    {
    }

    /**
     * @brief calculate the dihedral angle phi, same convention as
     * DihedralForceField
     *
     * @param simulationBox
     */
    Angle DihedralCV::calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto &position1 = get_atoms()[0]->get_position();
        const auto &position2 = get_atoms()[1]->get_position();
        const auto &position3 = get_atoms()[2]->get_position();
        const auto &position4 = get_atoms()[3]->get_position();

        auto dPosition12 = position1 - position2;
        auto dPosition23 = position2 - position3;
        auto dPosition43 = position4 - position3;

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition23);
        simulationBox.applyPBC(dPosition43);

        const auto crossPosition123 = cross(dPosition12, dPosition23);
        const auto crossPosition432 = cross(dPosition43, dPosition23);

        auto phi = angle(crossPosition123, crossPosition432);
        phi      = dot(dPosition12, crossPosition432) > 0.0 ? -phi : phi;

        return phi;
    }

    /**
     * @brief apply dEBias/dR onto all four atoms
     *
     * @details reuses the exact gradient construction from
     * DihedralForceField::calculateEnergyAndForces, with the bias-supplied
     * dEdCV (= dEBias/dPhi) taking the place of that class's
     * forceConstant*periodicity*sin(periodicity*phi+phaseShift) term (which is
     * -dE/dPhi for its cosine-series functional form). Here forceMagnitude is
     * simply -dEdCV, since dCV/dR does not depend on any particular bias
     * functional form.
     *
     * @param simulationBox The simulation box containing the system.
     * @param dEdCV The derivative of the bias energy with respect to the
     * collective variable (dEBias/dPhi).
     */
    void DihedralCV::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const AngleForce            &dEdCV
    ) const
    {
        const auto &position1 = get_atoms()[0]->get_position();
        const auto &position2 = get_atoms()[1]->get_position();
        const auto &position3 = get_atoms()[2]->get_position();
        const auto &position4 = get_atoms()[3]->get_position();

        auto dPosition12 = position1 - position2;
        auto dPosition23 = position2 - position3;
        auto dPosition43 = position4 - position3;

        simulationBox.applyPBC(dPosition12);
        simulationBox.applyPBC(dPosition23);
        simulationBox.applyPBC(dPosition43);

        const auto crossPosition123 = cross(dPosition12, dPosition23);
        const auto crossPosition432 = cross(dPosition43, dPosition23);

        const auto distance123Squared = normSquared(crossPosition123);
        const auto distance432Squared = normSquared(crossPosition432);

        const auto distance23 = norm(dPosition23);

        // three atoms on a line have no plane: skip the force instead of
        // dividing by zero, as AngleCV does for collinear atoms
        constexpr auto thresholdSquared =
            COLINEAR_SINALPHA_THRESHOLD * COLINEAR_SINALPHA_THRESHOLD;
        const auto distance23Squared = normSquared(dPosition23);
        if (!(distance123Squared > thresholdSquared * normSquared(dPosition12) *
                                       distance23Squared) ||
            !(distance432Squared >
              thresholdSquared * normSquared(dPosition43) * distance23Squared))
        {
            return;
        }

        auto       forceMagnitude = distance23 / distance123Squared;
        const auto forceVector12  = forceMagnitude * crossPosition123;

        forceMagnitude           = distance23 / distance432Squared;
        const auto forceVector43 = forceMagnitude * crossPosition432;

        forceMagnitude =
            dot(dPosition12, dPosition23) / (distance123Squared * distance23);
        const auto forceVector123 = forceMagnitude * crossPosition123;

        forceMagnitude =
            dot(dPosition43, dPosition23) / (distance432Squared * distance23);
        const auto forceVector432 = forceMagnitude * crossPosition432;

        // -dEBias/dPhi, replacing DihedralForceField's own cosine-series
        // derivative -- the raw dPhi/dR construction above is unchanged
        const auto force = -dEdCV;

        const auto diffForce123_432 = forceVector123 - forceVector432;

        const auto force0 = -force * forceVector12;
        const auto force1 = force * (forceVector12 + diffForce123_432);
        const auto force2 = force * (-forceVector43 - diffForce123_432);
        const auto force3 = force * forceVector43;

        get_atoms()[0]->add_force(force0);
        get_atoms()[1]->add_force(force1);
        get_atoms()[2]->add_force(force2);
        get_atoms()[3]->add_force(force3);
    }

    Angle DihedralCV::difference(
        const Angle &dihedralA,
        const Angle &dihedralB
    ) const
    {
        return -utilities::angleDifference(dihedralA, dihedralB, true);
    }

    /**
     * @brief human-readable description
     *
     * @return std::string
     */
    std::string DihedralCV::describe() const
    {
        return std::format(
            R"({}, dihedral CV between atoms "{}"-"{}"-"{}"-"{}")",
            get_label().get(),
            get_atoms()[0]->get_name(),
            get_atoms()[1]->get_name(),
            get_atoms()[2]->get_name(),
            get_atoms()[3]->get_name()
        );
    }

}   // namespace cv
