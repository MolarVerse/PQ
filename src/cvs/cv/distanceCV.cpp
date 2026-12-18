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

#include "cvs/cv/distanceCV.hpp"

#include <format>

#include "atom.hpp"
#include "simulationBox.hpp"

namespace cv
{
    /**
     * @brief Construct a new Distance CV:: Distance CV object
     *
     * @param atom1
     * @param atom2
     * @param label the label identifying this collective variable
     */
    DistanceCV::DistanceCV(
        molsys::Atom *atom1,
        molsys::Atom *atom2,
        CVLabel       label
    )
        : CollectiveVariable({atom1, atom2}, std::move(label))
    {
    }

    /**
     * @brief calculate the minimum-image distance between the two atoms
     *
     * @param simulationBox
     * @return Pos
     */
    Pos DistanceCV::calculate(const molsys::SimulationBox &simulationBox) const
    {
        auto dPosition =
            get_atoms()[0]->get_position() - get_atoms()[1]->get_position();
        simulationBox.applyPBC(dPosition);

        return norm(dPosition);
    }

    /**
     * @brief apply dEBias/dR onto both atoms
     *
     * @details dCV/dR1 = dPosition / |dPosition|; dCV/dR2 = -dCV/dR1
     *
     * @param simulationBox
     * @param dEdCV
     */
    void DistanceCV::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const Force                 &dEdCV
    ) const
    {
        auto dPosition =
            get_atoms()[0]->get_position() - get_atoms()[1]->get_position();
        simulationBox.applyPBC(dPosition);

        const auto distance = norm(dPosition);

        // force = -dE/dR = -dEdCV * dCV/dR
        const auto forceOnAtom1 = -dEdCV / distance * dPosition;

        get_atoms()[0]->add_force(forceOnAtom1);
        get_atoms()[1]->add_force(-forceOnAtom1);
    }

    /**
     * @brief compute the difference between two distance CV values
     *
     * @param valueA the first CV value
     * @param valueB the second CV value
     * @return Pos the difference (valueA - valueB)
     */
    Pos DistanceCV::difference(const Pos &valueA, const Pos &valueB) const
    {
        return valueA - valueB;
    }

    /**
     * @brief human-readable description
     *
     * @return std::string
     */
    std::string DistanceCV::describe() const
    {
        return std::format(
            R"({}, distance CV between atom "{}" and atom "{}")",
            get_label().get(),
            get_atoms()[0]->get_name(),
            get_atoms()[1]->get_name()
        );
    }
}   // namespace cv
