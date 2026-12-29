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

#ifndef CVS__CV__ANGLE_CV_HPP
#define CVS__CV__ANGLE_CV_HPP

#include <string>

#include "collectiveVariable.hpp"
#include "cvs/cv/atomicCV.hpp"

namespace molsys
{
    class Atom;            // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @class AngleCV
     *
     * @brief collective variable: bond angle between three atoms
     *
     * @details follows PQ's existing AngleForceField atom-order convention:
     * atoms[0] is the VERTEX atom (not the middle atom) -- the angle is
     * between vectors (position[0] - position[1]) and
     * (position[0] - position[2])
     */
    class AngleCV : public AtomicCV<Angle>
    {
       public:
        static constexpr std::size_t nAtoms = 3;

        using AtomicCV<Angle>::AtomicCV;

        [[nodiscard]]
        Angle calculate(
            const molsys::SimulationBox &simulationBox
        ) const override;

        [[nodiscard]]
        Angle difference(
            const Angle &AngleA,
            const Angle &AngleB
        ) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        Angle _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void _addForces(
            const molsys::SimulationBox &simulationBox,
            const AngleForce            &dEdCV
        ) const override;
    };

}   // namespace cv

#endif   // CVS__CV__ANGLE_CV_HPP
