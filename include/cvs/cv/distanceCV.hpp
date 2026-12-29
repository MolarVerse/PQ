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

#ifndef CVS__CV__DISTANCE_CV_HPP
#define CVS__CV__DISTANCE_CV_HPP

#include <string>

#include "collectiveVariable.hpp"
#include "cvs/cv/atomicCV.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class Atom;            // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @class DistanceCV
     *
     * @brief collective variable: minimum-image distance between two atoms
     */
    class DistanceCV : public AtomicCV<Pos, Pos3D>
    {
       public:
        static constexpr std::size_t nAtoms = 2;

        using AtomicCV<Pos, Pos3D>::AtomicCV;

        [[nodiscard]]
        Pos calculate(
            const molsys::SimulationBox &simulationBox
        ) const override;

        [[nodiscard]]
        Pos difference(const Pos &valueA, const Pos &valueB) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        Pos3D _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void _addForces(
            const molsys::SimulationBox &simulationBox,
            const Force                 &dEdCV
        ) const override;
    };

}   // namespace cv

#endif   // CVS__CV__DISTANCE_CV_HPP
