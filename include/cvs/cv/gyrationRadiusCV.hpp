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

#ifndef CVS__CV__GYRATION_RADIUS_CV_HPP
#define CVS__CV__GYRATION_RADIUS_CV_HPP

#include <string>

#include "cvs/cv/cachedCollectiveVariable.hpp"
#include "molsysUtils.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class Atom;            // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @struct GyrationRadiusResult
     *
     * @brief Holds the result of the radius of gyration calculation, including
     * the center result and the calculated radius.
     */
    struct GyrationRadiusResult
    {
        molsys::CenterResult centerResult;
        Distance             radius;
    };

    /**
     * @class GyrationRadiusCV
     *
     * @brief collective variable: radius of gyration of a group of atoms
     */
    class GyrationRadiusCV
        : public CachedCollectiveVariable<Pos, GyrationRadiusResult>
    {
       public:
        using CachedCollectiveVariable<Pos, GyrationRadiusResult>::
            CachedCollectiveVariable;

        [[nodiscard]]
        Pos calculate(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void applyBiasForce(
            const molsys::SimulationBox &simulationBox,
            const Force                 &dEdCV
        ) const override;

        [[nodiscard]]
        Pos difference(const Pos &valueA, const Pos &valueB) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        GyrationRadiusResult _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        [[nodiscard]]
        Pos3D _getReferencePoint() const;
    };

}   // namespace cv

#endif   // CVS__CV__GYRATION_RADIUS_CV_HPP
