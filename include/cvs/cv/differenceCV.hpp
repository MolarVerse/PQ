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

#ifndef CVS__CV__DIFFERENCE_CV_HPP
#define CVS__CV__DIFFERENCE_CV_HPP

#include "cvs/cv/cvOfCvs.hpp"

namespace cv
{
    template <typename Q>
    class DifferenceCV : public CVofCV<Q, CollectiveVariable<Q>>
    {
       public:
        using CVofCV<Q, CollectiveVariable<Q>>::CVofCV;

        [[nodiscard]]
        Q calculate(const molsys::SimulationBox &simulationBox) const override;

        [[nodiscard]]
        VirialPerMol applyBiasForce(
            const molsys::SimulationBox &simulationBox,
            const ForceFor<Q>           &dEdCV
        ) const override;

        [[nodiscard]]
        Q difference(const Q &valueA, const Q &valueB) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        Q _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;
    };
}   // namespace cv

#endif   // CVS__CV__DIFFERENCE_CV_HPP
