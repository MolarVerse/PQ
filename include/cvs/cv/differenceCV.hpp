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
    /**
     * @brief The difference of two CVs of the same value type: first - second
     *
     * @details The CVs are referred to, not owned, see CVofCV.
     *
     * @tparam Q the value type of both CVs
     */
    template <typename Q>
    class DifferenceCV : public CVofCV<Q, CollectiveVariable<Q>>
    {
       public:
        /// the number of CVs the difference is made of
        static constexpr std::size_t nDependentCVs = 2;

        explicit DifferenceCV(
            const typename CVofCV<Q, CollectiveVariable<Q>>::CVs &cvs,
            const CVLabel                                        &cvLabel,
            const CVSettings                                     &settings
        );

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
        const CollectiveVariable<Q> &_first() const;

        [[nodiscard]]
        const CollectiveVariable<Q> &_second() const;

        [[nodiscard]]
        Q _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;
    };
}   // namespace cv

#endif   // CVS__CV__DIFFERENCE_CV_HPP
