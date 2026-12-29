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

#ifndef CVS__BIAS__BIAS_SPEC_HPP
#define CVS__BIAS__BIAS_SPEC_HPP

#include <mstd/utils/members.hpp>
#include <variant>
#include <vector>

#include "cvs/bias/steerProtocol.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    /**
     * @brief Specification for a harmonic bias
     *
     * This structure defines the properties of a harmonic bias, including
     * the collective variable it acts on, the target value, and the force
     * constant.
     */
    template <typename Q>
    struct HarmonicSpec
    {
        CVLabel                cv;
        Q                      target;
        ForceConstantFor<Q>    k;
        ::cv::SteerProtocol<Q> steerProtocol;
    };

    /**
     * @brief Variant type for different bias specifications
     *
     * This type can hold any specific bias specification, such as a
     * harmonic bias for distances or angles.
     */
    using BiasSpec = std::variant<HarmonicSpec<Distance>, HarmonicSpec<Angle>>;

    /**
     * @brief Manager for bias specifications
     *
     * This class manages a collection of bias specifications, allowing
     * for the addition and storage of various bias types.
     */
    class BiasSpecManager
    {
        std::vector<BiasSpec> _specs;

       public:
        void add(const BiasSpec &spec);

        CONST_GETTER(_specs);
    };
}   // namespace cv

#endif   // CVS__BIAS__BIAS_SPEC_HPP
