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

#ifndef CVS__CV_INFO__CV_ALIASES_HPP
#define CVS__CV_INFO__CV_ALIASES_HPP

#include <unordered_map>

#include "strongTypes.hpp"

namespace cv
{
    template <typename Q>
    class CollectiveVariable;

    /// owning pointer to a CV with value type Q
    template <typename Q>
    using CVPtr = std::unique_ptr<CollectiveVariable<Q>>;

    /// a CV of any value type
    using AnyCV = std::variant<CVPtr<Distance>, CVPtr<Angle>>;

    /// the value type of any CV
    using AnyCVValueType = std::variant<Distance, Angle>;

    /**
     * @brief concept to check if a CV is a CV of CV
     *
     * @details A CV of CV is one that has the static member `isCVofCV` set to
     * true. This concept can be used to constrain templates that should only
     * accept CVs of CVs.
     */
    template <typename CV>
    concept IsCVofCV = requires {
        requires CV::isCVofCV;   // false if the member is missing or false
    };

    /**
     * @brief concept to check if a CV is a simple CV (not a CV of CV)
     *
     * @details A simple CV is one that has the static member `isCVofCV` set to
     * false. This concept can be used to constrain templates that should only
     * accept simple CVs.
     */
    template <typename CV>
    concept IsSimpleCV = !IsCVofCV<CV>;

    /**
     * @brief all CVs of a run, keyed by label
     *
     * @details sole owner of the CVs. Biases and the output only observe
     * them (mstd::ConstRef), so the registry has to outlive everything that
     * refers to it. unordered_map is node based: references to its elements
     * stay valid when more CVs are inserted.
     */
    using CVRegistry = std::unordered_map<CVLabel, AnyCV>;

}   // namespace cv

#endif   // CVS__CV_INFO__CV_ALIASES_HPP
