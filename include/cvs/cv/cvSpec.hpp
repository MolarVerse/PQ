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

#ifndef CVS__CV__CV_SPEC_HPP
#define CVS__CV__CV_SPEC_HPP

#include <mstd/utils/members.hpp>
#include <optional>
#include <vector>

#include "cvSettings.hpp"
#include "enums/cv.hpp"
#include "strongTypes.hpp"

namespace cv
{
    /**
     * @brief Specification for a collective variable (CV)
     *
     * This structure defines the properties of a CV, including its label,
     * type, and the atoms associated with it.
     */
    struct CVSpec
    {
        CVLabel                      label;
        CVType                       type;
        std::vector<GlobalAtomIndex> atomIndices;
        CVSettings                   settings = std::monostate{};
    };

    /**
     * @brief Manager for CV specifications
     *
     * @details Stores CV specifications in the order in which they were added
     * (the order of the CV file, and thus of the output columns). Provides
     * methods to add and retrieve CV specifications. This class is used to
     * keep track of the CVs that are defined for a simulation run.
     */
    class CVSpecManager
    {
       private:
        std::vector<CVSpec> _specs;

       public:
        void addCVSpec(const CVSpec &spec);

        [[nodiscard]]
        std::optional<CVSpec> getCVSpec(const CVLabel &label) const;

        CONST_GETTER(_specs);
    };

}   // namespace cv

#endif   // CVS__CV__CV_SPEC_HPP
