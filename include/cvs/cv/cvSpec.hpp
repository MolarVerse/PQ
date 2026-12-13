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

#include <optional>
#include <unordered_map>
#include <vector>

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
        CVLabel                label;
        CVType                 type;
        std::vector<AtomIndex> atomIndices;
    };

    /**
     * @brief Manager for CV specifications
     *
     * @details Stores CV specifications keyed by their labels. Provides
     * methods to add and retrieve CV specifications. This class is used to
     * keep track of the CVs that are defined for a simulation run.
     */
    class CVSpecManager
    {
       private:
        std::unordered_map<CVLabel, CVSpec> _specs;

       public:
        void addCVSpec(const CVSpec &spec);

        std::optional<CVSpec> getCVSpec(const CVLabel &label) const;

        std::vector<CVSpec> getAllCVSpecs() const;
    };

}   // namespace cv

#endif   // CVS__CV__CV_SPEC_HPP
