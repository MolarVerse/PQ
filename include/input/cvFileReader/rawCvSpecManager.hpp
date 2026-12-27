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

#ifndef INPUT__CV_FILE_READER__RAW_CV_SPEC_MANAGER_HPP
#define INPUT__CV_FILE_READER__RAW_CV_SPEC_MANAGER_HPP

#include "strongTypes.hpp"

namespace input::cv
{
    struct RawCVSpec;

    /**
     * @brief Manager for raw collective variable (CV) specifications
     *
     * This class provides functionality to store and retrieve raw CV
     * specifications before they are resolved into concrete types.
     */
    class RawCVSpecManager
    {
       private:
        std::vector<RawCVSpec> _cvs;

       public:
        void add(const RawCVSpec &cv);

        [[nodiscard]]
        const std::vector<RawCVSpec> &getCVs() const;

        [[nodiscard]]
        bool contains(const CVLabel &label) const;

        [[nodiscard]]
        const RawCVSpec *find(const CVLabel &label) const;
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__RAW_CV_SPEC_MANAGER_HPP
