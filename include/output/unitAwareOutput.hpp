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

#ifndef OUTPUT__UNIT_AWARE_OUTPUT_HPP
#define OUTPUT__UNIT_AWARE_OUTPUT_HPP

#include <mstd/types.hpp>
#include <mstd/utils/members.hpp>

#include "output.hpp"

class UnitSettings;

namespace out
{
    /**
     * @brief Output class that is aware of unit settings and can utilize them
     * for formatted output.
     *
     * This class extends the basic Output class and adds the capability to
     * consider unit settings when generating output, ensuring that all
     * measurements and values are presented according to the specified units.
     *
     */
    class UnitAwareOutput : public Output
    {
       private:
        /// unit settings the output is written in
        mstd::ConstRef<UnitSettings> _unitSettings;

       public:
        /**
         * @param filename name of the output file
         * @param unitSettings unit settings, only referenced, so they must
         * outlive the output
         */
        UnitAwareOutput(std::string filename, const UnitSettings& unitSettings);

       protected:
        /// getter for the referenced unit settings
        INTERNAL_CONST_MSTD_CONST_REF_GETTER(_unitSettings);
    };
}   // namespace out

#endif   // OUTPUT__UNIT_AWARE_OUTPUT_HPP
