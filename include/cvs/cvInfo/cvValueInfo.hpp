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

#ifndef CVS__CV_INFO__CV_VALUE_INFO_HPP
#define CVS__CV_INFO__CV_VALUE_INFO_HPP

#include <optional>

#include "enums/cv.hpp"

namespace cv
{
    /**
     * @brief Information about a CV value
     *
     * @details Stores the type of the CV value and whether it is periodic and
     * signed.
     */
    struct CVValueInfo
    {
        CVValueType valueType;
        bool        isPeriodic;
        bool        isSigned;

        static std::optional<CVValueInfo> create(CVType type);
    };

}   // namespace cv

#endif   // CVS__CV_INFO__CV_VALUE_INFO_HPP
