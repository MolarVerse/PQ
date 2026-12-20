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

#ifndef CVS__CV__CV_SETTINGS_HPP
#define CVS__CV__CV_SETTINGS_HPP

#include <variant>

#include "enums/cv.hpp"

namespace cv
{
    /**
     * @brief Settings for the gyration radius collective variable
     *
     * @details Specifies whether the gyration radius should be mass-weighted.
     */
    struct GyrationRadiusSettings
    {
        bool massWeighted = false;
    };

    using CVSettings = std::variant<std::monostate, GyrationRadiusSettings>;

    [[nodiscard]]
    CVSettings makeCVSettings(CVType type);

    void setMassWeighting(CVSettings &settings, bool massWeighted);

}   // namespace cv

#endif   // CVS__CV__CV_SETTINGS_HPP
