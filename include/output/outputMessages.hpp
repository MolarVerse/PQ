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

#include <string>

#include "units/unit_types.hpp"

#ifndef OUTPUT__OUTPUT_MESSAGES_HPP
#define OUTPUT__OUTPUT_MESSAGES_HPP

namespace out
{
    static constexpr auto* WARNING  = "WARNING: ";
    static constexpr auto* INFO     = "INFO:    ";
    static constexpr auto* OUTPUT   = "         ";
    static constexpr auto* ANGSTROM = "\u212b";

    std::string header();
    std::string endedNormally();

    std::string elapsedTimeMessage(const Time& elapsedTime);

    std::string setupMessage(const std::string& setup);
    std::string setupCompletedMessage();
    std::string readMessage(const std::string&, const std::string&);

}   // namespace out

#endif   // OUTPUT__OUTPUT_MESSAGES_HPP
