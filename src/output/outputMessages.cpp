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

#include "outputMessages.hpp"

#include <format>
#include <sstream>
#include <string>

#include "systemInfo.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "version.hpp"

namespace out
{

    /**
     * @brief construct header title
     *
     * @return string
     */
    std::string header()
    {
        std::stringstream header_title;
        const auto       &version = CURRENT_VERSION.to_string();

        header_title << R"(
************************************************************************
*                                                                      *
*                                                                      *
*                      88888888ba     ,ad8888ba,                       *
*                      88      "8b   d8"'    `"8b                      *
*                      88      ,8P  d8'        `8b                     *
*                      88aaaaaa8P'  88          88                     *
*                      88""""""'    88          88                     *
*                      88           Y8,    "88,,8P                     *
*                      88            Y8a.    Y88P                      *
*                      88             `"Y8888Y"Y8a                     *
*                                                                      *
*                                                                      *
************************************************************************
)";

        header_title << '\n';
        header_title << OUTPUT << "Author:        " << sysinfo::AUTHOR << '\n';
        header_title << OUTPUT << "Email:         " << sysinfo::EMAIL << '\n';

        header_title << '\n';
        header_title << OUTPUT << "Testing:       " << sysinfo::JOSEF << '\n';
        header_title << OUTPUT << "               " << sysinfo::ARMIN << '\n';
        header_title << OUTPUT << "               " << sysinfo::STEFAN << '\n';
        header_title << OUTPUT << "               " << sysinfo::BENJAMIN
                     << '\n';

        header_title << '\n';
        header_title << OUTPUT << "Version:       " << version << '\n';
        header_title << OUTPUT << "Compile date:  " << sysinfo::COMPILE_DATE
                     << '\n';

        return header_title.str();
    }

    /**
     * @brief construct ended normally message
     *
     * @return string
     */
    std::string endedNormally()
    {
        const std::string endedNormally_message = std::format(
            R"(
{}For citation please refer to the ".ref" file.

*************************************************************************
*                                                                       *
*                          PQ ended normally                            *
*                                                                       *
*************************************************************************
)",
            INFO
        );

        return endedNormally_message;
    }

    /**
     * @brief construct elapsed time message
     *
     * @param elapsedTime
     * @return string
     */
    std::string elapsedTimeMessage(const Time &elapsedTime)
    {
        return std::format(
            "\n\n{}Elapsed time = {:.5f} s\n",
            OUTPUT,
            elapsedTime.numerical_value_in(s)
        );
    }

    /**
     * @brief Message to inform about starting to setup
     *
     * @param setup
     * @return std::string
     */
    std::string setupMessage(const std::string &setup)
    {
        return std::format("{}Setup of {}\n", INFO, setup);
    }

    /**
     * @brief Message to inform about completed setup
     *
     * @return std::string
     */
    std::string setupCompletedMessage()
    {
        return R"(
************************ STARTING SIMULATION ****************************
)";
    }

    /**
     * @brief Message to inform about reading a file
     *
     * @param message
     * @param file
     * @return std::string
     */
    std::string readMessage(const std::string &message, const std::string &file)
    {
        return std::format("{}Reading {} \"{}\"\n", INFO, message, file);
    }

}   // namespace out
