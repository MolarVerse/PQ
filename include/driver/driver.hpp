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

#ifndef DRIVER__DRIVER_HPP
#define DRIVER__DRIVER_HPP

#include <string>

struct Settings;

namespace driver
{
    /**
     * @brief The Driver class is responsible for running a PQ simulation from
     * an input file.
     */
    class Driver
    {
       public:
        static void run(const std::string& inputFileName);

       private:
        static void _openLogFile(const Settings& settings);
    };
}   // namespace driver

#endif   // DRIVER__DRIVER_HPP
