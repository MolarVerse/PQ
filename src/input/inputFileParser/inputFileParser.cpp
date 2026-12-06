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

#include "inputFileParser.hpp"

namespace input
{
    /**
     * @brief reset the state of the parser
     *
     * @details clears all values that have been parsed from the input file
     */
    void InputFileParser::_clear() { _registry.clearValues(); }

    /**
     * @brief get the input registry
     *
     * @return the input registry
     */
    InputRegistry &InputFileParser::getRegistry() { return _registry; }

    /**
     * @brief get the input registry
     *
     * @return the input registry
     */
    const InputRegistry &InputFileParser::getRegistry() const
    {
        return _registry;
    }

}   // namespace input
