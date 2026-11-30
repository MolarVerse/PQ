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

#include "exceptions.hpp"

namespace exc
{
    /**
     * @brief Constructs an InternalException with a message
     *
     * Appends a report hint to the provided message.
     */
    InternalException::InternalException(std::string_view message)
        : BaseException(std::string(message) + std::string(_reportHint))
    {
    }

    /**
     * @brief Constructs an InternalException with a message and an optional
     * line number
     *
     * Appends a report hint to the provided message.
     */
    InternalException::InternalException(
        std::string_view      message,
        std::optional<size_t> lineNumber
    )
        : BaseException(
              std::string(message) + std::string(_reportHint),
              lineNumber
          )
    {
    }
}   // namespace exc
