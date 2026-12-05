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

#ifndef UTILITIES__EMBEDDED_PYTHON_DETAIL_HPP
#define UTILITIES__EMBEDDED_PYTHON_DETAIL_HPP

#if !defined(_WIN32)
#include <csignal>
#include <mstd/utils.hpp>

namespace utilities::detail
{
    /**
     * @brief hands SIGINT to Python while it starts and gives it back to PQ
     *
     * @details Python installs its handler only over SIG_DFL, so PQ's handler
     * is reset and SIGINT blocked until the guard ends
     */
    class SigintRelease
    {
       private:
        bool     _released = false;
        sigset_t _oldMask{};

       public:
        SigintRelease();
        ~SigintRelease();

        MSTD_NO_COPY(SigintRelease);
        MSTD_NO_MOVE(SigintRelease);
    };
}   // namespace utilities::detail
#endif

#endif   // UTILITIES__EMBEDDED_PYTHON_DETAIL_HPP
