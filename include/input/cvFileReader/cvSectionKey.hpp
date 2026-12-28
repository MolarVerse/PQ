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

#ifndef INPUT__CV_FILE_READER__CV_SECTION_KEY_HPP
#define INPUT__CV_FILE_READER__CV_SECTION_KEY_HPP

#include <cstdint>
#include <mstd/enum.hpp>

#define CV_SECTION_KEYS(X) X(Atoms) X(MassWeighted) X(CVS)

MSTD_ENUM(CVSectionKey, std::uint8_t, CV_SECTION_KEYS);

#undef CV_SECTION_KEYS

#endif   // INPUT__CV_FILE_READER__CV_SECTION_KEY_HPP
