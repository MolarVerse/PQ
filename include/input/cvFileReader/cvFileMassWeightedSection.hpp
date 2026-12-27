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

#ifndef INPUT_CVFILE_READER_CVFILEMASSWEIGHTEDSECTION_HPP
#define INPUT_CVFILE_READER_CVFILEMASSWEIGHTEDSECTION_HPP

namespace input::cv
{
    struct RawCVSpec;

    /**
     * @brief Handles the mass-weighted section of the CV input file.
     *
     * This class provides functionality to parse and validate the mass-weighted
     * specification within a CV input file.
     */
    class CVFileMassWeightedSection
    {
       public:
        static void parseMassWeighting(
            RawCVSpec         &rawCV,
            const std::string &value
        );

        static void checkMassWeighting(RawCVSpec &rawCV);
    };
}   // namespace input::cv

#endif   // INPUT_CVFILE_READER_CVFILEMASSWEIGHTEDSECTION_HPP
