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

#ifndef INPUT__CV_FILE_READER__CV_FILE_ATOMS_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_FILE_ATOMS_SECTION_HPP

#include "strongTypes.hpp"

namespace cv
{
    struct CVAtomsRestrictions;
}   // namespace cv

namespace input::cv
{
    struct RawCVSpec;

    /**
     * @brief Handles the atoms section of the CV input file.
     *
     * This class provides functionality to check and validate the atoms
     * defined within a CV specification.
     */
    class CVFileAtomsSection
    {
       public:
        static void checkAtoms(const RawCVSpec &rawCVSpec);

        static void parseAtomIndices(
            RawCVSpec         &rawCV,
            const std::string &value
        );

       private:
        static void _checkNumberOfAtoms(
            const RawCVSpec                    &rawCVSpec,
            const std::vector<GlobalAtomIndex> &atoms,
            const ::cv::CVAtomsRestrictions    &restrictions
        );

        static void _checkDuplicatedAtoms(
            const RawCVSpec                    &rawCVSpec,
            const std::vector<GlobalAtomIndex> &atoms,
            const ::cv::CVAtomsRestrictions    &restrictions
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_ATOMS_SECTION_HPP
