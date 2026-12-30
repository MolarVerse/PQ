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

#ifndef INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP

#include "strongTypes.hpp"

namespace cv
{
    struct CVValueInfo;
}   // namespace cv

namespace input::cv
{
    struct RawCVSpec;
    class RawCVSpecManager;

    /**
     * @brief Section handler for dependent CVs in CV input files.
     *
     * This class is responsible for parsing and processing the dependent CVs
     * specified within a CV input file. It provides functionality to extract
     * and register dependent CVs for a given raw CV specification.
     */
    class CVFileCvsSection
    {
       private:
        /// the number of CVs a difference CV is made of
        static constexpr std::size_t _nDifferenceDependentCVs = 2;

       public:
        static void parseDependentCVs(
            RawCVSpec         &rawCV,
            const std::string &value
        );

        static void checkDependentCVs(
            const RawCVSpec        &rawCV,
            const RawCVSpecManager &registry
        );

        [[nodiscard]]
        static std::unordered_map<CVLabel, ::cv::CVValueInfo> resolveValueTypes(
            const RawCVSpecManager &registry
        );

       private:
        static void _checkNumberOfDependentCVs(
            const RawCVSpec            &rawCV,
            const std::vector<CVLabel> &dependentCVNames
        );

        static void _checkDependentCVs(
            const RawCVSpec            &rawCV,
            const std::vector<CVLabel> &dependentCVNames,
            const RawCVSpecManager     &registry
        );

        static void _resolveValueType(
            const RawCVSpec                                &rawCV,
            const RawCVSpecManager                         &registry,
            std::unordered_map<CVLabel, ::cv::CVValueInfo> &done,
            std::vector<CVLabel>                           &path
        );

        static ::cv::CVValueInfo _combineValueTypes(
            const RawCVSpec                                      &rawCV,
            const std::vector<CVLabel>                           &inputs,
            const std::unordered_map<CVLabel, ::cv::CVValueInfo> &done
        );

        [[nodiscard]]
        static std::string _formatCycle(
            const std::vector<CVLabel> &path,
            const CVLabel              &label
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP
