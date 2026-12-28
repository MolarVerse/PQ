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

#ifndef INPUT__CV_FILE_READER__CV_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_SECTION_HPP

#include <mstd/types.hpp>
#include <string>

#include "cvs/cv/cvSettings.hpp"
#include "enums/cv.hpp"
#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"
#include "strongTypes.hpp"

namespace cv
{
    class CVSpecManager;
}   // namespace cv

namespace input::cv
{
    /**
     * @brief Section handler for collective variable (CV) specifications in CV
     * input files
     *
     * This class is responsible for parsing and processing the CV section
     * of a CV input file. It interacts with the CVSpecManager to register
     * the parsed CV specifications.
     */
    class CVSection : public BeginEndSection<ExceptionType::CVFileError>
    {
        mstd::Ref<::cv::CVSpecManager> _registry;

       public:
        CVSection(std::string fileName, ::cv::CVSpecManager &registry);

        [[nodiscard]]
        std::string getTitle() const override;

       private:
        void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _registerAtomicCV(
            std::unordered_map<std::string, std::string> keyValueMap,
            size_t                                       lineNumber,
            CVType                                       type,
            const CVLabel                               &label
        ) const;

        [[nodiscard]]
        static std::vector<GlobalAtomIndex> _parseAtomIndices(
            std::unordered_map<std::string, std::string> &keyValueMap,
            size_t                                        lineNumber,
            CVType                                        type
        );

        static void _parseMassWeighting(
            std::unordered_map<std::string, std::string> &keyValueMap,
            size_t                                        lineNumber,
            CVType                                        type,
            ::cv::CVSettings                             &settings
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_SECTION_HPP
