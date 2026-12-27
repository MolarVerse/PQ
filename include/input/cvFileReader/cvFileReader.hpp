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

#ifndef INPUT__CV_FILE_READER__CV_FILE_READER_HPP
#define INPUT__CV_FILE_READER__CV_FILE_READER_HPP

#include <mstd/types.hpp>

#include "exceptionTypes.hpp"
#include "input/common/beginEndReader.hpp"

namespace cv
{
    class CVSpecManager;
    class BiasSpecManager;
    struct CVSpec;
}   // namespace cv

struct Settings;

namespace input::cv
{
    class RawBiasSpecManager;
    class RawCVSpecManager;
    struct RawHarmonicSpec;

    void readCVFile(
        const Settings        &settings,
        ::cv::CVSpecManager   &cvSpecManager,
        ::cv::BiasSpecManager &biasSpecManager
    );

    /**
     * @brief Reader for CV input files
     *
     * This class handles the reading and parsing of CV input files. It manages
     * the raw bias specifications and interacts with the CVSpecManager and
     * BiasSpecManager to register the parsed specifications.
     */
    class CVFileReader : public BeginEndReader<ExceptionType::CVFileError>
    {
        std::unique_ptr<RawCVSpecManager>   _rawCVSpecManager;
        std::unique_ptr<RawBiasSpecManager> _rawBiasSpecManager;

       public:
        explicit CVFileReader(const std::string &fileName);
        ~CVFileReader() override;

        void read(
            ::cv::CVSpecManager   &cvSpecManager,
            ::cv::BiasSpecManager &biasSpecManager
        );

       private:
        void _finalize(::cv::BiasSpecManager &biasSpecManager);

        static void _checkTarget(
            const RawHarmonicSpec &bias,
            const ::cv::CVSpec    &spec
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_READER_HPP
