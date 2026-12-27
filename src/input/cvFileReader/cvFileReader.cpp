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

#include "input/cvFileReader/cvFileReader.hpp"

#include "cvs/bias/biasSpec.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/biasSection.hpp"
#include "input/cvFileReader/cvFileFinalizer.hpp"
#include "input/cvFileReader/cvSection.hpp"
#include "input/cvFileReader/rawCvSpecManager.hpp"
#include "input/cvFileReader/utils.hpp"
#include "settings.hpp"

namespace input::cv
{
    /**
     * @brief Reads the CV file and populates the CV and bias specification
     * managers.
     *
     * This function checks if CVS are activated and if the CV file is set by
     * the user. If the conditions are met, it creates a CVFileReader instance
     * to read the file and populate the CVSpecManager and BiasSpecManager
     * accordingly.
     *
     * @param settings The settings containing file and general configurations.
     * @param cvSpecManager The manager responsible for handling CV
     * specifications.
     * @param biasSpecManager The manager responsible for handling bias
     * specifications.
     */
    void readCVFile(
        const Settings        &settings,
        ::cv::CVSpecManager   &cvSpecManager,
        ::cv::BiasSpecManager &biasSpecManager
    )
    {
        if (!settings.generalSettings.get_cvsActivated())
            return;

        if (!settings.fileSettings.is_cvFileSetByUser())
        {
            throw exc::UserInputException(
                "enhanced-sampling = on needs a CV file - please set "
                "\"cv_file\" in the input file"
            );
        }

        CVFileReader reader(settings.fileSettings.get_cvFile());
        reader.read(cvSpecManager, biasSpecManager);
    }

    /**
     * Constructor for CVFileReader.
     *
     * @param fileName The name of the file to be read.
     * @param cvSpecManager The manager responsible for handling CV
     * specifications.
     */
    CVFileReader::CVFileReader(const std::string &fileName)
        : BeginEndReader<ExceptionType::CVFileError>(fileName),
          _rawCVSpecManager(std::make_unique<RawCVSpecManager>()),
          _rawBiasSpecManager(std::make_unique<RawBiasSpecManager>())
    {
        _addSection(std::make_unique<CVSection>(fileName, *_rawCVSpecManager));
        _addSection(
            std::make_unique<BiasSection>(fileName, *_rawBiasSpecManager)
        );
    }

    CVFileReader::~CVFileReader() = default;

    /**
     * @brief Reads the CV file and populates the bias specification manager.
     *
     * This function reads the contents of the CV file, processes the CV and
     * bias sections, and finalizes the bias specifications by transferring
     * them to the provided bias specification manager.
     *
     * @param biasSpecManager The manager to be populated with bias
     * specifications.
     */
    void CVFileReader::read(
        ::cv::CVSpecManager   &cvSpecManager,
        ::cv::BiasSpecManager &biasSpecManager
    )
    {
        BeginEndReader<ExceptionType::CVFileError>::read();
        CVFileFinalizer::finalize(
            *_rawCVSpecManager,
            *_rawBiasSpecManager,
            cvSpecManager,
            biasSpecManager
        );
    }

}   // namespace input::cv
