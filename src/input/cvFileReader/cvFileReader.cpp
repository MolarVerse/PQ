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
#include "cvs/cv/cvSpec.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/biasSection.hpp"
#include "input/cvFileReader/cvSection.hpp"
#include "input/cvFileReader/utils.hpp"
#include "settings.hpp"
#include "units/units.hpp"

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
                "CV file not set by user but CVS are activated."
            );
        }

        CVFileReader reader(settings.fileSettings.get_cvFile(), cvSpecManager);
        reader.read(biasSpecManager);
    }

    /**
     * Constructor for CVFileReader.
     *
     * @param fileName The name of the file to be read.
     * @param cvSpecManager The manager responsible for handling CV
     * specifications.
     */
    CVFileReader::CVFileReader(
        const std::string   &fileName,
        ::cv::CVSpecManager &cvSpecManager
    )
        : BeginEndReader<ExceptionType::CVFileError>(fileName),
          _rawBiasSpecManager(std::make_unique<RawBiasSpecManager>()),
          _cvSpecManager(cvSpecManager)
    {
        _addSection(std::make_unique<CVSection>(fileName, cvSpecManager));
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
    void CVFileReader::read(::cv::BiasSpecManager &biasSpecManager)
    {
        BeginEndReader<ExceptionType::CVFileError>::read();
        _finalize(biasSpecManager);
    }

    /**
     * @brief Finalizes the bias specifications by transferring them from the
     * raw bias specification manager to the provided bias specification
     * manager.
     *
     * @param biasSpecManager The manager to be populated with finalized bias
     * specifications.
     */
    void CVFileReader::_finalize(::cv::BiasSpecManager &biasSpecManager)
    {
        const auto biases = _rawBiasSpecManager->getSpecs();

        for (const auto &bias : biases)
        {
            std::visit(
                [&](auto &&arg)
                {
                    using T = std::decay_t<decltype(arg)>;
                    if constexpr (std::is_same_v<T, RawHarmonicSpec>)
                    {
                        const auto cvSpecOpt =
                            _cvSpecManager->getCVSpec(arg.cv);
                        if (cvSpecOpt.has_value())
                        {
                            const auto &cvSpec = cvSpecOpt.value();
                            switch (cvSpec.type)
                            {
                                case CVType::Distance:
                                {
                                    biasSpecManager.add(
                                        ::cv::HarmonicSpec<Distance>{
                                            arg.cv,
                                            arg.target * angstrom,
                                            arg.k * kcal_per_mol /
                                                (angstrom * angstrom)
                                        }
                                    );
                                    break;
                                }
                                case CVType::Angle:
                                case CVType::Dihedral:
                                {
                                    biasSpecManager.add(
                                        ::cv::HarmonicSpec<Angle>{
                                            arg.cv,
                                            arg.target * deg,
                                            arg.k * kcal_per_mol / (rad * rad)
                                        }
                                    );
                                    break;
                                }
                            }
                        }
                        else
                        {
                            throw exc::CVFileException(
                                std::format(
                                    "CV {} not found in registry for bias in "
                                    "line {}",
                                    arg.cv.toString(),
                                    arg.lineNumber
                                )
                            );
                        }
                    }
                },
                bias
            );
        }
    }

}   // namespace input::cv
