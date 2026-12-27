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
#include "cvs/cv/cvSettings.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/biasSection.hpp"
#include "input/cvFileReader/cvFileFinalizer.hpp"
#include "input/cvFileReader/cvSection.hpp"
#include "input/cvFileReader/utils.hpp"
#include "settings.hpp"
#include "units/units.hpp"

namespace input::cv
{
    namespace
    {
        // ranges of the targets in degrees
        constexpr double MAX_ANGLE_TARGET    = 180.0;
        constexpr double MIN_DIHEDRAL_TARGET = -180.0;
        constexpr double MAX_DIHEDRAL_TARGET = 360.0;

        /**
         * @brief Adds a harmonic bias specification to the bias spec manager.
         *
         * This function converts the raw harmonic specification into the
         * appropriate unit system and adds it to the bias specification manager
         * based on the CV type.
         *
         * @param biasSpecManager The manager responsible for handling bias
         * specifications.
         * @param rawBiasSpec The raw harmonic specification to be added.
         * @param cvType The type of collective variable (CV) associated with
         * the harmonic specification.
         */
        void addHarmonic(
            ::cv::BiasSpecManager &biasSpecManager,
            const RawHarmonicSpec &rawBiasSpec,
            CVType                 cvType
        )
        {
            switch (cvType)
            {
                case CVType::Distance:
                case CVType::GyrationRadius:
                {
                    biasSpecManager.add(
                        ::cv::HarmonicSpec<Distance>{
                            .cv     = rawBiasSpec.cv,
                            .target = rawBiasSpec.target * angstrom,
                            .k      = rawBiasSpec.k * kcal_per_mol /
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
                            .cv     = rawBiasSpec.cv,
                            .target = rawBiasSpec.target * deg,
                            .k      = rawBiasSpec.k * kcal_per_mol / (rad * rad)
                        }
                    );
                    break;
                }
                case CVType::DifferenceCV: break;
            }
        }
    }   // namespace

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
                            _checkTarget(arg, cvSpec);

                            switch (cvSpec.type)
                            {
                                case CVType::Distance:
                                case CVType::GyrationRadius:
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
                                    "Line {}: the bias uses the CV '{}', which "
                                    "is not defined in the section CVS",
                                    arg.lineNumber,
                                    arg.cv.get()
                                )
                            );
                        }
                    }
                },
                bias
            );
        }
    }

    /**
     * @brief Checks that a CV can reach the target of its bias.
     *
     * @details The bias section can precede the section of the CVs, so the type
     * of the CV is only known after both sections are read. Dihedrals accept
     * both common conventions, -180 to 180 and 0 to 360 degrees.
     *
     * @param bias The bias with the target as given in the file.
     * @param type The type of the CV the bias acts on.
     */
    void CVFileReader::_checkTarget(
        const RawHarmonicSpec &bias,
        const ::cv::CVSpec    &spec
    )
    {
        switch (spec.type)
        {
            case CVType::Distance:
            case CVType::GyrationRadius:
            {
                if (bias.target < 0.0)
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: the target of a bias on a distance "
                            "must not be negative, got {}",
                            bias.lineNumber,
                            bias.target
                        )
                    );
                }
                break;
            }
            case CVType::Angle:
            {
                if (bias.target < 0.0 || bias.target > MAX_ANGLE_TARGET)
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: the target of a bias on an angle has to "
                            "be between 0 and {} degrees, got {}",
                            bias.lineNumber,
                            MAX_ANGLE_TARGET,
                            bias.target
                        )
                    );
                }
                break;
            }
            case CVType::Dihedral:
            {
                if (bias.target < MIN_DIHEDRAL_TARGET ||
                    bias.target > MAX_DIHEDRAL_TARGET)
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: the target of a bias on a dihedral has "
                            "to be between {} and {} degrees, got {}",
                            bias.lineNumber,
                            MIN_DIHEDRAL_TARGET,
                            MAX_DIHEDRAL_TARGET,
                            bias.target
                        )
                    );
                }
                break;
            }
            case CVType::DifferenceCV: break;
        }
    }

}   // namespace input::cv
