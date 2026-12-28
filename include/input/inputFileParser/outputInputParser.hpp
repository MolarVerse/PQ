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

#ifndef INPUT__INPUT_FILE_PARSER__OUTPUT_INPUT_PARSER_HPP
#define INPUT__INPUT_FILE_PARSER__OUTPUT_INPUT_PARSER_HPP

#include <mstd/types.hpp>

#include "inputFileParser.hpp"

class OutputFileSettings;

namespace input
{
    /**
     * @brief OutputInputParser inherits from InputFileParser
     *
     * @details Parses the output commands in the input file
     *
     */
    class OutputInputParser : public InputFileParser
    {
        mstd::Ref<OutputFileSettings> _outputFileSettings;

       public:
        explicit OutputInputParser(OutputFileSettings &outputFileSettings);

        void addOverwriteOutputKeyword();
        void addIncludeOutputMetadataKeyword();
        void addAsyncOutputKeyword();
        void addTrajectoryFormatKeyword();
        void addOutputFrequencyKeyword();
        void addFilePrefixKeyword();

        void addLogFileNameKeyword();
        void addReferenceFileNameKeyword();
        void addInfoFileNameKeyword();
        void addEnergyFileNameKeyword();
        void addInstantEnergyFileNameKeyword();
        void addTrajectoryFileNameKeyword();
        void addHybridCenterFileNameKeyword();
        void addVelocityFileNameKeyword();
        void addForceFileNameKeyword();
        void addRestartFileNameKeyword();
        void addChargeFileNameKeyword();
        void addExtxyzFileNameKeyword();
        void addH5mdFileNameKeyword();
        void addAseTrajFileNameKeyword();
        void addZarrTrajFileNameKeyword();
        void addMomentumFileNameKeyword();
        void addVirialFileNameKeyword();
        void addStressFileNameKeyword();
        void addBoxFileNameKeyword();
        void addTimingsFileNameKeyword();
        void addOptFileNameKeyword();

        void addRPMDRestartFileNameKeyword();
        void addRPMDTrajectoryFileNameKeyword();
        void addRPMDVelocityFileNameKeyword();
        void addRPMDForceFileNameKeyword();
        void addRPMDChargeFileNameKeyword();
        void addRPMDEnergyFileNameKeyword();

        void addHessianFileKeyword();
        void addHessianInfoFileKeyword();

        void addCVFileNameKeyword();
    };

}   // namespace input

#endif   // INPUT__INPUT_FILE_PARSER__OUTPUT_INPUT_PARSER_HPP
