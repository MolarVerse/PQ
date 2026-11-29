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

#include "inputFileReader.hpp"

#include <algorithm>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "MMInputParser.hpp"
#include "QMInputParser.hpp"
#include "cellListInputParser.hpp"
#include "constraintsInputParser.hpp"
#include "convergenceInputParser.hpp"
#include "coulombLongRangeInputParser.hpp"
#include "exceptions.hpp"
#include "filesInputParser.hpp"
#include "generalInputParser.hpp"
#include "hessianInputParser.hpp"
#include "hybridInputParser.hpp"
#include "inputRegistry.hpp"
#include "integratorInputParser.hpp"
#include "manostatInputParser.hpp"
#include "optInputParser.hpp"
#include "outputInputParser.hpp"
#include "resetKineticsInputParser.hpp"
#include "ringPolymerInputParser.hpp"
#include "settings.hpp"
#include "simulationBoxInputParser.hpp"
#include "stdoutOutput.hpp"
#include "stringUtilities.hpp"
#include "thermostatInputParser.hpp"
#include "timingsInputParser.hpp"
#include "virialInputParser.hpp"

namespace input
{
    namespace
    {
        /**
         * @brief throws if the input file cannot be opened
         *
         * @param fileName
         *
         * @throw exc::InputFileException if file not found
         */
        void checkInputFileExists(const std::string &fileName)
        {
            if (std::ifstream(fileName).fail())
            {
                throw exc::InputFileException(
                    "\"" + fileName + "\"" + " File not found"
                );
            }
        }
    }   // namespace

    /**
     * @brief Construct a new Input File Reader:: Input File Reader object
     *
     * @details adds all parsers to the _parsers vector
     *
     * @param fileName
     * @param settings
     */
    InputFileReader::InputFileReader(
        const std::string_view &fileName,
        Settings               &settings
    )
        : InputFileReader(fileName, settings, true, true)
    {
    }

    /**
     * @brief Construct a new Input File Reader:: Input File Reader object
     *
     * @details adds all parsers to the _parsers vector
     *
     * @param fileName
     * @param settings
     * @param validateFilePaths
     * @param resolveBuiltInSlakosPath
     */
    InputFileReader::InputFileReader(
        const std::string_view &fileName,
        Settings               &settings,
        bool                    validateFilePaths,
        bool                    resolveBuiltInSlakosPath
    )
        : _fileName(fileName)
    {
        // TODO(97gamjak): https://github.com/MolarVerse/PQ/issues/909
        _parsers.push_back(
            std::make_unique<CellListInputParser>(settings.generalSettings)
        );
        _parsers.push_back(
            std::make_unique<ConstraintsInputParser>(settings.constraintSettings
            )
        );
        _parsers.push_back(
            std::make_unique<CoulombLongRangeInputParser>(
                settings.potentialSettings
            )
        );
        _parsers.push_back(
            std::make_unique<FilesInputParser>(
                validateFilePaths,
                settings.fileSettings,
                settings.generalSettings
            )
        );
        _parsers.push_back(
            std::make_unique<MMInputParser>(
                settings.waterModelSettings,
                settings.forceFieldSettings,
                settings.potentialSettings
            )
        );
        _parsers.push_back(
            std::make_unique<GeneralInputParser>(settings.generalSettings)
        );
        _parsers.push_back(
            std::make_unique<HessianInputParser>(settings.hessianSettings)
        );
        _parsers.push_back(
            std::make_unique<IntegratorInputParser>(
                settings.referenceSettings,
                settings.generalSettings
            )
        );
        _parsers.push_back(
            std::make_unique<ManostatInputParser>(settings.manostatSettings)
        );
        _parsers.push_back(
            std::make_unique<OutputInputParser>(settings.outputFiles)
        );
        _parsers.push_back(
            std::make_unique<ResetKineticsInputParser>(settings.resetKinetics)
        );
        _parsers.push_back(
            std::make_unique<SimulationBoxInputParser>(
                settings.simulationBoxSettings,
                settings.potentialSettings
            )
        );
        _parsers.push_back(
            std::make_unique<ThermostatInputParser>(
                settings.thermostatSettings,
                settings.noseHooverSettings,
                settings.kinetics
            )
        );
        _parsers.push_back(
            std::make_unique<TimingsInputParser>(settings.timings)
        );
        _parsers.push_back(
            std::make_unique<VirialInputParser>(settings.manostatSettings)
        );
        _parsers.push_back(
            std::make_unique<HybridInputParser>(settings.hybridSettings)
        );
        _parsers.push_back(
            std::make_unique<RingPolymerInputParser>(
                settings.ringPolymerSettings
            )
        );
        _parsers.push_back(
            std::make_unique<ConvInputParser>(settings.convSettings)
        );
        _parsers.push_back(
            std::make_unique<OptInputParser>(settings.optimizerSettings)
        );
        _parsers.push_back(
            std::make_unique<QMInputParser>(
                resolveBuiltInSlakosPath,
                settings.referenceSettings,
                settings.qmSettings,
                settings.maceSettings,
                settings.fennolSettings,
                settings.dftbSettings,
                settings.xtbSettings,
                settings.externalQMSettings
            )
        );

    }

    /**
     * @brief process command
     *
     * @details finds the parser that registered the keyword and lets its
     * registry parse the line
     *
     * @param lineElements
     *
     * @throw exc::InputFileException if keyword is not recognised
     */
    void InputFileReader::process(const std::vector<std::string> &lineElements)
    {
        const auto &original_keyword = lineElements[0];
        const auto  keyword          = normalizeKeyName(original_keyword);

        auto *parser = _findParser(keyword);

        if (parser == nullptr)
        {
            throw exc::InputFileException(
                std::format(
                    "Invalid keyword \"{}\" at line {}",
                    original_keyword,
                    _lineNumber
                )
            );
        }

        try
        {
            parser->getRegistry().parseLine(lineElements, _lineNumber);
        }
        catch (exc::PQException &exception)
        {
            exception.setLineNumber(_lineNumber);
            throw;
        }
        catch (const std::invalid_argument &)
        {
            throw exc::InputFileException(
                std::format(
                    R"(Invalid value "{}" for keyword "{}")",
                    lineElements[2],
                    original_keyword
                ),
                _lineNumber
            );
        }
        catch (const std::out_of_range &)
        {
            throw exc::InputFileException(
                std::format(
                    R"(Value "{}" for keyword "{}" is out of range)",
                    lineElements[2],
                    original_keyword
                ),
                _lineNumber
            );
        }
    }

    /**
     * @brief read input file
     *
     * @details Reads input file line by line. One line can consist of multiple
     * commands separated by semicolons. For each command the process() function
     * is called.
     *
     * @note Also single command lines have to be terminated with a semicolon.
     * '#' is used for comments as in all other file formats.
     *
     * @throw exc::InputFileException if file not found
     */
    void InputFileReader::read()
    {
        checkInputFileExists(_fileName);

        std::ifstream inputFile(_fileName);

        std::string line;

        while (getline(inputFile, line))
        {
            line = utilities::removeComments(line, "#");

            if (line.empty())
            {
                ++_lineNumber;
                continue;
            }

            auto processInputCommand = [this](auto &command)
            {
                processEqualSign(command, _lineNumber);

                const auto lineElements = utilities::splitString(command);
                if (!lineElements.empty())
                    process(lineElements);
            };

            try
            {
                std::ranges::for_each(
                    utilities::getLineCommands(line, _lineNumber),
                    processInputCommand
                );
            }
            catch (exc::PQException &exception)
            {
                exception.setLineNumber(_lineNumber);
                throw;
            }

            ++_lineNumber;
        }
    }

    /**
     * @brief wrapper function to construct InputFileReader and call read() and
     * validateInputConfiguration()
     *
     * @param fileName
     * @param settings
     *
     */
    void readInputFile(const std::string_view &fileName, Settings &settings)
    {
        // check first so that nothing is written to stdout for a missing file
        checkInputFileExists(std::string(fileName));

        out::StdoutOutput::writeRead("Input File", std::string(fileName));

        InputFileReader inputFileReader(fileName, settings);
        inputFileReader.read();
        inputFileReader.validateInputConfiguration(settings);
    }

    /**
     * @brief process equal sign
     *
     * @details replaces equal sign with " = " to make sure that the equal sign
     * is always surrounded by spaces
     *
     * @param command
     * @param lineNumber
     *
     * @throw exc::InputFileException if equal sign is missing
     */
    void processEqualSign(std::string &command, size_t lineNumber)
    {
        const auto equalSignPos = command.find('=');
        if (equalSignPos != std::string::npos)
            command.replace(equalSignPos, 1, " = ");

        else
        {
            throw exc::InputFileException(
                std::format(
                    "Missing equal sign in command \"{}\" in line {}",
                    command,
                    lineNumber
                )
            );
        }
    }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief sets the input file name
     *
     * @param fileName
     */
    void InputFileReader::setFilename(std::string_view fileName)
    {
        _fileName = fileName;
    }

    /**
     * @brief get whether the keyword has been set in input
     *
     * @param keyword
     * @return bool
     */
    bool InputFileReader::getKeywordSet(const std::string &keyword) const
    {
        const auto *parser = _findParser(normalizeKeyName(keyword));

        return parser != nullptr && parser->getRegistry().isSet(keyword);
    }

    /**
     * @brief get all keywords that the parsers registered
     *
     * @return the normalized keywords, sorted
     */
    std::vector<std::string> InputFileReader::getKeywords() const
    {
        std::vector<std::string> keywords;

        for (const auto &parser : _parsers)
        {
            const auto names = parser->getRegistry().keys();
            keywords.insert(keywords.end(), names.begin(), names.end());
        }

        std::ranges::sort(keywords);

        return keywords;
    }

    /**
     * @brief find the parser that registered a keyword
     *
     * @param keyword the normalized keyword
     * @return the parser, nullptr if no parser knows the keyword
     */
    InputFileParser* InputFileReader::_findParser(
        const std::string& keyword
    ) const
    {
        const auto parser = std::ranges::find_if(
            _parsers,
            [&keyword](const auto &candidate)
            { return candidate->getRegistry().contains(keyword); }
        );

        return parser == _parsers.end() ? nullptr : parser->get();
    }

}   // namespace input
