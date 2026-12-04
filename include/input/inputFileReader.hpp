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

#ifndef INPUT__INPUT_FILE_READER_HPP
#define INPUT__INPUT_FILE_READER_HPP

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "enums/jobtype.hpp"
#include "enums/potential.hpp"
#include "inputFileParser.hpp"
#include "units/unit_types.hpp"

struct Settings;               // forward declaration
class SimulationBoxSettings;   // forward declaration
class ManostatSettings;        // forward declaration
class TimingsSettings;         // forward declaration
class QMSettings;              // forward declaration
class MaceSettings;            // forward declaration
class DftbSettings;            // forward declaration
class ThermostatSettings;      // forward declaration
class KineticsSettings;        // forward declaration
class GeneralSettings;         // forward declaration

/**
 * @brief namespace for reading input files
 *
 */
namespace input
{
    void readInputFile(const std::string_view &fileName, Settings &settings);
    void processEqualSign(std::string &command, size_t lineNumber);

    /**
     * @class InputFileReader
     *
     * @brief reads input file and sets settings
     *
     */
    class InputFileReader
    {
       private:
        std::string _fileName;

        std::vector<std::unique_ptr<InputFileParser>> _parsers;

        size_t _lineNumber = 1;

       public:
        explicit InputFileReader(
            const std::string_view &fileName,
            Settings               &settings,
            bool                    validateFilePaths,
            bool                    resolveBuiltInSlakosPath
        );
        explicit InputFileReader(
            const std::string_view &fileName,
            Settings               &settings
        );

        void read();
        void process(const std::vector<std::string> &lineElements);
        void validateInputConfiguration(const Settings &settings) const;

        /***************************
         * standard setter methods *
         ***************************/

        void setFilename(std::string_view fileName);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] bool getKeywordSet(const std::string &keyword) const;

        [[nodiscard]] std::vector<std::string> getKeywords() const;

       private:
        /******************************
         * input validation functions *
         ******************************/

        static void _validateRequiredKeywords(const Settings &settings);
        void        _validateTimings(const Settings &settings) const;
        void        _validateQM(
                   const QMSettings   &qmSettings,
                   const MaceSettings &maceSettings,
                   const DftbSettings &dftbSettings
               ) const;
        void _validateThermostat(
            const SimulationBoxSettings &simBoxSettings,
            const ThermostatSettings    &thermostatSettings
        ) const;
        void _validateManostat(
            const ManostatSettings &manostatSettings,
            const TimingsSettings  &timings,
            JobType                 jobType
        ) const;
        void _validateReactionFieldCoulomb(
            CoulombLongRangeType longRangeCorrection
        ) const;
        void _validateRingPolymer(JobType jobtype) const;
        [[nodiscard]]
        InputFileParser *_findParser(const std::string &keyword) const;

        static void _validateCellList(
            const Distance        &coulombRadiusCutoff,
            JobType                jobType,
            const GeneralSettings &generalSettings
        );
    };

}   // namespace input

#endif   // INPUT__INPUT_FILE_READER_HPP
