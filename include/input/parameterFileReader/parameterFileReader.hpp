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

#ifndef INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_READER_HPP
#define INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_READER_HPP

#include <mstd/utils/members.hpp>
#include <string>

#include "input/common/beginEndReader.hpp"

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

class PotentialSettings;   // forward declaration
struct Settings;           // forward declaration

namespace pot
{
    class ForceFieldNonCoulomb;   // forward declaration
}   // namespace pot
namespace ff
{
    class ForceField;   // forward declaration
}   // namespace ff

namespace input::parameterFile
{
    class ParameterFileSection;   // forward declaration

    void readParameterFile(
        Settings                  &settings,
        pot::ForceFieldNonCoulomb *forceFieldNonCoulomb,
        ff::ForceField            *forceField,
        out::LogOutput            &logOutput
    );

    /**
     * @class ParameterFileReader
     *
     * @brief reads parameter file and sets the corresponding settings
     *
     */
    class ParameterFileReader
        : public BeginEndReader<ExceptionType::ParameterFileError>
    {
       public:
        explicit ParameterFileReader(
            const std::string         &fileName,
            PotentialSettings         &potentialSettings,
            pot::ForceFieldNonCoulomb *forceFieldNonCoulomb,
            ff::ForceField            *forceField
        );
    };

}   // namespace input::parameterFile

#endif   // INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_READER_HPP
