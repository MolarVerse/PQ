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

#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

namespace out
{
    class LogOutput;   // forward declaration
}   // namespace out

class PotentialSettings;   // forward declaration
struct Settings;           // forward declaration

namespace input::parameterFile
{
    class ParameterFileSection;       // forward declaration
    struct ParamterFileProcessData;   // forward declaration

    void readParameterFile(
        const Settings          &settings,
        ParamterFileProcessData &processData,
        out::LogOutput          &logOutput
    );

    /**
     * @class ParameterFileReader
     *
     * @brief reads parameter file and sets the corresponding settings
     *
     */
    class ParameterFileReader
    {
       private:
        std::string   _fileName;
        std::ifstream _fp;

        std::vector<std::unique_ptr<ParameterFileSection>>
            _parameterFileSections;

       public:
        explicit ParameterFileReader(const std::string &filename);
        ~ParameterFileReader();

        void read(ParamterFileProcessData &processData);
        void deleteSection(const ParameterFileSection *section);

        [[nodiscard]] ParameterFileSection *determineSection(
            const std::vector<std::string> &lineElements
        );

        /**************************************
         * standard getter and setter methods *
         **************************************/

        void setFilename(const std::string_view &filename);

        [[nodiscard]]
        std::vector<
            std::unique_ptr<ParameterFileSection>> &getParameterFileSections();
        [[nodiscard]] const std::string            &getFilename() const;
    };

}   // namespace input::parameterFile

#endif   // INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_READER_HPP
