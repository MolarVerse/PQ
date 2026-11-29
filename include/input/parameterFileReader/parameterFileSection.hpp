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

#ifndef INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_SECTION_HPP
#define INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_SECTION_HPP

#include <iosfwd>
#include <mstd/types.hpp>
#include <string>
#include <vector>

namespace ff
{
    class ForceField;   // forward declaration
}   // namespace ff

namespace pot
{
    class NonCoulombPotential;   // forward declaration
}   // namespace pot

class PotentialSettings;   // forward declaration

namespace input::parameterFile
{

    struct ParamterFileProcessData
    {
        mstd::Ref<ff::ForceField>           forceField;
        mstd::Ref<PotentialSettings>        potentialSettings;
        mstd::Ref<pot::NonCoulombPotential> nonCoulombPotential;
    };

    /**
     * @class ParameterFileSection
     *
     * @brief base class for reading parameter file sections
     *
     */
    class ParameterFileSection
    {
       private:
        std::ifstream *_fp = nullptr;

       public:
        virtual ~ParameterFileSection() = default;

        virtual void process(
            std::vector<std::string> &lineElements,
            size_t                   &lineNumber,
            ParamterFileProcessData  &processData
        );

        void endedNormally(bool);

        virtual std::string keyword() = 0;

        virtual void processSection(
            std::vector<std::string> &lineElements,
            size_t                    lineNumber,
            ParamterFileProcessData  &processData
        ) = 0;

        virtual void processHeader(
            std::vector<std::string> &lineElements,
            size_t                    lineNumber,
            ParamterFileProcessData  &processData
        ) = 0;

        void setFp(std::ifstream *file);
    };

}   // namespace input::parameterFile

#endif   // INPUT__PARAMETER_FILE_READER__PARAMETER_FILE_SECTION_HPP
