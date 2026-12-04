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

#ifndef INPUT__PARAMETER_FILE_READER__TYPES_SECTION_HPP
#define INPUT__PARAMETER_FILE_READER__TYPES_SECTION_HPP

#include <mstd/types.hpp>
#include <string>

#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"

class PotentialSettings;

namespace input::parameterFile
{
    /**
     * @class TypesSection
     *
     * @brief reads types line section of parameter file
     *
     */
    class TypesSection
        : public BeginEndSection<ExceptionType::ParameterFileError>
    {
       private:
        mstd::Ref<PotentialSettings> _potentialSettings;

       public:
        TypesSection(
            std::string        fileName,
            PotentialSettings &potentialSettings
        );

        [[nodiscard]]
        std::string getTitle() const override;

       private:
        void _processHeader(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        [[nodiscard]]
        bool _isHeaderOnly() const override
        {
            return true;
        }
    };

}   // namespace input::parameterFile

#endif   // INPUT__PARAMETER_FILE_READER__TYPES_SECTION_HPP
