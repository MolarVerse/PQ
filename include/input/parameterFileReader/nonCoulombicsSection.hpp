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

#ifndef INPUT__PARAMETER_FILE_READER__NON_COULOMBICS_SECTION_HPP
#define INPUT__PARAMETER_FILE_READER__NON_COULOMBICS_SECTION_HPP

#include <mstd/types.hpp>
#include <string>
#include <vector>

#include "input/common/beginEndSection.hpp"

class PotentialSettings;   // forward declaration

namespace pot
{
    class ForceFieldNonCoulomb;   // forward declaration
}   // namespace pot

struct TestNonCoulombicsSectionUtils;

namespace input::parameterFile
{
    /**
     * @class NonCoulombicsSection
     *
     * @brief reads non-coulombics section of parameter file
     *
     */
    class NonCoulombicsSection
        : public BeginEndSection<ExceptionType::ParameterFileError>
    {
       private:
        static constexpr auto               *_title = "noncoulombics";
        mstd::Ref<PotentialSettings>         _potentialSettings;
        mstd::Ref<pot::ForceFieldNonCoulomb> _nonCoulombPotential;

       public:
        NonCoulombicsSection(
            std::string                fileName,
            PotentialSettings         &potentialSettings,
            pot::ForceFieldNonCoulomb &nonCoulombPotential
        );

        [[nodiscard]]
        std::string getTitle() const override;

        [[nodiscard]]
        static std::string getTitleStatic();

       private:
        void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _processHeader(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _processLJ(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const;

        void _processBuckingham(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const;

        void _processMorse(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const;

        friend struct ::TestNonCoulombicsSectionUtils;
    };

}   // namespace input::parameterFile

#endif   // INPUT__PARAMETER_FILE_READER__NON_COULOMBICS_SECTION_HPP
