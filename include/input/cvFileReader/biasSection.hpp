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

#ifndef INPUT__CV_FILE_READER__BIAS_SECTION_HPP
#define INPUT__CV_FILE_READER__BIAS_SECTION_HPP

#include <mstd/types.hpp>
#include <vector>

#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"

namespace input::cv
{
    class RawBiasSpecManager;

    /**
     * @brief Section handler for bias specifications in CV input files
     *
     * This class is responsible for parsing and processing the bias section
     * of a CV input file. It interacts with the RawBiasSpecManager to register
     * the parsed bias specifications.
     */
    class BiasSection : public BeginEndSection<ExceptionType::CVFileError>
    {
       private:
        mstd::Ref<RawBiasSpecManager> _registry;

       public:
        BiasSection(std::string fileName, RawBiasSpecManager &registry);

        [[nodiscard]]
        std::string getTitle() const override;

       private:
        void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _parseHarmonicBias(
            std::unordered_map<std::string, std::string> keyValueMap,
            size_t                                       lineNumber
        ) const;

        std::optional<std::pair<double, size_t>> _parseSteeredBiasAddons(
            std::unordered_map<std::string, std::string> &keyValueMap,
            const std::string                            &originalContext,
            size_t                                        lineNumber
        ) const;

        template <typename T>
        [[nodiscard]]
        T _getKeyValueAndErase(
            std::unordered_map<std::string, std::string> &keyValueMap,
            const std::string                            &key,
            const std::string                            &context,
            size_t                                        lineNumber
        ) const;

        template <typename T>
        [[nodiscard]]
        std::optional<T> _getKeyValueAndEraseIfPresent(
            std::unordered_map<std::string, std::string> &keyValueMap,
            const std::string                            &key,
            const std::string                            &context,
            size_t                                        lineNumber
        ) const;
    };

}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__BIAS_SECTION_HPP
