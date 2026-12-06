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

#ifndef INPUT__INPUT_FILE_PARSER__INPUT_REGISTRY_HPP
#define INPUT__INPUT_FILE_PARSER__INPUT_REGISTRY_HPP

#include "inputParam.hpp"

namespace input
{
    /**
     * @brief the name under which a key is registered and looked up: lower
     * case, with "_" instead of "-"
     *
     * @param name the name as written in the input file or in the metadata
     * @return the normalized name
     */
    [[nodiscard]]
    std::string normalizeKeyName(const std::string &name);

    /**
     * @class InputRegistry
     *
     * @brief owns a set of InputKey<T> instances for one InputFileParser
     * subclass: register once with defaults, parse lines, query later
     *
     */
    class InputRegistry
    {
       private:
        std::unordered_map<std::string, std::unique_ptr<InputKeyBase>> _keys;
        std::unordered_map<std::string, std::unique_ptr<DeprecatedInputKey>>
            _deprecatedKeys;

       public:
        template <typename T>
        InputKey<T> &registerKey(const KeyRegistry<T> &keyRegistry);

        void registerDeprecatedKey(const DeprecatedInputKey &deprecatedKey);

        void parseLine(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        );

        [[nodiscard]]
        bool contains(const std::string &name) const;

        [[nodiscard]]
        bool isSet(const std::string &name) const;

        [[nodiscard]]
        std::vector<std::string> keys() const;

        template <typename T>
        [[nodiscard]]
        const InputKey<T> &get(const std::string &name) const;

        [[nodiscard]]
        std::vector<std::string> describeAll() const;

        void clearValues();
    };
}   // namespace input

#ifndef INPUT__INPUT_FILE_PARSER__INPUT_REGISTRY_TPP
#include "inputRegistry.tpp"
#endif

#endif   // INPUT__INPUT_FILE_PARSER__INPUT_REGISTRY_HPP
