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

#include "input/cvFileReader/cvSection.hpp"

#include <mstd/string/join.hpp>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>

#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/cvFileAtomsSection.hpp"
#include "input/cvFileReader/cvFileCvsSection.hpp"
#include "input/cvFileReader/cvFileMassWeightedSection.hpp"
#include "input/cvFileReader/rawCvSpecManager.hpp"
#include "input/cvFileReader/utils.hpp"
#include "stringUtilities.hpp"
#include "strongTypes.hpp"

namespace input::cv
{
    namespace
    {
        /**
         * @brief Constructs an error message for a specific line in the CV
         * input file.
         *
         * @param lineNumber The line number in the input file.
         * @return A formatted error message string indicating the line number.
         */
        std::string lineErrorMessage(size_t lineNumber)
        {
            return std::format("CVInputFile line {}", lineNumber);
        }

        /**
         * @brief true if a label would clash with another column of the CV
         * output file
         */
        void checkReservedLabel(const CVLabel &label, size_t lineNumber)
        {
            if (label == "step" || label == "time" ||
                label.get().starts_with("bias_"))
            {
                throw exc::CVFileException(
                    std::format(
                        "{}: the CV label '{}' is reserved for the output "
                        "file - \"step\", \"time\" and labels starting with "
                        "\"bias_\" are not allowed",
                        lineErrorMessage(lineNumber),
                        label.get()
                    )
                );
            }
        }

        /**
         * @brief the keys of the CV file are written with underscores, the
         * enumerators of the keys are not: mass_weighted -> MassWeighted
         */
        std::optional<CVSectionKey> parseKey(const std::string &key)
        {
            std::string normalized;
            for (const char character : key)
            {
                if (character != '_')
                {
                    normalized += character;
                }
            }

            return CVSectionKeyMeta::from_stringCaseInsensitive(normalized);
        }

        /**
         * @brief true if the CV type knows the key
         */
        bool isKeyAllowed(CVType type, CVSectionKey key)
        {
            switch (key)
            {
                case CVSectionKey::Atoms: return type != CVType::DifferenceCV;
                case CVSectionKey::MassWeighted:
                    return type == CVType::GyrationRadius;
                case CVSectionKey::CVS: return type == CVType::DifferenceCV;
            }

            std::unreachable();
        }

    }   // namespace

    /**
     * @brief Constructs the CV section.
     *
     * @param fileName The name of the file that is read.
     * @param registry The manager that receives the parsed CV specifications.
     */
    CVSection::CVSection(std::string fileName, RawCVSpecManager &registry)
        : BeginEndSection<ExceptionType::CVFileError>(std::move(fileName)),
          _registry(registry)
    {
    }

    /**
     * @brief Returns the title of the CV section.
     *
     * @return The title of the section as a string.
     */
    std::string CVSection::getTitle() const { return "cvs"; }

    /**
     * @brief Processes a section of the CV file.
     *
     * This function parses the line elements, validates them, and registers
     * the CV with the internal registry.
     *
     * @param lineElements The elements of the line to be processed.
     * @param lineNumber The line number in the input file.
     */
    void CVSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.size() < 2)
        {
            throw exc::CVFileException(
                std::format("Line {} has fewer than 2 elements", lineNumber)
            );
        }

        const auto label = CVLabel(lineElements[0]);

        checkReservedLabel(label, lineNumber);

        const auto typeOptional =
            CVTypeMeta::from_stringCaseInsensitive(lineElements[1]);

        if (!typeOptional.has_value())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {} has an invalid CV type: {}",
                    lineNumber,
                    lineElements[1]
                )
            );
        }
        const auto type = typeOptional.value();

        const auto keyValueMap = parseKeyValueLine(
            std::vector<std::string>(
                lineElements.begin() + 2,
                lineElements.end()
            ),
            lineNumber
        );

        if (_registry->contains(label))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: CV with label '{}' already exists in registry",
                    lineNumber,
                    label.get()
                )
            );
        }

        _registerCV(keyValueMap, lineNumber, type, label);
    }

    /**
     * @brief Registers an atomic CV based on the provided key-value map and
     * type.
     *
     * This function parses the atom indices, validates them, and registers
     * the CV with the internal registry.
     *
     * @param keyValueMap The map containing key-value pairs for the CV.
     * @param lineNumber The line number in the input file.
     * @param type The type of the CV
     * @param label The label of the CV.
     */
    void CVSection::_registerCV(
        const std::unordered_map<std::string, std::string> &keyValueMap,
        size_t                                              lineNumber,
        CVType                                              type,
        const CVLabel                                      &label
    ) const
    {
        RawCVSpec rawCV;
        rawCV.label      = label;
        rawCV.lineNumber = lineNumber;
        rawCV.type       = type;

        std::unordered_map<std::string, std::string> unexpectedKeys;

        for (const auto &[key, value] : keyValueMap)
        {
            if (!_registerKey(rawCV, key, value))
            {
                unexpectedKeys.emplace(key, value);
            }
        }

        _checkRequiredKeys(rawCV);

        if (!unexpectedKeys.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: unexpected keys found in CV specification: {}",
                    lineNumber,
                    utilities::toString(unexpectedKeys)
                )
            );
        }

        _registry->add(rawCV);
    }

    /**
     * @brief Parses the value of one key of a CV line into the raw CV.
     *
     * @return false if the CV type does not know the key
     */
    bool CVSection::_registerKey(
        RawCVSpec         &rawCV,
        const std::string &key,
        const std::string &value
    )
    {
        const auto optKey = parseKey(key);
        if (!optKey.has_value() || !isKeyAllowed(rawCV.type, optKey.value()))
        {
            return false;
        }

        switch (optKey.value())
        {
            case CVSectionKey::Atoms:
                CVFileAtomsSection::parseAtomIndices(rawCV, value);
                break;
            case CVSectionKey::MassWeighted:
                CVFileMassWeightedSection::parseMassWeighting(rawCV, value);
                break;
            case CVSectionKey::CVS:
                CVFileCvsSection::parseDependentCVs(rawCV, value);
                break;
        }

        return true;
    }

    /**
     * @brief CVs on atoms need the key atoms
     */
    void CVSection::_checkRequiredKeys(const RawCVSpec &rawCV)
    {
        if (rawCV.type != CVType::DifferenceCV && !rawCV.atoms.isSetBySomeone())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key 'atoms' for CV type {}",
                    rawCV.lineNumber,
                    CVTypeMeta::toString(rawCV.type)
                )
            );
        }
    }

}   // namespace input::cv
