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

#include "cvs/cv/cvRestrictions.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "indexSelection.hpp"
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

    }   // namespace

    /**
     * @brief Constructs the CV section.
     *
     * @param fileName The name of the file that is read.
     * @param registry The manager that receives the parsed CV specifications.
     */
    CVSection::CVSection(std::string fileName, ::cv::CVSpecManager &registry)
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

        switch (type)
        {
            case CVType::Angle:
            case CVType::Distance:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
                _registerAtomicCV(keyValueMap, lineNumber, type, label);
                break;
        }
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
    void CVSection::_registerAtomicCV(
        std::unordered_map<std::string, std::string> keyValueMap,
        size_t                                       lineNumber,
        CVType                                       type,
        const CVLabel                               &label
    ) const
    {
        const auto atomIndices =
            _parseAtomIndices(keyValueMap, lineNumber, type);
        const auto lineError = lineErrorMessage(lineNumber);

        const auto restrictions = ::cv::getCVRestrictions(type);
        ::cv::checkNumberOfAtoms<ExceptionType::CVFileError>(
            restrictions,
            atomIndices.size(),
            label,
            lineError
        );
        ::cv::checkDuplicatedAtoms<ExceptionType::CVFileError>(
            atomIndices,
            restrictions,
            label,
            lineError
        );

        auto settings = ::cv::makeCVSettings(type);
        if (restrictions.massWeightedAllowed)
            _parseMassWeighting(keyValueMap, lineNumber, type, settings);

        if (!keyValueMap.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: unexpected keys found in CV specification: {}",
                    lineNumber,
                    utilities::toString(keyValueMap)
                )
            );
        }

        ::cv::CVSpec spec{
            .label       = label,
            .type        = type,
            .atomIndices = atomIndices,
            .settings    = settings
        };

        const auto &existing = _registry->getCVSpec(label);
        if (existing.has_value())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: CV with label '{}' already exists in registry",
                    lineNumber,
                    label.get()
                )
            );
        }
        _registry->addCVSpec(spec);
    }

    /**
     * @brief Parses the atom indices for a CV from the key-value map.
     *
     * This function extracts the atom indices specified under the "atoms" key,
     * validates them, and returns them as a vector of AtomIndex objects.
     *
     * @param keyValueMap The map containing key-value pairs for the CV.
     * @param lineNumber The line number in the input file.
     * @param type The type of the CV (Angle, Distance, Dihedral).
     * @return A vector of AtomIndex objects representing the parsed atom
     * indices.
     */
    std::vector<GlobalAtomIndex> CVSection::_parseAtomIndices(
        std::unordered_map<std::string, std::string> &keyValueMap,
        size_t                                        lineNumber,
        CVType                                        type
    )
    {
        const auto *key = "atoms";
        if (!keyValueMap.contains(key))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key '{}' for CV type {}",
                    lineNumber,
                    key,
                    CVTypeMeta::toString(type)
                )
            );
        }
        const auto atomsValue = keyValueMap.at(key);
        const auto selection  = utilities::parseIndexList(atomsValue);

        if (selection.error != SelectionError::None)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid atom indices '{}' for CV type {}: {}",
                    lineNumber,
                    atomsValue,
                    CVTypeMeta::toString(type),
                    utilities::describeSelectionError(
                        selection.error,
                        atomsValue
                    )
                )
            );
        }

        std::vector<GlobalAtomIndex> atomIndices;
        atomIndices.reserve(selection.indices.size());

        for (const auto index : selection.indices)
        {
            if (index < 1)
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: atom index {} is invalid, indices are "
                        "1-based",
                        lineNumber,
                        index
                    )
                );
            }
            atomIndices.emplace_back(static_cast<size_t>(index) - 1);
        }

        keyValueMap.erase(key);
        return atomIndices;
    }

    /**
     * @brief Parse the mass weighting option from the CV section
     *
     * @param keyValueMap The map of key-value pairs from the CV section
     * @param lineNumber The line number in the input file for error reporting
     * @param type The type of collective variable
     * @param settings The CVSettings object to modify
     *
     * @throws exc::CVFileException if the value for the mass_weighted key is
     * invalid
     */
    void CVSection::_parseMassWeighting(
        std::unordered_map<std::string, std::string> &keyValueMap,
        size_t                                        lineNumber,
        CVType                                        type,
        ::cv::CVSettings                             &settings
    )
    {
        const auto *key = "mass_weighted";
        if (!keyValueMap.contains(key))
        {
            return;
        }

        const auto value = keyValueMap.at(key);
        if (value == "true")
        {
            ::cv::setMassWeighting(settings, true);
        }
        else if (value == "false")
        {
            ::cv::setMassWeighting(settings, false);
        }
        else
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid value '{}' for key '{}' for CV type {}",
                    lineNumber,
                    value,
                    key,
                    CVTypeMeta::toString(type)
                )
            );
        }

        keyValueMap.erase(key);
    }

}   // namespace input::cv
