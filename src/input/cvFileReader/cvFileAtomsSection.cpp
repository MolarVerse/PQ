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

#include "input/cvFileReader/cvFileAtomsSection.hpp"

#include "cvs/cvInfo/cvRestrictions.hpp"
#include "exceptions.hpp"
#include "indexSelection.hpp"
#include "input/cvFileReader/utils.hpp"

namespace input::cv
{
    /**
     * @brief Parses the atom indices for a CV from the provided value string.
     *
     * This function extracts the atom indices specified under the "atoms" key,
     * validates them, and updates the rawCV object with the parsed atom
     * indices.
     *
     * @param rawCV The raw CV specification to update with parsed atom indices.
     * @param value The string containing the atom indices.
     *
     * @throws exc::CVFileException if the atom indices are invalid or missing.
     */
    void CVFileAtomsSection::parseAtomIndices(
        RawCVSpec         &rawCV,
        const std::string &value
    )
    {
        const auto selection = utilities::parseIndexList(value);

        if (selection.error != SelectionError::None)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid atom indices '{}' for CV type {}: {}",
                    rawCV.lineNumber,
                    value,
                    CVTypeMeta::toString(rawCV.type),
                    utilities::describeSelectionError(selection.error, value)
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
                        rawCV.lineNumber,
                        index
                    )
                );
            }
            atomIndices.emplace_back(static_cast<size_t>(index) - 1);
        }

        rawCV.atoms.setByUser(atomIndices);
    }

    /**
     * @brief Checks the atoms defined in the raw CV specification.
     *
     * This function validates the atoms section of the CV input file
     * according to the CV type and the associated restrictions.
     *
     * @param rawCVSpec The raw CV specification to check.
     *
     * @throws exc::CVFileException if any validation fails.
     */
    void CVFileAtomsSection::checkAtoms(const RawCVSpec &rawCVSpec)
    {
        switch (rawCVSpec.type)
        {
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
            case CVType::VectorAngle:
            {
                if (!rawCVSpec.atoms.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: atoms not specified for CV {} of type {}",
                            rawCVSpec.lineNumber,
                            rawCVSpec.label.get(),
                            CVTypeMeta::toString(rawCVSpec.type)
                        )
                    );
                }
                const auto atoms = rawCVSpec.atoms.get();
                const auto restrictions =
                    ::cv::getCVAtomsRestrictions(rawCVSpec.type);
                _checkNumberOfAtoms(rawCVSpec, atoms, restrictions);
                _checkDuplicatedAtoms(rawCVSpec, atoms, restrictions);
                break;
            }
            case CVType::DifferenceCV:
            {
                if (rawCVSpec.atoms.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: atoms specified for CV {} of type {} "
                            "are not allowed",
                            rawCVSpec.lineNumber,
                            rawCVSpec.label.get(),
                            CVTypeMeta::toString(rawCVSpec.type)
                        )
                    );
                }
                return;
            }
        }
    }

    /**
     * @brief Checks the number of atoms against the specified restrictions.
     *
     * @param rawCVSpec The raw CV specification.
     * @param atoms The list of atoms to check.
     * @param restrictions The restrictions to validate against.
     *
     * @throws exc::CVFileException if the number of atoms does not meet the
     * restrictions.
     */
    void CVFileAtomsSection::_checkNumberOfAtoms(
        const RawCVSpec                    &rawCVSpec,
        const std::vector<GlobalAtomIndex> &atoms,
        const ::cv::CVAtomsRestrictions    &restrictions
    )
    {
        const auto  nAtoms = atoms.size();
        std::string errorMessage;

        switch (restrictions.nAtomsCondition)
        {
            case Equality::EQ:
                if (nAtoms != restrictions.nAtoms)
                {
                    errorMessage = std::format(
                        "CVInputFile line {}: CV '{}': expected {} atoms, got "
                        "{}",
                        rawCVSpec.lineNumber,
                        rawCVSpec.label.get(),
                        restrictions.nAtoms,
                        nAtoms
                    );
                }
                break;
            case Equality::MIN:
                if (nAtoms < restrictions.nAtoms)
                {
                    errorMessage = std::format(
                        "CVInputFile line {}: CV '{}': expected at least {} "
                        "atoms, "
                        "got {}",
                        rawCVSpec.lineNumber,
                        rawCVSpec.label.get(),
                        restrictions.nAtoms,
                        nAtoms
                    );
                }
                break;
        }

        if (!errorMessage.empty())
            throw exc::CVFileException(errorMessage);
    }

    /**
     * @brief Checks for duplicated atoms against the specified restrictions.
     *
     * @param rawCVSpec The raw CV specification.
     * @param atoms The list of atoms to check.
     * @param restrictions The restrictions to validate against.
     *
     * @throws exc::CVFileException if duplicated atoms are not allowed but
     * found.
     */
    void CVFileAtomsSection::_checkDuplicatedAtoms(
        const RawCVSpec                    &rawCVSpec,
        const std::vector<GlobalAtomIndex> &atoms,
        const ::cv::CVAtomsRestrictions    &restrictions
    )
    {
        if (!restrictions.duplicatedAtomsAllowed)
        {
            for (size_t first = 0; first < atoms.size(); ++first)
            {
                for (size_t second = first + 1; second < atoms.size(); ++second)
                {
                    if (atoms[first] == atoms[second])
                    {
                        std::string errorMessage = std::format(
                            "CVInputFile line {}: CV '{}': atom {} appears "
                            "more than "
                            "once",
                            rawCVSpec.lineNumber,
                            rawCVSpec.label.get(),
                            atoms[first].get() + 1
                        );
                        throw exc::CVFileException(errorMessage);
                    }
                }
            }
        }
        else if (!restrictions.prohibitedAtomPairs.empty())
        {
            for (const auto &pair : restrictions.prohibitedAtomPairs)
            {
                if (pair.first >= atoms.size() || pair.second >= atoms.size())
                {
                    std::string errorMessage = std::format(
                        "CVInputFile line {}: CV '{}': prohibited atom pair "
                        "indices ({}, {}) exceed the number of specified atoms",
                        rawCVSpec.lineNumber,
                        rawCVSpec.label.get(),
                        pair.first + 1,
                        pair.second + 1
                    );
                    // this is an internal exception as this can never happen!!
                    throw exc::InternalException(errorMessage);
                }
                if (atoms[pair.first] == atoms[pair.second])
                {
                    std::string errorMessage = std::format(
                        "CVInputFile line {}: CV '{}': atoms {} and {} are "
                        "prohibited from being the same",
                        rawCVSpec.lineNumber,
                        rawCVSpec.label.get(),
                        atoms[pair.first].get() + 1,
                        atoms[pair.second].get() + 1
                    );
                    throw exc::CVFileException(errorMessage);
                }
            }
        }
    }
}   // namespace input::cv
