#include "input/cvFileReader/cvFileAtomsSection.hpp"

#include "cvs/cvInfo/cvRestrictions.hpp"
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
            {
                if (!rawCVSpec.atoms.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Atoms not specified for CV {} of type {} in CV "
                            "file in line {}",
                            rawCVSpec.label.get(),
                            static_cast<int>(rawCVSpec.type),
                            rawCVSpec.lineNumber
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
                            "Atoms specified for CV {} of type {} in CV file "
                            "in line {} are not allowed",
                            rawCVSpec.label.get(),
                            static_cast<int>(rawCVSpec.type),
                            rawCVSpec.lineNumber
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
    }
}   // namespace input::cv
