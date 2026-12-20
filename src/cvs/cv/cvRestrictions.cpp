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

#include "cvs/cv/cvRestrictions.hpp"

#include <utility>

#include "exceptions.hpp"

namespace cv
{
    /**
     * @brief Returns the CVRestrictions structure specifying the allowed number
     * of atoms and related constraints for a given CV type.
     *
     * @param type The CV type for which the restrictions are requested.
     * @return CVRestrictions The structure containing the number of atoms, the
     * equality condition, and flags indicating whether duplicated atoms and
     * mass weighting are allowed.
     */
    CVRestrictions getCVRestrictions(CVType type)
    {
        switch (type)
        {
            case CVType::Distance:
                return {
                    .nAtoms                 = 2,
                    .nAtomsCondition        = Equality::EQ,
                    .duplicatedAtomsAllowed = false,
                    .massWeightedAllowed    = false
                };
            case CVType::Angle:
                return {
                    .nAtoms                 = 3,
                    .nAtomsCondition        = Equality::EQ,
                    .duplicatedAtomsAllowed = false,
                    .massWeightedAllowed    = false
                };
            case CVType::Dihedral:
                return {
                    .nAtoms                 = 4,
                    .nAtomsCondition        = Equality::EQ,
                    .duplicatedAtomsAllowed = false,
                    .massWeightedAllowed    = false
                };
            case CVType::GyrationRadius:
                return {
                    .nAtoms                 = 2,
                    .nAtomsCondition        = Equality::MIN,
                    .duplicatedAtomsAllowed = false,
                    .massWeightedAllowed    = true
                };
        }

        std::unreachable();
    }

    /**
     * @brief Checks if the number of atoms satisfies the restrictions for a
     * given CV.
     *
     * @tparam Exc The type of exception to throw if the check fails.
     * @param restrictions The CVRestrictions structure specifying the allowed
     * number of atoms.
     * @param nAtoms The actual number of atoms.
     * @param label The label of the CV being checked.
     * @param message An optional message to prepend to the error message.
     * @throws exc::CriticalException<Exc> if the number of atoms does not
     * satisfy the restrictions.
     */
    template <ExceptionType Exc>
    void checkNumberOfAtoms(
        const CVRestrictions&      restrictions,
        size_t                     nAtoms,
        const CVLabel&             label,
        std::optional<std::string> message
    )
    {
        std::string errorMessage;

        switch (restrictions.nAtomsCondition)
        {
            case Equality::EQ:
                if (nAtoms != restrictions.nAtoms)
                {
                    errorMessage = std::format(
                        "CV '{}': expected {} atoms, got {}",
                        label.get(),
                        restrictions.nAtoms,
                        nAtoms
                    );
                }
                break;
            case Equality::MIN:
                if (nAtoms < restrictions.nAtoms)
                {
                    errorMessage = std::format(
                        "CV '{}': expected at least {} atoms, got {}",
                        label.get(),
                        restrictions.nAtoms,
                        nAtoms
                    );
                }
                break;
        }

        if (!errorMessage.empty())
        {
            if (message.has_value())
            {
                errorMessage = message.value() + ": " + errorMessage;
            }
            throw exc::CriticalException<Exc>(errorMessage);
        }
    }

    /**
     * @brief Checks if the number of atoms satisfies the restrictions for a
     * given CV, without providing an additional message.
     *
     * @tparam Exc The type of exception to throw if the check fails.
     * @param restrictions The CVRestrictions structure specifying the allowed
     * number of atoms.
     * @param nAtoms The actual number of atoms.
     * @param label The label of the CV being checked.
     * @throws exc::CriticalException<Exc> if the number of atoms does not
     * satisfy the restrictions.
     */
    template <ExceptionType Exc>
    void checkNumberOfAtoms(
        const CVRestrictions& restrictions,
        size_t                nAtoms,
        const CVLabel&        label
    )
    {
        checkNumberOfAtoms<Exc>(restrictions, nAtoms, label, std::nullopt);
    }

    /**
     * @brief Checks for duplicated atoms in a CV specification without
     * providing an additional message.
     *
     * @tparam Exc The type of exception to throw if duplicated atoms are found.
     * @param atomIndices The list of atom indices specified for the CV.
     * @param restrictions The CVRestrictions structure specifying whether
     * duplicated atoms are allowed.
     * @param label The label of the CV being checked.
     * @param message An optional message to prepend to the error message if a
     * duplicate is found.
     * @throws exc::CriticalException<Exc> if duplicated atoms are not allowed
     * and duplicates are found.
     */
    template <ExceptionType Exc>
    void checkDuplicatedAtoms(
        const std::vector<GlobalAtomIndex>& atomIndices,
        const CVRestrictions&               restrictions,
        const CVLabel&                      label,
        std::optional<std::string>          message
    )
    {
        if (!restrictions.duplicatedAtomsAllowed)
        {
            for (size_t first = 0; first < atomIndices.size(); ++first)
            {
                for (size_t second = first + 1; second < atomIndices.size();
                     ++second)
                {
                    if (atomIndices[first] == atomIndices[second])
                    {
                        std::string errorMessage = std::format(
                            "{}: CV '{}': atom {} appears more than once",
                            message.has_value() ? message.value() : "",
                            label.get(),
                            atomIndices[first].get() + 1
                        );
                        throw exc::CriticalException<Exc>(errorMessage);
                    }
                }
            }
        }
    }

    template void checkNumberOfAtoms<ExceptionType::CVFileError>(
        const CVRestrictions&,
        size_t,
        const CVLabel&,
        std::optional<std::string>
    );
    template void checkNumberOfAtoms<ExceptionType::InternalError>(
        const CVRestrictions&,
        size_t,
        const CVLabel&
    );
    template void checkDuplicatedAtoms<ExceptionType::CVFileError>(
        const std::vector<GlobalAtomIndex>&,
        const CVRestrictions&,
        const CVLabel&,
        std::optional<std::string>
    );

}   // namespace cv
