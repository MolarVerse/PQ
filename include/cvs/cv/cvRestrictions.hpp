#ifndef CVS__CV__CV_RESTRICTIONS_HPP
#define CVS__CV__CV_RESTRICTIONS_HPP

#include "enums/cv.hpp"
#include "exceptionTypes.hpp"
#include "strongTypes.hpp"

namespace cv
{
    /**
     * @brief Structure representing the allowed number of atoms for a given CV
     * type
     */
    struct CVRestrictions
    {
        size_t   nAtoms;
        Equality nAtomsCondition;
        bool     duplicatedAtomsAllowed = false;
        bool     massWeightedAllowed    = false;
    };

    [[nodiscard]]
    CVRestrictions getCVRestrictions(CVType type);

    template <ExceptionType Exc>
    void checkNumberOfAtoms(
        const CVRestrictions&      restrictions,
        size_t                     nAtoms,
        const CVLabel&             label,
        std::optional<std::string> message
    );
    template <ExceptionType Exc>
    void checkNumberOfAtoms(
        const CVRestrictions& restrictions,
        size_t                nAtoms,
        const CVLabel&        label
    );
    template <ExceptionType Exc>
    void checkDuplicatedAtoms(
        const std::vector<GlobalAtomIndex>& atomIndices,
        const CVRestrictions&               restrictions,
        const CVLabel&                      label,
        std::optional<std::string>          message
    );

}   // namespace cv

#endif   // CVS__CV__CV_RESTRICTIONS_HPP
