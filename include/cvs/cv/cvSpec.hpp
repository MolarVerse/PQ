#ifndef CVS__CV_SPEC_HPP
#define CVS__CV_SPEC_HPP

#include <vector>

#include "enums/cv.hpp"
#include "strongTypes.hpp"

namespace cv
{
    /**
     * @brief Specification for a collective variable (CV)
     *
     * This structure defines the properties of a CV, including its label,
     * type, and the atoms associated with it.
     */
    struct CVSpec
    {
        CVLabel                label;
        CVType                 type;
        std::vector<AtomIndex> atomIndices;
    };

}   // namespace cv

#endif   // CVS__CV_SPEC_HPP
