#ifndef CVS__CV_SPEC_HPP
#define CVS__CV_SPEC_HPP

#include <optional>
#include <unordered_map>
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

    /**
     * @brief manager for CV specifications
     *
     * @details stores CV specifications keyed by their labels. Provides
     * methods to add and retrieve CV specifications. This class is used to
     * keep track of the CVs that are defined for a simulation run.
     */
    class CVSpecManager
    {
       private:
        std::unordered_map<CVLabel, CVSpec> _specs;

       public:
        void addCVSpec(const CVSpec &spec);

        std::optional<CVSpec> getCVSpec(const CVLabel &label) const;
    };

}   // namespace cv

#endif   // CVS__CV_SPEC_HPP
