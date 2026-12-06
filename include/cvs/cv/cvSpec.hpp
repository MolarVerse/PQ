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
        void addCVSpec(CVSpec spec)
        {
            _specs.emplace(spec.label, std::move(spec));
        }

        std::optional<CVSpec> getCVSpec(const CVLabel &label) const
        {
            if (_specs.contains(label))
                return _specs.at(label);

            return std::nullopt;
        }
    };

}   // namespace cv

#endif   // CVS__CV_SPEC_HPP
