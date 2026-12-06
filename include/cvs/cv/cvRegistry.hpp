#ifndef CVS__CV__CV_REGISTRY_HPP
#define CVS__CV__CV_REGISTRY_HPP

#include <unordered_map>

#include "cvs/cv/cvSpec.hpp"
#include "strongTypes.hpp"

namespace cv
{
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
        std::unordered_map<CVLabel, CVSpec> specs;

       public:
        void addCVSpec(CVSpec spec)
        {
            specs.emplace(spec.label, std::move(spec));
        }

        const CVSpec &getCVSpec(const CVLabel &label) const
        {
            return specs.at(label);
        }
    };

}   // namespace cv

#endif   // CVS__CV__CV_REGISTRY_HPP
