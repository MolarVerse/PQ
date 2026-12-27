#ifndef CVS__CV_INFO__CV_SPEC_MANAGER_HPP
#define CVS__CV_INFO__CV_SPEC_MANAGER_HPP

#include <mstd/utils.hpp>
#include <optional>
#include <vector>

#include "cvSpec.hpp"
#include "strongTypes.hpp"

namespace cv
{
    /**
     * @brief Manager for CV specifications
     *
     * @details Stores CV specifications in the order in which they were added
     * (the order of the CV file, and thus of the output columns). Provides
     * methods to add and retrieve CV specifications. This class is used to
     * keep track of the CVs that are defined for a simulation run.
     */
    class CVSpecManager
    {
       private:
        std::vector<CVSpec> _specs;

       public:
        void addCVSpec(const CVSpec &spec);

        [[nodiscard]]
        std::optional<CVSpec> getCVSpec(const CVLabel &label) const;

        CONST_GETTER(_specs);
    };

}   // namespace cv

#endif   // CVS__CV_INFO__CV_SPEC_MANAGER_HPP
