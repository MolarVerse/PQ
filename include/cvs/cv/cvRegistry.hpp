#ifndef CVS__CV__CV_REGISTRY_HPP
#define CVS__CV__CV_REGISTRY_HPP

#include <unordered_map>

#include "cvs/cv/collectiveVariable.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "strongTypes.hpp"

namespace cv
{
    /// owning pointer to a CV with value type Q
    template <typename Q>
    using CVPtr = std::unique_ptr<CollectiveVariable<Q>>;

    /// a CV of any value type
    using AnyCV = std::variant<CVPtr<Distance>, CVPtr<Angle>>;

    /**
     * @brief all CVs of a run, keyed by label
     *
     * @details sole owner of the CVs. Biases and the output only observe
     * them (mstd::ConstRef), so the registry has to outlive everything that
     * refers to it. unordered_map is node based: references to its elements
     * stay valid when more CVs are inserted.
     */
    using CVRegistry = std::unordered_map<CVLabel, AnyCV>;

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
