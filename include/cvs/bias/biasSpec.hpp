#ifndef CVS__BIAS_SPEC_HPP
#define CVS__BIAS_SPEC_HPP

#include "strongTypes.hpp"
#include "unit_types.hpp"

namespace cv
{
    /**
     * @brief Specification for a harmonic bias
     *
     * This structure defines the properties of a harmonic bias, including
     * the collective variable it acts on, the target value, and the force
     * constant.
     */
    template <typename Q>
    struct HarmonicSpec
    {
        CVLabel             cv;
        Q                   target;
        ForceConstantFor<Q> k;
    };

    using BiasSpec = std::variant<HarmonicSpec<Distance>, HarmonicSpec<Angle>>;

    class BiasSpecManager
    {
        std::vector<BiasSpec> _specs;

       public:
        void add(const BiasSpec &spec) { _specs.emplace_back(spec); }
    };
}   // namespace cv

#endif   // CVS__BIAS_SPEC_HPP
