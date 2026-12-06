#ifndef CVS__BIAS_SPEC_HPP
#define CVS__BIAS_SPEC_HPP

#include "strongTypes.hpp"
#include "units/unit_types.hpp"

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

    /**
     * @brief Variant type for different bias specifications
     *
     * This type can hold any specific bias specification, such as a
     * harmonic bias for distances or angles.
     */
    using BiasSpec = std::variant<HarmonicSpec<Distance>, HarmonicSpec<Angle>>;

    /**
     * @brief Manager for bias specifications
     *
     * This class manages a collection of bias specifications, allowing
     * for the addition and storage of various bias types.
     */
    class BiasSpecManager
    {
        std::vector<BiasSpec> _specs;

       public:
        void add(const BiasSpec &spec);
    };
}   // namespace cv

#endif   // CVS__BIAS_SPEC_HPP
