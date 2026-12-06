#ifndef CVS__BIAS_SPEC_HPP
#define CVS__BIAS_SPEC_HPP

#include "cvs/cv/cvSpec.hpp"
#include "strongTypes.hpp"
#include "unit_types.hpp"
#include "units.hpp"

namespace cv
{
    struct RawHarmonicSpec
    {
        CVLabel cv;
        double  target;
        double  k;
    };
    using RawBiasSpec = std::variant<RawHarmonicSpec>;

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
        std::vector<RawBiasSpec> _specs;
        std::vector<BiasSpec>    _resolvedSpecs;

       public:
        void add(const RawBiasSpec &spec) { _specs.emplace_back(spec); }

        void resolve(const std::unordered_map<CVLabel, CVType> &cvTypes)
        {
            for (const auto &spec : _specs)
            {
                std::visit(
                    [&](auto &&arg)
                    {
                        using T = std::decay_t<decltype(arg)>;
                        if constexpr (std::is_same_v<T, RawHarmonicSpec>)
                        {
                            auto it = cvTypes.find(arg.cv);
                            if (it != cvTypes.end())
                            {
                                if (it->second == CVType::Distance)
                                {
                                    _resolvedSpecs.emplace_back(
                                        HarmonicSpec<Distance>{
                                            arg.cv,
                                            arg.target * angstrom,
                                            arg.k * kcal_per_mol /
                                                (angstrom * angstrom)
                                        }
                                    );
                                }
                                else if (it->second == CVType::Angle ||
                                         it->second == CVType::Dihedral)
                                {
                                    _resolvedSpecs.emplace_back(
                                        HarmonicSpec<Angle>{
                                            arg.cv,
                                            arg.target * rad,
                                            arg.k * kcal_per_mol / (rad * rad)
                                        }
                                    );
                                }
                            }
                        }
                    },
                    spec
                );
            }

            _specs.clear();
        }
    };

}   // namespace cv

#endif   // CVS__BIAS_SPEC_HPP
