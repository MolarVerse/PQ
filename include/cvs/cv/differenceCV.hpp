#ifndef CVS__CV__DIFFERENCE_CV_HPP
#define CVS__CV__DIFFERENCE_CV_HPP

#include "cvs/cv/cvOfCvs.hpp"

namespace cv
{
    template <typename Q>
    class DifferenceCV : public CVofCV<Q, CollectiveVariable<Q>>
    {
       public:
        using CVofCV<Q, CollectiveVariable<Q>>::CVofCV;

        [[nodiscard]]
        Q _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        [[nodiscard]]
        Q calculate(const molsys::SimulationBox &simulationBox) const override;

        [[nodiscard]]
        VirialPerMol applyBiasForce(
            const molsys::SimulationBox &simulationBox,
            const ForceFor<Q>           &dEdCV
        ) const override;

        [[nodiscard]]
        Q difference(const Q &valueA, const Q &valueB) const override;

        [[nodiscard]] std::string describe() const override;
    };
}   // namespace cv

#endif   // CVS__CV__DIFFERENCE_CV_HPP
