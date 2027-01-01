#ifndef CVS__CV__PLANE_ANGLE_CV_HPP
#define CVS__CV__PLANE_ANGLE_CV_HPP

#include "cvs/cv/atomicCV.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    /**
     * @brief Structure representing the result of a plane angle calculation.
     *
     * This structure holds the positions of the two planes' defining points
     * and the computed angle between them.
     */
    struct PlaneAngleResult
    {
        // edge vectors defining the two planes (vecU1 x vecV1 = vecN1, vecU2 x
        // vecV2 = vecN2)
        Pos3D vecU1;
        Pos3D vecV1;
        Pos3D vecU2;
        Pos3D vecV2;

        // normal vectors of the two planes (vecN1 = vecU1 x vecV1, vecN2 =
        // vecU2 x vecV2)
        PosSquared3D vecN1;
        PosSquared3D vecN2;

        Angle angle;
    };

    /**
     * @brief Class representing a collective variable for the angle between two
     * planes in a molecular system.
     *
     * This class computes the angle formed by two planes defined by three
     * points each in the molecular system and provides methods to calculate the
     * angle, its difference, and to apply forces based on the angle.
     *
     */
    class PlaneAngleCV : public AtomicCV<Angle, PlaneAngleResult>
    {
       public:
        using AtomicCV<Angle, PlaneAngleResult>::AtomicCV;

        [[nodiscard]]
        Angle calculate(
            const molsys::SimulationBox &simulationBox
        ) const override;

        [[nodiscard]]
        Angle difference(
            const Angle &valueA,
            const Angle &valueB
        ) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        PlaneAngleResult _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void _addForces(
            const molsys::SimulationBox &simulationBox,
            const AngleForce            &dEdCV
        ) const override;

        void _addPlaneForces(
            size_t                                  origin,
            size_t                                  second,
            size_t                                  third,
            const Pos3D                            &edgeU,
            const Pos3D                            &edgeV,
            const AngleGradient3DFor<PosSquared3D> &gradN,
            const AngleForce                       &dEdCV
        ) const;
    };
}   // namespace cv

#endif   // CVS__CV__PLANE_ANGLE_CV_HPP
