#ifndef CVS__CV__VECTOR_ANGLE_CV_HPP
#define CVS__CV__VECTOR_ANGLE_CV_HPP

#include "cvs/cv/atomicCV.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    /**
     * @brief Structure representing the result of a vector angle calculation.
     *
     * This structure holds the positions of the two vectors' defining points
     * and the computed angle between them.
     */
    struct VectorAngleResult
    {
        Pos3D vecA;
        Pos3D vecB;
        Angle angle;
    };

    /**
     * @brief Class representing a collective variable for the angle between two
     * vectors in a molecular system.
     *
     * This class computes the angle formed by two vectors defined by three
     * points in the molecular system and provides methods to calculate the
     * angle, its difference, and to apply forces based on the angle.
     *
     */
    class VectorAngleCV : public AtomicCV<Angle, VectorAngleResult>
    {
       public:
        using AtomicCV<Angle, VectorAngleResult>::AtomicCV;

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
        VectorAngleResult _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void _addForces(
            const molsys::SimulationBox &simulationBox,
            const AngleForce            &dEdCV
        ) const override;
    };
}   // namespace cv

#endif   // CVS__CV__VECTOR_ANGLE_CV_HPP
