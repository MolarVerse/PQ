#include "cvs/cv/vectorAngleCV.hpp"

#include "constants.hpp"
#include "mathUtilities.hpp"

namespace cv
{
    /**
     * @brief Computes the vector angle CV for the given simulation box.
     *
     * @param simulationBox The simulation box containing the atoms.
     * @return The calculated angle.
     */
    Angle VectorAngleCV::calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto cache = _computeCache(simulationBox);
        return cache.angle;
    }

    /**
     * @brief Computes the difference between two vector angle CV values.
     *
     * @param valueA The first angle value.
     * @param valueB The second angle value.
     * @return The difference between the two angles, taking into account
     * periodicity.
     */
    Angle VectorAngleCV::difference(
        const Angle &valueA,
        const Angle &valueB
    ) const
    {
        return -utilities::angleDifference(valueA, valueB, true);
    }

    /**
     * @brief Provides a human-readable description of the vector angle CV.
     *
     * @return A string describing the CV and the atoms involved.
     */
    std::string VectorAngleCV::describe() const
    {
        return std::format(
            R"({}, VectorAngle CV between vectors defined by atoms "{}"-"{}" and "{}"-"{}")",
            get_label().get(),
            get_atoms()[0]->get_name(),
            get_atoms()[1]->get_name(),
            get_atoms()[2]->get_name(),
            get_atoms()[3]->get_name()
        );
    }

    /**
     * @brief Computes and caches intermediate results for the vector angle CV.
     *
     * @param simulationBox The simulation box containing the atoms.
     * @return VectorAngleResult containing the vectors and the calculated
     * angle.
     */
    VectorAngleResult VectorAngleCV::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        auto vecA =
            get_atoms()[1]->get_position() - get_atoms()[0]->get_position();
        auto vecB =
            get_atoms()[3]->get_position() - get_atoms()[2]->get_position();

        simulationBox.applyPBC(vecA);
        simulationBox.applyPBC(vecB);

        const auto angleResult = angle(vecA, vecB);

        return VectorAngleResult{
            .vecA  = vecA,
            .vecB  = vecB,
            .angle = angleResult
        };
    }

    /**
     * @brief Adds forces to the atoms based on the derivative of the angle with
     * respect to the CV.
     *
     * @param simulationBox The simulation box containing the atoms.
     * @param dEdCV The derivative of the energy with respect to the CV.
     */
    void VectorAngleCV::_addForces(
        const molsys::SimulationBox &simulationBox,
        const AngleForce            &dEdCV
    ) const
    {
        const auto &cache = _getCache(simulationBox);

        const auto normA    = mstd::sqrt(normSquared(cache.vecA));
        const auto normB    = mstd::sqrt(normSquared(cache.vecB));
        const auto sinTheta = mstd::sin(cache.angle);

        if (std::fabs(sinTheta) < COLINEAR_SINALPHA_THRESHOLD)
        {
            return;
        }

        const auto unitA    = cache.vecA / normA;
        const auto unitB    = cache.vecB / normB;
        const auto cosTheta = dot(unitA, unitB);

        const auto forceB =
            (dEdCV / (sinTheta * normA)) * (unitB - cosTheta * unitA);
        const auto forceD =
            (dEdCV / (sinTheta * normB)) * (unitA - cosTheta * unitB);

        get_atoms()[1]->add_force(forceB);
        get_atoms()[0]->add_force(-forceB);
        get_atoms()[3]->add_force(forceD);
        get_atoms()[2]->add_force(-forceD);
    }
}   // namespace cv
