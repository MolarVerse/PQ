#include "cvs/cv/planeAngleCV.hpp"

#include "constants.hpp"
#include "mathUtilities.hpp"

namespace cv
{
    /**
     * @brief Computes the plane angle CV for the given simulation box.
     *
     * @param simulationBox The simulation box containing the atoms.
     * @return The calculated angle.
     */
    Angle PlaneAngleCV::calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        return _getCache(simulationBox).angle;
    }

    /**
     * @brief Computes the difference between two plane angle CV values.
     *
     * @param valueA The first angle value.
     * @param valueB The second angle value.
     * @return The difference between the two angles, taking into account
     * periodicity.
     */
    Angle PlaneAngleCV::difference(
        const Angle &valueA,
        const Angle &valueB
    ) const
    {
        return -utilities::angleDifference(valueA, valueB, true);
    }

    /**
     * @brief Provides a human-readable description of the plane angle CV.
     *
     * @return A string describing the CV and the atoms involved.
     */
    std::string PlaneAngleCV::describe() const
    {
        return std::format(
            R"({}, PlaneAngle CV between planes defined by atoms "{}"-"{}"-"{}" and "{}"-"{}"-"{}")",
            get_label().get(),
            get_atoms()[0]->get_name(),
            get_atoms()[1]->get_name(),
            get_atoms()[2]->get_name(),
            get_atoms()[3]->get_name(),
            get_atoms()[4]->get_name(),
            get_atoms()[5]->get_name()
        );
    }

    /**
     * @brief Computes and caches intermediate results for the plane angle CV.
     *
     * @param simulationBox The simulation box containing the atoms.
     * @return PlaneAngleResult containing the plane-defining vectors and the
     * calculated angle.
     */
    PlaneAngleResult PlaneAngleCV::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        auto vecU1 =
            get_atoms()[1]->get_position() - get_atoms()[0]->get_position();
        auto vecV1 =
            get_atoms()[2]->get_position() - get_atoms()[0]->get_position();
        auto vecU2 =
            get_atoms()[4]->get_position() - get_atoms()[3]->get_position();
        auto vecV2 =
            get_atoms()[5]->get_position() - get_atoms()[3]->get_position();

        simulationBox.applyPBC(vecU1);
        simulationBox.applyPBC(vecV1);
        simulationBox.applyPBC(vecU2);
        simulationBox.applyPBC(vecV2);

        const auto vecN1       = cross(vecU1, vecV1);
        const auto vecN2       = cross(vecU2, vecV2);
        const auto angleResult = angle(vecN1, vecN2);

        return PlaneAngleResult{
            .vecU1 = vecU1,
            .vecV1 = vecV1,
            .vecU2 = vecU2,
            .vecV2 = vecV2,
            .vecN1 = vecN1,
            .vecN2 = vecN2,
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
    void PlaneAngleCV::_addForces(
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
