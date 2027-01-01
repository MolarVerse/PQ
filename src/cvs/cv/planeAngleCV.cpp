#include "cvs/cv/planeAngleCV.hpp"

#include "constants.hpp"
#include "mathUtilities.hpp"
#include "units/angle.hpp"
#include "units/unit_types.hpp"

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
        const auto angleResult = calcAngle(vecN1, vecN2);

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

    namespace
    {
        /**
         * @brief Checks if a plane defined by its normal and edge vectors is
         * regular, meaning that the normal is not nearly zero and the defining
         * atoms are not collinear.
         *
         * @param normal
         * @param edgeU
         * @param edgeV
         * @return true
         * @return false
         */
        bool isRegularPlane(
            const PosSquared3D &normal,
            const Pos3D        &edgeU,
            const Pos3D        &edgeV
        )
        {
            constexpr auto thresholdSquared =
                COLINEAR_SINALPHA_THRESHOLD * COLINEAR_SINALPHA_THRESHOLD;

            return normSquared(normal) >
                   thresholdSquared * normSquared(edgeU) * normSquared(edgeV);
        }
    }   // namespace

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

        if (!isRegularPlane(cache.vecN1, cache.vecU1, cache.vecV1) ||
            !isRegularPlane(cache.vecN2, cache.vecU2, cache.vecV2))
        {
            return;
        }

        // dθ/dn1 and dθ/dn2 in rad/Å²
        const auto [gradN1, gradN2] =
            calcAngleGradient(cache.vecN1, cache.vecN2, cache.angle);

        _addPlaneForces(0, 1, 2, cache.vecU1, cache.vecV1, gradN1, dEdCV);
        _addPlaneForces(3, 4, 5, cache.vecU2, cache.vecV2, gradN2, dEdCV);
    }

    /**
     * @brief Adds forces to a single plane defined by three atoms and its edge
     * vectors.
     *
     * @param origin Index of the origin atom of the plane.
     * @param second Index of the second atom of the plane.
     * @param third Index of the third atom of the plane.
     * @param edgeU Edge vector U of the plane.
     * @param edgeV Edge vector V of the plane.
     * @param gradN Gradient of the normal vector with respect to the plane's
     * edges.
     * @param dEdCV The derivative of the energy with respect to the CV.
     */
    void PlaneAngleCV::_addPlaneForces(
        size_t                                  origin,
        size_t                                  second,
        size_t                                  third,
        const Pos3D                            &edgeU,
        const Pos3D                            &edgeV,
        const AngleGradient3DFor<PosSquared3D> &gradN,
        const AngleForce                       &dEdCV
    ) const
    {
        // kcal/mol/rad × rad/Å = kcal/mol/Å
        const auto forceSecond = -dEdCV * cross(edgeV, gradN);
        const auto forceThird  = -dEdCV * cross(gradN, edgeU);

        get_atoms()[second]->add_force(forceSecond);
        get_atoms()[third]->add_force(forceThird);
        get_atoms()[origin]->add_force(-(forceSecond + forceThird));
    }
}   // namespace cv
