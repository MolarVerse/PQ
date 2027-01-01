#ifndef UNITS__ANGLE_TPP
#define UNITS__ANGLE_TPP

#include "angle.hpp"
#include "constants.hpp"

/**
 * @brief angle between two vectors of quantities (e.g. Pos3D x Pos3D)
 *
 * @details the cosine is the dimensionless ratio dot / (|lhs| * |rhs|),
 * clamped to [-1, 1] against rounding errors before the arccosine is taken
 *
 * @return angle in the range [0, pi]
 */
template <pq::QuantityLikeVector3D U>
inline Angle calcAngle(const U &lhs, const U &rhs)
{
    const auto cosine = (dot(lhs, rhs) / (norm(lhs) * norm(rhs)))
                            .numerical_value_in(mstd::units::one);

    return std::acos(std::clamp(cosine, -1.0, 1.0)) * mstd::units::rad;
}

/**
 * @brief gradient of the angle with respect to its two defining vectors
 *
 * @details returns a pair of AngleGradient3D vectors representing the gradients
 * on vecA and vecB due to the angle
 *
 * @return pair of AngleGradient3D corresponding to the gradients on vecA and
 * vecB
 */
template <pq::QuantityLikeVector3D U>
inline std::pair<AngleGradient3DFor<U>, AngleGradient3DFor<U>> calcAngleGradient(
    const U     &vecA,
    const U     &vecB,
    const Angle &angle
)
{
    const auto normA    = norm(vecA);
    const auto normB    = norm(vecB);
    const auto sinTheta = mstd::sin(angle);

    if (std::fabs(sinTheta) < COLINEAR_SINALPHA_THRESHOLD)
    {
        return {AngleGradient3DFor<U>{}, AngleGradient3DFor<U>{}};
    }

    const auto unitA    = vecA / normA;
    const auto unitB    = vecB / normB;
    const auto cosTheta = dot(unitA, unitB);

    // θ = acos(cosθ), so dθ/dcosθ = -1/sinθ, in rad
    const auto dThetaDCos = -(1.0 * mstd::units::rad) / sinTheta;

    // dcosθ/da and dcosθ/db, in 1/length
    const auto dCosDA = (unitB - cosTheta * unitA) / normA;
    const auto dCosDB = (unitA - cosTheta * unitB) / normB;

    // e.g. rad/Å
    return {dThetaDCos * dCosDA, dThetaDCos * dCosDB};
}

#endif   // UNITS__ANGLE_TPP
