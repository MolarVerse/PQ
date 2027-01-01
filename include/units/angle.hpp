#ifndef UNITS__ANGLE_HPP
#define UNITS__ANGLE_HPP

#include "units/unit_types.hpp"

template <pq::QuantityLikeVector3D U>
[[nodiscard]]
inline Angle calcAngle(const U &lhs, const U &rhs);

[[nodiscard]]
inline std::pair<AngleGradient3D, AngleGradient3D> calcAngleGradient(
    const Pos3D &vecA,
    const Pos3D &vecB,
    const Angle &angle
);

#ifndef UNITS__ANGLE_TPP
#include "angle.tpp"
#endif   // UNITS__ANGLE_TPP

#endif   // UNITS__ANGLE_HPP
