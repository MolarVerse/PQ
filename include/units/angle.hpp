#ifndef UNITS__ANGLE_HPP
#define UNITS__ANGLE_HPP

#include "units/templatedUnitTypes.hpp"
#include "units/unit_types.hpp"

template <pq::QuantityLikeVector3D U>
[[nodiscard]]
inline Angle calcAngle(const U &lhs, const U &rhs);

template <pq::QuantityLikeVector3D U>
[[nodiscard]]
inline std::
    pair<AngleGradient3DFor<U>, AngleGradient3DFor<U>> calcAngleGradient(
        const U     &vecA,
        const U     &vecB,
        const Angle &angle
    );

#ifndef UNITS__ANGLE_TPP
#include "angle.tpp"   // IWYU pragma: export
#endif                 // UNITS__ANGLE_TPP

#endif   // UNITS__ANGLE_HPP
