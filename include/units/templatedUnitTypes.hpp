#ifndef UNITS__TEMPLATED_UNIT_TYPES_HPP
#define UNITS__TEMPLATED_UNIT_TYPES_HPP

#include "unit_types.hpp"

namespace detail
{
    /// unwraps linalg::Vector3D<T> to T, leaves any other type unchanged
    template <typename Q>
    struct ScalarQuantity
    {
        using type = Q;
    };

    template <typename Q>
    struct ScalarQuantity<linalg::Vector3D<Q>>
    {
        using type = Q;
    };

    template <typename Q>
    using ScalarQuantity_t = typename ScalarQuantity<Q>::type;
}   // namespace detail

template <typename Q>
using AngleGradientFor =
    mstd::quantity<Angle::unit / detail::ScalarQuantity_t<Q>::unit>;

template <typename Q>
using AngleGradient3DFor = linalg::Vector3D<AngleGradientFor<Q>>;

template <typename Q>
using ForceFor =
    mstd::quantity<EnergyPerMol::unit / detail::ScalarQuantity_t<Q>::unit>;

template <typename Q>
using Force3DFor = linalg::Vector3D<ForceFor<Q>>;

template <typename Q>
using ForceConstantFor = mstd::quantity<
    EnergyPerMol::unit / detail::ScalarQuantity_t<Q>::unit /
    detail::ScalarQuantity_t<Q>::unit>;

#endif   // UNITS__TEMPLATED_UNIT_TYPES_HPP
