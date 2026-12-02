#ifndef UNITS__QUANTITY_HPP
#define UNITS__QUANTITY_HPP

#include <mstd/units.hpp>

#include "staticMatrix.hpp"
#include "vector3d.hpp"

using Quantity   = mstd::quantity<mstd::units::one>;
using Quantity3D = linalg::Vector3D<mstd::quantity<mstd::units::one>>;
using QuantityTensor3D =
    linalg::StaticMatrix3x3<mstd::quantity<mstd::units::one>>;

#endif   // UNITS__QUANTITY_HPP
