/*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
******************************************************************************/

#ifndef UNITS__QUANTITY_HPP
#define UNITS__QUANTITY_HPP

#include <mstd/units.hpp>

#include "staticMatrix.hpp"
#include "vector3d.hpp"

/// dimensionless quantity
using Quantity = mstd::quantity<mstd::units::one>;
/// 3D vector of dimensionless quantities
using Quantity3D = linalg::Vector3D<mstd::quantity<mstd::units::one>>;
/// 3x3 matrix of dimensionless quantities
using QuantityTensor3D =
    linalg::StaticMatrix3x3<mstd::quantity<mstd::units::one>>;

#endif   // UNITS__QUANTITY_HPP
