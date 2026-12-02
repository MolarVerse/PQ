#ifndef UNITS__TEMPERATURE_HPP
#define UNITS__TEMPERATURE_HPP

#include "quantity.hpp"

using Temperature =
    mstd::units::quantity_point<mstd::units::temperature[mstd::units::K]>;
using TemperatureDiff =
    mstd::quantity<mstd::units::temperature[mstd::units::K]>;

[[nodiscard]]
Temperature toTemperature(double temperature);

[[nodiscard]]
Temperature scaleAbsTemp(Temperature absTemp, double scalar);

[[nodiscard]]
Quantity tempRatio(Temperature absTemp, Temperature refTemp);

#endif   // UNITS__TEMPERATURE_HPP
