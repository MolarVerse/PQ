#include "units/temperature.hpp"

/**
 * @brief Converts a double representing a temperature in Kelvin to a
 * Temperature object.
 *
 * @param temperature
 * @return Temperature
 */
Temperature toTemperature(double temperature)
{
    return mstd::units::point<mstd::units::K>(temperature);
}

/**
 * @brief Scales an absolute temperature by a given scalar.
 *
 * @param absTemp The absolute temperature to scale.
 * @param scalar The scalar value to multiply the absolute temperature by.
 * @return Temperature The scaled absolute temperature.
 */
Temperature scaleAbsTemp(Temperature absTemp, double scalar)
{
    return Temperature{absTemp.quantity_from_zero() * scalar};
}

/**
 * @brief Computes the ratio of two absolute temperatures.
 *
 * @param absTemp The absolute temperature.
 * @param refTemp The reference absolute temperature.
 * @return Quantity The ratio of the absolute temperature to the reference
 * temperature.
 */
Quantity tempRatio(Temperature absTemp, Temperature refTemp)
{
    return absTemp.quantity_from_zero() / refTemp.quantity_from_zero();
}
