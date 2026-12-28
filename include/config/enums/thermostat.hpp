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

#ifndef CONFIG__ENUMS__THERMOSTAT_HPP
#define CONFIG__ENUMS__THERMOSTAT_HPP

#include <cstdint>
#include <mstd/enum.hpp>

/**
 * @enum ThermostatType
 *
 * @brief enum class to store the type of thermostat
 *
 */
enum class ThermostatType : std::uint8_t;

// NOLINTNEXTLINE(cppcoreguidelines-macro-usage)
#define THERMOSTAT_TYPE_LIST(X) \
    X(NONE)                     \
    X(BERENDSEN)                \
    X(VELOCITY_RESCALING)       \
    X(LANGEVIN)                 \
    X(NOSE_HOOVER)              \
    X(NOSE_HOOVER_MTK)

MSTD_ENUM(ThermostatType, std::uint8_t, THERMOSTAT_TYPE_LIST)

#undef THERMOSTAT_TYPE_LIST

namespace mstd
{
    /**
     * @brief Provides a mapping between string aliases and the ThermostatType
     * enum values.
     *
     * @tparam  ThermostatType The enum type for which the input
     * aliases are defined.
     */
    template <>
    struct EnumAliases<ThermostatType>
    {
        static constexpr auto value = makeAliases<ThermostatType>(
            {{"nh_chain", ThermostatType::NOSE_HOOVER},
             {"nh_chain_mtk", ThermostatType::NOSE_HOOVER_MTK},
             {"rescale", ThermostatType::VELOCITY_RESCALING}}
        );
    };

}   // namespace mstd

/**
 * @brief true for both Nose-Hoover chain thermostats
 *
 * @param type thermostat type
 * @return bool
 */
[[nodiscard]] constexpr bool isNoseHooverType(ThermostatType type)
{
    return type == ThermostatType::NOSE_HOOVER ||
           type == ThermostatType::NOSE_HOOVER_MTK;
}

#endif   // CONFIG__ENUMS__THERMOSTAT_HPP
