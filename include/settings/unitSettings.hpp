#ifndef SETTINGS__UNIT_SETTINGS_HPP
#define SETTINGS__UNIT_SETTINGS_HPP

#include <mstd/units.hpp>

#include "enums/outputQuantities.hpp"
#include "setting.hpp"

/**
 * @brief Struct representing the output units for position, velocity, and
 * force.
 *
 * This struct is used to define the default units for output quantities in the
 * simulation.
 */
struct OutputUnits
{
    PositionUnit box;
    PositionUnit position;

    VelocityUnit velocity;
    ForceUnit    force;

    AngleUnit angle;
};

/**
 * @brief Default output units for the simulation.
 *
 * This constant defines the default units for position, velocity, and force
 * used throughout the simulation unless explicitly overridden.
 */
constexpr auto PQUnitDefaults = OutputUnits{
    .box      = PositionUnit::angstrom,
    .position = PositionUnit::angstrom,
    .velocity = VelocityUnit::angstrom_per_s,
    .force    = ForceUnit::kcal_per_mol_per_angstrom,
    .angle    = AngleUnit::deg
};

/**
 * @brief Class representing the unit settings for the simulation.
 *
 * This class can be used to encapsulate and manage the unit settings for
 * various output quantities such as position, velocity, and force.
 */
class UnitSettings
{
   private:
    Setting<OutputUnits> _outputUnits;

    OutputUnits _pqOutputUnits = PQUnitDefaults;

   public:
    SETTING_SETTER_BY_USER(_outputUnits);

    [[nodiscard]]
    OutputUnits getPQOutputUnits() const;
};

#endif   // SETTINGS__UNIT_SETTINGS_HPP
