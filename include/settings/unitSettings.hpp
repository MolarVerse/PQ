#ifndef SETTINGS__UNIT_SETTINGS_HPP
#define SETTINGS__UNIT_SETTINGS_HPP

#include <mstd/units.hpp>

#include "setting.hpp"
#include "units/unitVariants.hpp"
#include "units/unit_types.hpp"

/**
 * @brief Struct representing the output units for position, velocity, and
 * force.
 *
 * This struct is used to define the default units for output quantities in the
 * simulation.
 */
struct OutputUnits
{
    LengthUnit box;
    LengthUnit position;

    VelocityUnit velocity;
    ForceUnit    force;

    AngleUnit    angle;
    MomentumUnit momentum;
};

/**
 * @brief Default output units for the simulation.
 *
 * This constant defines the default units for position, velocity, and force
 * used throughout the simulation unless explicitly overridden.
 */
constexpr auto PQUnitDefaults = OutputUnits{
    .box      = UnitChoice<"Angstrom", mstd::units::angstrom>{},
    .position = UnitChoice<"Angstrom", mstd::units::angstrom>{},
    .velocity =
        UnitChoice<"Angstrom s-1", mstd::units::angstrom / mstd::units::s>{},
    .force = UnitChoice<
        "kcal mol-1 Angstrom-1",
        mstd::units::kcal / mstd::units::mol / mstd::units::angstrom>{},
    .angle    = UnitChoice<"deg", mstd::units::deg>{},
    .momentum = UnitChoice<
        "g mol-1 Angstrom fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom /
            mstd::units::fs>{},
};

/**
 * @brief Default output units for ASE trajectory output.
 *
 * This constant defines the default units for position, velocity, and force
 * used specifically for ASE trajectory output unless explicitly overridden.
 */
constexpr auto AseUnitDefaults = OutputUnits{
    .box      = UnitChoice<"Angstrom", mstd::units::angstrom>{},
    .position = UnitChoice<"Angstrom", mstd::units::angstrom>{},
    .velocity =
        UnitChoice<"Angstrom fs-1", mstd::units::angstrom / mstd::units::fs>{},
    .force = UnitChoice<
        "eV Angstrom-1",
        mstd::units::electronvolt / mstd::units::angstrom>{},
    .angle    = UnitChoice<"deg", mstd::units::deg>{},
    .momentum = UnitChoice<
        "sqrt(eV/amu) g mol-1",
        sqrt(mstd::units::electronvolt / mstd::units::amu) * mstd::units::g /
            mstd::units::mol>{},
};

/**
 * @brief Default output units for H5MD trajectory output.
 *
 * This constant defines the default units for position, velocity, and force
 * used specifically for H5MD trajectory output unless explicitly overridden.
 */
constexpr auto H5MDUnitDefaults = OutputUnits{
    .box      = UnitChoice<"Angstrom", mstd::units::angstrom>{},
    .position = UnitChoice<"Angstrom", mstd::units::angstrom>{},
    .velocity =
        UnitChoice<"Angstrom fs-1", mstd::units::angstrom / mstd::units::fs>{},
    .force = UnitChoice<
        "kcal mol-1 Angstrom-1",
        mstd::units::kcal / mstd::units::mol / mstd::units::angstrom>{},
    .angle    = UnitChoice<"deg", mstd::units::deg>{},
    .momentum = UnitChoice<
        "g mol-1 Angstrom fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom /
            mstd::units::fs>{},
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
    Setting<OutputUnits, "Output Units"> _outputUnits;

    OutputUnits _pqOutputUnits   = PQUnitDefaults;
    OutputUnits _aseOutputUnits  = AseUnitDefaults;
    OutputUnits _h5MDOutputUnits = H5MDUnitDefaults;

   public:
    SETTING_SETTER_BY_USER(_outputUnits);

    [[nodiscard]]
    OutputUnits getPQOutputUnits() const;

    [[nodiscard]]
    OutputUnits getAseOutputUnits() const;

    [[nodiscard]]
    OutputUnits getH5MDOutputUnits() const;
};

#endif   // SETTINGS__UNIT_SETTINGS_HPP
