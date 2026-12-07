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

#ifndef SETTINGS__UNIT_SETTINGS_HPP
#define SETTINGS__UNIT_SETTINGS_HPP

#include <mstd/units.hpp>

#include "setting.hpp"
#include "units/unitVariants.hpp"

/**
 * @brief Struct representing the output units for box, position, velocity,
 * force, angle and momentum.
 *
 * This struct is used to define the units of output quantities in the
 * simulation.
 */
struct OutputUnits
{
    /// unit of the box edges and box dimensions
    LengthUnit box;

    /// unit of the atom positions
    LengthUnit position;

    /// unit of the atom velocities
    VelocityUnit velocity;

    /// unit of the atom forces
    ForceUnit force;

    /// unit of the box angles
    AngleUnit angle;

    /// unit of the atom momenta (mass times velocity)
    MomentumUnit momentum;

    /// unit of the atom angular momenta (position cross momentum)
    AngularMomentumUnit angularMomentum;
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
    .angularMomentum = UnitChoice<
        "g mol-1 Angstrom2 fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom *
            mstd::units::angstrom / mstd::units::fs>{},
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
    .angularMomentum = UnitChoice<
        "g mol-1 Angstrom2 fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom *
            mstd::units::angstrom / mstd::units::fs>{}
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
    .angularMomentum = UnitChoice<
        "g mol-1 Angstrom2 fs-1",
        mstd::units::g / mstd::units::mol * mstd::units::angstrom *
            mstd::units::angstrom / mstd::units::fs>{},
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
    /// output units chosen by the user, used for all output formats
    Setting<OutputUnits, "Output Units"> _outputUnits;

    /// defaults for the plain PQ output files (xyz, extxyz, ...)
    OutputUnits _pqOutputUnits = PQUnitDefaults;

    /// defaults for the ASE trajectory
    OutputUnits _aseOutputUnits = AseUnitDefaults;

    /// defaults for the H5MD trajectory
    OutputUnits _h5MDOutputUnits = H5MDUnitDefaults;

   public:
    /// set_outputUnitsByUser: set the output units for all output formats
    SETTING_SETTER_BY_USER(_outputUnits);

    /// output units of the plain PQ files (user choice or PQ defaults)
    [[nodiscard]]
    OutputUnits getPQOutputUnits() const;

    /// output units of the ASE trajectory (user choice or ASE defaults)
    [[nodiscard]]
    OutputUnits getAseOutputUnits() const;

    /// output units of the H5MD file (user choice or H5MD defaults)
    [[nodiscard]]
    OutputUnits getH5MDOutputUnits() const;
};

#endif   // SETTINGS__UNIT_SETTINGS_HPP
