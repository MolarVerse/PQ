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

#include "energyColumns.hpp"

#include <algorithm>
#include <format>

#include "constraintSettings.hpp"
#include "enums/thermostat.hpp"
#include "enums/units.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "manostatSettings.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "thermostatSettings.hpp"
#include "units/units.hpp"
#include "version.hpp"

namespace out
{
    /**
     * @brief collect the active energy columns in output order
     *
     * @details
     * - Coulomb and Non-Coulomb energies contain the intra and inter energies.
     * - Bond, Angle, Dihedral and Improper energies are only available if the
     * force field is active.
     * - qm energy is only available if qm is active.
     * - coulomb and non-coulomb energies are only available if mm is active.
     * - volume and density are only available if manostat is active.
     * - nose hoover momentum and friction energies are only available if nose
     * hoover thermostat is active.
     *
     * @param physicalData the physical data of the system
     * @param settings the simulation settings
     */
    EnergyColumns::EnergyColumns(
        const physicalData::PhysicalData &physicalData,
        const Settings                   &settings
    )
    {
        using enum EnergyColumnFormat;

        const auto &units = settings.unitSettings.getPQOutputUnits();

        const auto energyUnitLabel =
            unitLabel(units.energy, UnitLabelStyle::Input);

        _add(
            {.name  = "TEMPERATURE",
             .unit  = unitLabel(units.temperature, UnitLabelStyle::Input),
             .value = toUnit(
                 physicalData.get_temperature().quantity_from_zero(),
                 units.temperature
             )}
        );
        _add({
            .name  = "PRESSURE",
            .unit  = unitLabel(units.pressure, UnitLabelStyle::Input),
            .value = toUnit(physicalData.get_pressure(), units.pressure),
        });
        _add({
            .name  = "E(TOT)",
            .unit  = energyUnitLabel,
            .value = toUnit(physicalData.getTotalEnergy(), units.energy),
        });

        if (isQMActivated(settings.generalSettings.get_jobType()))
        {
            _add({
                .name  = "E(QM)",
                .unit  = energyUnitLabel,
                .value = toUnit(
                    physicalData.get_qmEnergy() -
                        physicalData.get_qmReferenceEnergy(),
                    units.energy
                ),
            });
            _add({
                .name  = "N(QM-ATOMS)",
                .unit  = "-",
                .value = physicalData.get_nQMAtoms(),
            });
        }

        _add({
            .name  = "E(KIN)",
            .unit  = energyUnitLabel,
            .value = toUnit(physicalData.get_kineticEnergy(), units.energy),
        });
        _add({
            .name  = "E(INTRA)",
            .unit  = energyUnitLabel,
            .value = toUnit(physicalData.getIntraEnergy(), units.energy),
        });

        if (isMMActivated(settings.generalSettings.get_jobType()))
        {
            _add({
                .name  = "E(COUL)",
                .unit  = energyUnitLabel,
                .value = toUnit(physicalData.get_coulombEnergy(), units.energy),
            });
            _add({
                .name = "E(NON-COUL)",
                .unit = energyUnitLabel,
                .value =
                    toUnit(physicalData.get_nonCoulombEnergy(), units.energy),
            });
        }

        if (settings.forceFieldSettings.isActive())
        {
            _add({
                .name  = "E(BOND)",
                .unit  = energyUnitLabel,
                .value = toUnit(physicalData.get_bondEnergy(), units.energy),
            });
            _add({
                .name  = "E(ANGLE)",
                .unit  = energyUnitLabel,
                .value = toUnit(physicalData.get_angleEnergy(), units.energy),
            });
            _add({
                .name = "E(DIHEDRAL)",
                .unit = energyUnitLabel,
                .value =
                    toUnit(physicalData.get_dihedralEnergy(), units.energy),
            });
            _add({
                .name = "E(IMPROPER)",
                .unit = energyUnitLabel,
                .value =
                    toUnit(physicalData.get_improperEnergy(), units.energy),
            });
        }

        if (isHybridJobType(settings.generalSettings.get_jobType()))
        {
            _add({
                .name  = "N(SM-MOL)",
                .unit  = "-",
                .value = physicalData.get_numberOfSmoothingMol(),
            });
            _add({
                .name = "E(QM-REF)",
                .unit = energyUnitLabel,
                .value =
                    toUnit(physicalData.get_qmReferenceEnergy(), units.energy),
            });
        }

        if (settings.manostatSettings.get_manostatType() != ManostatType::NONE)
        {
            _add({
                .name  = "VOLUME",
                .unit  = unitLabel(units.volume, UnitLabelStyle::Input),
                .value = toUnit(physicalData.get_volume(), units.volume),
            });
            _add({
                .name  = "DENSITY",
                .unit  = unitLabel(units.density, UnitLabelStyle::Input),
                .value = toUnit(physicalData.get_density(), units.density),
            });

            if (settings.manostatSettings.get_fixedAxis() != FixedAxis::NONE)
            {
                _add({
                    .name  = "P(COUPLED)",
                    .unit  = unitLabel(units.pressure, UnitLabelStyle::Input),
                    .value = toUnit(
                        physicalData.get_coupledPressure(),
                        units.pressure
                    ),
                    .aloneInInfoRow = true,
                });
            }
        }

        if (isNoseHooverType(settings.thermostatSettings.get_thermostatType()))
        {
            _add({
                .name  = "E(NH-MOMENTUM)",
                .unit  = energyUnitLabel,
                .value = toUnit(
                    physicalData.get_noseHooverMomentumEnergy(),
                    units.energy
                ),
            });
            _add({
                .name  = "E(NH-FRICTION)",
                .unit  = "-",
                .value = physicalData.get_noseHooverFrictionEnergy()
                             .numerical_value_in(one),
            });
        }

        if (settings.constraintSettings.isDistanceConstraintsActivated())
        {
            _add({
                .name  = "LOWER-DIST-CONSTR",
                .unit  = energyUnitLabel,
                .value = toUnit(
                    physicalData.get_lowerDistanceConstraints(),
                    units.energy
                ),
            });
            _add({
                .name  = "UPPER-DIST-CONSTR",
                .unit  = energyUnitLabel,
                .value = toUnit(
                    physicalData.get_upperDistanceConstraints(),
                    units.energy
                ),
            });
        }

        if (settings.generalSettings.get_cvsActivated())
        {
            _add(
                {.name  = "TOTAL-BIAS",
                 .unit  = energyUnitLabel,
                 .value = toUnit(physicalData.get_biasEnergy(), units.energy),
                 .aloneInInfoRow = true}
            );
        }

        _add({
            .name   = "MOMENTUM",
            .unit   = unitLabel(units.momentum, UnitLabelStyle::Input),
            .value  = toUnit(norm(physicalData.get_momentum()), units.momentum),
            .format = SCIENTIFIC,
        });
        _add({
            .name   = "LOOPTIME",
            .unit   = "s",
            .value  = physicalData.get_loopTime().numerical_value_in(s),
            .format = TIME,
        });
    }

    /**
     * @brief get the active columns
     *
     * @return std::span<const EnergyColumn>
     */
    std::span<const EnergyColumn> EnergyColumns::get() const
    {
        return std::span<const EnergyColumn>(_columns).first(_size);
    }

    /**
     * @brief append a column
     *
     * @details spaces in the unit are replaced by underscores, so that the
     * unit of a column is a single word for readers that split the energy
     * header and the info file rows on whitespace
     *
     * @param column
     *
     * @throw std::out_of_range if more than maxColumns columns are added
     */
    void EnergyColumns::_add(const EnergyColumn &column)
    {
        auto &entry = _columns.at(_size);
        entry       = column;

        std::ranges::replace(entry.unit, ' ', '_');
        ++_size;
    }

    /**
     * @brief column label with unit, e.g. "E(TOT)[kcal/mol]"
     *
     * @param column
     * @return std::string
     */
    std::string energyColumnLabel(const EnergyColumn &column)
    {
        return std::format("{}[{}]", column.name, column.unit);
    }

    /**
     * @brief first line of the .en file, marks it as a PQ energy file
     *
     * @return std::string without trailing newline
     */
    std::string energyFileMarker()
    {
        return std::format("# PQ energy file {}", CURRENT_VERSION.to_string());
    }

    /**
     * @brief column names line of the .en file, one token per data column
     *
     * @details "#STEP[-] TEMPERATURE[K] ...": the '#' is glued
     * to the first token, so token i is column i also in a spreadsheet;
     * names and units are those of the info file, so readers can use it
     * instead
     *
     * @param columns
     * @return std::string without trailing newline
     */
    std::string energyFileHeader(const EnergyColumns &columns)
    {
        std::string header = "#STEP[-]";

        for (const auto &column : columns.get())
        {
            header += ' ';
            header += energyColumnLabel(column);
        }

        return header;
    }

}   // namespace out
