#include "enums/outputQuantities.hpp"

#include <utility>

#include "unit_types.hpp"
#include "units.hpp"

/**
 * Converts a position to its numerical value in the specified unit.
 *
 * @param position The position to convert.
 * @param unit The unit to convert the position to.
 * @return The numerical value of the position in the specified unit.
 */
linalg::Vec3D toValue(const Pos3D& position, PositionUnit unit)
{
    switch (unit)
    {
        case PositionUnit::angstrom:
            return position.numerical_value_in(angstrom);
        case PositionUnit::nm: return position.numerical_value_in(nm);
        case PositionUnit::bohr: return position.numerical_value_in(bohr);
    }

    std::unreachable();
}

/**
 * Converts a velocity to its numerical value in the specified unit.
 *
 * @param velocity The velocity to convert.
 * @param unit The unit to convert the velocity to.
 * @return The numerical value of the velocity in the specified unit.
 */
linalg::Vec3D toValue(const Vel3D& velocity, VelocityUnit unit)
{
    switch (unit)
    {
        case VelocityUnit::angstrom_per_fs:
            return velocity.numerical_value_in(angstrom / fs);
        case VelocityUnit::angstrom_per_s:
            return velocity.numerical_value_in(angstrom / s);
        case VelocityUnit::nm_per_ps:
            return velocity.numerical_value_in(nm / ps);
        case VelocityUnit::bohr_per_fs:
            return velocity.numerical_value_in(bohr / fs);
    }

    std::unreachable();
}

/**
 * Converts a force to its numerical value in the specified unit.
 *
 * @param force The force to convert.
 * @param unit The unit to convert the force to.
 * @return The numerical value of the force in the specified unit.
 */
linalg::Vec3D toValue(const Force3D& force, ForceUnit unit)
{
    switch (unit)
    {
        case ForceUnit::kcal_per_mol_per_angstrom:
            return force.numerical_value_in(kcal_per_mol / angstrom);
        case ForceUnit::kj_per_angstrom:
            return (force / avogadro_constant)
                .numerical_value_in(kJ / angstrom);
        case ForceUnit::ev_per_angstrom:
            return (force / avogadro_constant)
                .numerical_value_in(eV / angstrom);
        case ForceUnit::hartree_per_bohr:
            return (force / avogadro_constant)
                .numerical_value_in(hartree / bohr);
    }

    std::unreachable();
}

/**
 * Converts an angle to its numerical value in the specified unit.
 *
 * @param angle The angle to convert.
 * @param unit The unit to convert the angle to.
 * @return The numerical value of the angle in the specified unit.
 */
linalg::Vec3D toValue(const Angle3D& angle, AngleUnit unit)
{
    switch (unit)
    {
        case AngleUnit::deg: return angle.numerical_value_in(deg);
        case AngleUnit::rad: return angle.numerical_value_in(rad);
    }

    std::unreachable();
}
