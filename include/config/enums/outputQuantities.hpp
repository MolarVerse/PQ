#ifndef CONFIG__ENUMS__OUTPUT_QUANTITIES_HPP
#define CONFIG__ENUMS__OUTPUT_QUANTITIES_HPP

#include <cstdint>
#include <mstd/enum/enum.hpp>

#include "unit_types.hpp"
#include "vector3d.hpp"

#define OUTPUT_QUANTITIES_LIST(X) \
    X(Box)                        \
    X(Angle)                      \
    X(Position)                   \
    X(Velocity)                   \
    X(Force)

MSTD_ENUM(OutputQuantity, std::uint8_t, OUTPUT_QUANTITIES_LIST);

#undef OUTPUT_QUANTITIES_LIST

#define POSITION_UNIT_LIST(X) \
    X(angstrom)               \
    X(nm)                     \
    X(bohr)

MSTD_ENUM(PositionUnit, std::uint8_t, POSITION_UNIT_LIST);

#undef POSITION_UNIT_LIST

#define VELOCITY_UNIT_LIST(X) \
    X(angstrom_per_s)         \
    X(angstrom_per_fs)        \
    X(nm_per_ps)              \
    X(bohr_per_fs)

MSTD_ENUM(VelocityUnit, std::uint8_t, VELOCITY_UNIT_LIST);

#undef VELOCITY_UNIT_LIST

#define FORCE_UNIT_LIST(X)       \
    X(kj_per_angstrom)           \
    X(kcal_per_mol_per_angstrom) \
    X(ev_per_angstrom)           \
    X(hartree_per_bohr)

MSTD_ENUM(ForceUnit, std::uint8_t, FORCE_UNIT_LIST);

#undef FORCE_UNIT_LIST

#define ANGLE_UNIT_LIST(X) \
    X(deg)                 \
    X(rad)

MSTD_ENUM(AngleUnit, std::uint8_t, ANGLE_UNIT_LIST);

#undef ANGLE_UNIT_LIST

[[nodiscard]]
linalg::Vec3D toValue(const Pos3D& position, PositionUnit unit);

[[nodiscard]]
linalg::Vec3D toValue(const Vel3D& velocity, VelocityUnit unit);

[[nodiscard]]
linalg::Vec3D toValue(const Force3D& force, ForceUnit unit);

[[nodiscard]]
linalg::Vec3D toValue(const Angle3D& angle, AngleUnit unit);

#endif   // CONFIG__ENUMS__OUTPUT_QUANTITIES_HPP
