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

#ifndef UTILITIES__STRONG_TYPES_HPP
#define UTILITIES__STRONG_TYPES_HPP

#include <cstddef>
#include <format>
#include <mstd/types.hpp>

#include "units/unit_types.hpp"

template <typename Tag>
using StrongSizeT = mstd::StrongType<
    size_t,
    Tag,
    mstd::StrongTypeTrait::ORDERED | mstd::StrongTypeTrait::HASHABLE |
        mstd::StrongTypeTrait::INCREMENT>;

template <typename Tag>
using StrongString = mstd::StrongType<
    std::string,
    Tag,
    mstd::StrongTypeTrait::ORDERED | mstd::StrongTypeTrait::HASHABLE>;

struct AtomNumberTag
{
};
using AtomNumber = StrongSizeT<struct AtomNumberTag>;

struct MolecularAtomIndexTag
{
    static std::string toString(const size_t &value);
};

inline std::string MolecularAtomIndexTag::toString(const size_t &value)
{
    return std::format("MolecularAtomIndex({})", value);
}

using MolecularAtomIndex = StrongSizeT<struct MolecularAtomIndexTag>;

struct GlobalAtomIndexTag
{
    static std::string toString(const size_t &value);
};

inline std::string GlobalAtomIndexTag::toString(const size_t &value)
{
    return std::format("GlobalAtomIndex({})", value);
}

using GlobalAtomIndex = StrongSizeT<struct GlobalAtomIndexTag>;

struct MoleculeIndexTag
{
    static std::string toString(const size_t &value);
};

inline std::string MoleculeIndexTag::toString(const size_t &value)
{
    return std::format("MoleculeIndex({})", value);
}

using MoleculeIndex = StrongSizeT<struct MoleculeIndexTag>;

struct MolTypeIndexTag
{
    static std::string toString(const size_t &value);
};

inline std::string MolTypeIndexTag::toString(const size_t &value)
{
    return std::format("MolTypeIndex({})", value);
}

using MolTypeIndex = StrongSizeT<struct MolTypeIndexTag>;

struct AtomTypeTag
{
};
using AtomType = StrongSizeT<struct AtomTypeTag>;

struct ExtAtomTypeTag
{
    static std::string toString(const size_t &value);
};

inline std::string ExtAtomTypeTag::toString(const size_t &value)
{
    return std::format("ExtAtomType({})", value);
}

using ExtAtomType = StrongSizeT<struct ExtAtomTypeTag>;

struct MolTypeTag
{
    static std::string toString(const size_t &value);
};

inline std::string MolTypeTag::toString(const size_t &value)
{
    return std::format("MolType({})", value);
}

using MolType = StrongSizeT<struct MolTypeTag>;

struct BondIdTag
{
    static std::string toString(const size_t &value);
};

inline std::string BondIdTag::toString(const size_t &value)
{
    return std::format("BondId({})", value);
}

using BondId = StrongSizeT<struct BondIdTag>;

struct AngleIdTag
{
    static std::string toString(const size_t &value);
};

inline std::string AngleIdTag::toString(const size_t &value)
{
    return std::format("AngleId({})", value);
}

using AngleId = StrongSizeT<struct AngleIdTag>;

struct DihedralIdTag
{
    static std::string toString(const size_t &value);
};

inline std::string DihedralIdTag::toString(const size_t &value)
{
    return std::format("DihedralId({})", value);
}

using DihedralId = StrongSizeT<struct DihedralIdTag>;

struct ExtVdwTypeTag
{
    static std::string toString(const size_t &value);
};

inline std::string ExtVdwTypeTag::toString(const size_t &value)
{
    return std::format("ExtVdwType({})", value);
}

using ExtVdwType = StrongSizeT<struct ExtVdwTypeTag>;

struct VdwTypeTag
{
    static std::string toString(const size_t &value);
};

inline std::string VdwTypeTag::toString(const size_t &value)
{
    return std::format("VdwType({})", value);
}

using VdwType = StrongSizeT<struct VdwTypeTag>;

struct CVLabelTag
{
    static std::string toString(const std::string &value);
};

inline std::string CVLabelTag::toString(const std::string &value)
{
    return std::format("CVLabel({})", value);
}

using CVLabel = StrongString<struct CVLabelTag>;

/**
 * @struct LJParams
 *
 * @brief Struct to hold Lennard-Jones parameters c6 and c12
 *
 */
struct LJParams
{
    // TODO(97gamjak): why initialize these??
    C6  c6  = C6::zero();
    C12 c12 = C12::zero();

    [[nodiscard]]
    bool operator==(const LJParams &other) const;
};

/**
 * @struct MorseParams
 *
 * @brief Struct to hold Morse parameters dissociationEnergy, wellWidth and
 * equilibriumDistance
 *
 */
struct MorseParams
{
    EnergyPerMol dissociationEnergy;
    InvDistance  wellWidth;
    Distance     equilibriumDistance;

    [[nodiscard]]
    bool operator==(const MorseParams &other) const;
};

/**
 * @struct BuckinghamParams
 *
 * @brief Struct to hold Buckingham parameters a, dRho and c6
 *
 */
struct BuckinghamParams
{
    EnergyPerMol scaling;
    InvDistance  dRho;
    C6           c6;

    [[nodiscard]]
    bool operator==(const BuckinghamParams &other) const;
};

struct AngleParams
{
    Angle              equilibrium;
    AngleForceConstant forceConstant;

    [[nodiscard]]
    bool operator==(const AngleParams &other) const;
};

struct BondParams
{
    Distance      equilibrium;
    ForceConstant forceConstant;

    [[nodiscard]]
    bool operator==(const BondParams &other) const;
};

struct DihedralParams
{
    EnergyPerMol forceConstant;   // Energy unit for dihedral force constant
    double       frequency;
    Angle        phaseShift;

    [[nodiscard]]
    bool operator==(const DihedralParams &other) const;
};

struct JCouplingParams
{
    double J0;
    double forceConstant;
    double a;
    double b;
    double c;
    Angle  phaseShift;

    [[nodiscard]]
    bool operator==(const JCouplingParams &other) const;
};

#endif   // UTILITIES__STRONG_TYPES_HPP
