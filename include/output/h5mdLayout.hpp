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

#ifndef OUTPUT__H5MD_LAYOUT_HPP
#define OUTPUT__H5MD_LAYOUT_HPP

#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace out
{
    struct Frame;   // forward declaration
}   // namespace out

/**
 * @brief groups, units and per-frame values of the H5MD layout, written by
 * the H5MD (HDF5) and the Zarr output
 */
namespace out::h5md
{
    inline constexpr int              VERSION_MAJOR = 1;
    inline constexpr int              VERSION_MINOR = 1;
    inline constexpr std::string_view PROGRAM       = "PQ";

    inline constexpr std::string_view H5MD_GROUP        = "h5md";
    inline constexpr std::string_view AUTHOR_GROUP      = "author";
    inline constexpr std::string_view CREATOR_GROUP     = "creator";
    inline constexpr std::string_view PARTICLES_GROUP   = "particles";
    inline constexpr std::string_view ALL_GROUP         = "all";
    inline constexpr std::string_view BOX_GROUP         = "box";
    inline constexpr std::string_view OBSERVABLES_GROUP = "observables";
    inline constexpr std::string_view PARAMETERS_GROUP  = "parameters";

    inline constexpr std::string_view SPECIES    = "species";
    inline constexpr std::string_view ATOM_NAMES = "atom_names";
    inline constexpr std::string_view STEP       = "step";
    inline constexpr std::string_view TIME       = "time";
    inline constexpr std::string_view VALUE      = "value";
    inline constexpr std::string_view TIME_UNIT  = "fs";

    inline constexpr std::string_view VERSION_ATTRIBUTE   = "version";
    inline constexpr std::string_view NAME_ATTRIBUTE      = "name";
    inline constexpr std::string_view DIMENSION_ATTRIBUTE = "dimension";
    inline constexpr std::string_view BOUNDARY_ATTRIBUTE  = "boundary";
    inline constexpr std::string_view UNIT_ATTRIBUTE      = "unit";

    inline constexpr int              BOX_DIMENSION = 3;
    inline constexpr std::string_view BOUNDARY      = "periodic";

    /**
     * @brief name and unit of a time-dependent element
     */
    struct ElementLayout
    {
        std::string_view name;
        std::string_view unit;
    };

    inline constexpr ElementLayout BOX_EDGES{
        .name = "edges",
        .unit = "Angstrom"
    };
    inline constexpr ElementLayout POSITION{
        .name = "position",
        .unit = "Angstrom"
    };
    inline constexpr ElementLayout VELOCITY{
        .name = "velocity",
        .unit = "Angstrom fs-1"
    };
    inline constexpr ElementLayout FORCE{
        .name = "force",
        .unit = "kcal mol-1 Angstrom-1"
    };
    inline constexpr ElementLayout CHARGE{.name = "charge", .unit = "e"};
    inline constexpr ElementLayout POTENTIAL_ENERGY{
        .name = "potential_energy",
        .unit = "kcal mol-1"
    };

    /**
     * @brief values of each element for one frame, in the element's unit
     * and in row-major order
     */
    struct FrameValues
    {
        std::vector<double>   boxEdges;
        std::vector<float>    position;
        std::vector<float>    velocity;
        std::vector<float>    force;
        std::vector<float>    charge;
        std::array<double, 1> potentialEnergy{};

        void fill(const Frame &frame);
    };

    [[nodiscard]] std::vector<int>         species(const Frame &frame);
    [[nodiscard]] std::vector<std::string> atomNames(const Frame &frame);
    [[nodiscard]] std::vector<std::string> boundary();

}   // namespace out::h5md

#endif   // OUTPUT__H5MD_LAYOUT_HPP
