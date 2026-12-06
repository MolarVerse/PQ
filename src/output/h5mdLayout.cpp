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

#include "h5mdLayout.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "atomicNumber.hpp"
#include "box.hpp"
#include "frame.hpp"
#include "enums/units.hpp"
#include "staticMatrix.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"
#include "version.hpp"

namespace out::h5md
{
    /**
     * @brief atomic number of each atom, 0 for dummy atoms
     *
     * @param frame
     *
     * @return std::variant<std::vector<int>, std::vector<std::string>>
     */
    std::variant<std::vector<int>, std::vector<std::string>> species(
        const Frame &frame
    )
    {
        std::vector<int> numbers;
        numbers.reserve(frame.atoms.size());
        for (const auto &atom : frame.atoms)
        {
            numbers.push_back(atomicNumber(atom.name));
        }

        return numbers;
    }

    /**
     * @brief PQ atom name of each atom
     *
     * @param frame
     *
     * @return std::variant<std::vector<int>, std::vector<std::string>>
     */
    std::variant<std::vector<int>, std::vector<std::string>> atomNames(
        const Frame &frame
    )
    {
        std::vector<std::string> names;
        names.reserve(frame.atoms.size());
        for (const auto &atom : frame.atoms)
        {
            names.push_back(atom.name);
        }

        return names;
    }

    /**
     * @brief box vectors as rows
     *
     * @param frame
     * @param outputUnits
     * @param values
     */
    void boxEdges(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    )
    {
        values = toUnit(
                     linalg::transpose(frame.box->getBoxMatrix()),
                     outputUnits.box
        )
                     .toStdVector();
    }

    /**
     * @brief positions wrapped into the box
     *
     * @param frame
     * @param outputUnits
     * @param values
     */
    void positions(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    )
    {
        values.clear();
        for (const auto &atom : frame.atoms)
        {
            const auto position = toUnit(
                frame.box->wrapPositionIntoBox(atom.position),
                outputUnits.position
            );
            values.insert(values.end(), position.begin(), position.end());
        }
    }

    /**
     * @brief velocities
     *
     * @param frame
     * @param outputUnits
     * @param values
     */
    void velocities(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    )
    {
        values.clear();
        for (const auto &atom : frame.atoms)
        {
            const auto velocity =
                toUnit(atom.velocity, outputUnits.velocity);
            values.insert(values.end(), velocity.begin(), velocity.end());
        }
    }

    /**
     * @brief forces
     *
     * @param frame
     * @param outputUnits
     * @param values
     */
    void forces(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    )
    {
        values.clear();
        for (const auto &atom : frame.atoms)
        {
            const auto force = toUnit(atom.force, outputUnits.force);
            values.insert(values.end(), force.begin(), force.end());
        }
    }

    /**
     * @brief partial charges in e
     *
     * @param frame
     * @param values
     */
    void charges(
        const Frame &frame,
        const OutputUnits & /*outputUnits*/,
        std::vector<double> &values
    )
    {
        values.clear();
        for (const auto &atom : frame.atoms)
        {
            values.push_back(atom.charge.numerical_value_in(elementary_charge));
        }
    }

    /**
     * @brief potential energy in kcal mol-1
     *
     * @param frame
     * @param values
     */
    void potentialEnergy(
        const Frame &frame,
        const OutputUnits & /*outputUnits*/,
        std::vector<double> &values
    )
    {
        values.assign(
            1,
            frame.potentialEnergy.numerical_value_in(kcal_per_mol)
        );
    }

    /**
     * @brief groups written when the file is opened: H5MD version, author
     * and creator
     *
     * @return std::vector<Group>
     */
    std::vector<Group> fileGroups()
    {
        const Attribute program{.name = "name", .value = std::string{"PQ"}};

        return {
            {.path       = "h5md",
             .attributes = {{.name = "version", .value = std::vector{1, 1}}},
             .datasets   = {},
             .elements   = {}},
            {.path       = "h5md/author",
             .attributes = {program},
             .datasets   = {},
             .elements   = {}},
            {.path = "h5md/creator",
             .attributes =
                 {program,
                  {.name = "version", .value = CURRENT_VERSION.to_string()}},
             .datasets = {},
             .elements = {}},
        };
    }

    /**
     * @brief groups written with the first frame, parents before children
     *
     * @param outputUnits units of box, positions, velocities and forces
     *
     * @return std::vector<Group>
     */
    std::vector<Group> frameGroups(const OutputUnits &outputUnits)
    {
        return {
            {.path       = "particles",
             .attributes = {},
             .datasets   = {},
             .elements   = {}},
            {.path       = "particles/all",
             .attributes = {},
             .datasets   = {{.name = "species", .read = species}},
             .elements =
                 {{.name        = "position",
                   .unit = unitLabel(outputUnits.position, UnitLabelStyle::H5MD),
                   .precision   = Precision::FLOAT32,
                   .perAtom     = true,
                   .spatialAxes = 1,
                   .fill        = positions},
                  {.name        = "velocity",
                   .unit = unitLabel(outputUnits.velocity, UnitLabelStyle::H5MD),
                   .precision   = Precision::FLOAT32,
                   .perAtom     = true,
                   .spatialAxes = 1,
                   .fill        = velocities},
                  {.name        = "force",
                   .unit = unitLabel(outputUnits.force, UnitLabelStyle::H5MD),
                   .precision   = Precision::FLOAT32,
                   .perAtom     = true,
                   .spatialAxes = 1,
                   .fill        = forces},
                  {.name        = "charge",
                   .unit        = "e",
                   .precision   = Precision::FLOAT32,
                   .perAtom     = true,
                   .spatialAxes = 0,
                   .fill        = charges}}},
            {.path = "particles/all/box",
             .attributes =
                 {{.name = "dimension", .value = std::vector{3}},
                  {.name  = "boundary",
                   .value = std::vector<std::string>(3, "periodic")}},
             .datasets = {},
             .elements =
                 {{.name        = "edges",
                   .unit = unitLabel(outputUnits.box, UnitLabelStyle::H5MD),
                   .precision   = Precision::FLOAT64,
                   .perAtom     = false,
                   .spatialAxes = 2,
                   .fill        = boxEdges}}},
            {.path       = "observables",
             .attributes = {},
             .datasets   = {},
             .elements =
                 {{.name        = "potential_energy",
                   .unit        = "kcal mol-1",
                   .precision   = Precision::FLOAT64,
                   .perAtom     = false,
                   .spatialAxes = 0,
                   .fill        = potentialEnergy}}},
            {.path       = "parameters",
             .attributes = {},
             .datasets   = {{.name = "atom_names", .read = atomNames}},
             .elements   = {}},
        };
    }

    /**
     * @brief step, time in fs and value with the unit of element
     *
     * @param element
     *
     * @return ElementSeries
     */
    ElementSeries elementSeries(const Element &element)
    {
        const std::string_view unit = "unit";

        return {
            .step = {.name = "step", .attributes = {}},
            .time =
                {.name       = "time",
                 .attributes = {{.name = unit, .value = std::string{"fs"}}}},
            .value = {
                .name       = "value",
                .attributes = {
                    {.name = unit, .value = element.unit}
                }
            },
        };
    }

    /**
     * @brief shape of the value of one frame
     *
     * @param element
     * @param nAtoms
     *
     * @return std::vector<std::size_t>
     */
    std::vector<std::size_t> frameShape(
        const Element &element,
        std::size_t    nAtoms
    )
    {
        std::vector<std::size_t> shape;
        if (element.perAtom)
        {
            shape.push_back(nAtoms);
        }

        shape.insert(shape.end(), element.spatialAxes, 3);
        return shape;
    }

    /**
     * @brief path of a dataset or element of group from the file root
     *
     * @param group
     * @param name
     *
     * @return std::string
     */
    std::string path(const Group &group, std::string_view name)
    {
        return std::string{group.path} + '/' + std::string{name};
    }

}   // namespace out::h5md
