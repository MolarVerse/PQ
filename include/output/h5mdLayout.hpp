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

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "unitSettings.hpp"

namespace out
{
    struct Frame;   // forward declaration
}   // namespace out

/**
 * @brief groups, attributes, datasets and time-dependent elements of the
 * H5MD files PQ writes, independent of the storage format
 */
namespace out::h5md
{
    enum class Precision : std::uint8_t
    {
        FLOAT32,
        FLOAT64
    };

    using AttributeValue =
        std::variant<std::vector<int>, std::string, std::vector<std::string>>;
    using DatasetValues =
        std::variant<std::vector<int>, std::vector<std::string>>;

    using ReadDataset = DatasetValues (*)(const Frame &frame);
    using FillValues  = void (*)(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );

    /**
     * @brief an attribute of a group or dataset
     */
    struct Attribute
    {
        std::string_view name;
        AttributeValue   value;
    };

    /**
     * @brief a dataset written once from the first frame
     */
    struct Dataset
    {
        std::string_view name;
        ReadDataset      read;
    };

    /**
     * @brief a time-dependent element: values of every frame in one unit
     *
     * @details one value has an axis of nAtoms if perAtom, then spatialAxes
     * axes of length 3; fill writes it in row-major order
     */
    struct Element
    {
        std::string_view name;
        std::string      unit;
        Precision        precision;
        bool             perAtom;
        std::size_t      spatialAxes;
        FillValues       fill;
    };

    /**
     * @brief a group, path from the file root, with what it contains
     */
    struct Group
    {
        std::string_view path;

        // defaults let designated initializers omit empty members
        // NOLINTBEGIN(readability-redundant-member-init)
        std::vector<Attribute> attributes = {};
        std::vector<Dataset>   datasets   = {};
        std::vector<Element>   elements   = {};
        // NOLINTEND(readability-redundant-member-init)
    };

    /**
     * @brief one of the step, time and value series of an element
     */
    struct Series
    {
        std::string_view name;

        // NOLINTNEXTLINE(readability-redundant-member-init)
        std::vector<Attribute> attributes = {};
    };

    /**
     * @brief the step, time and value series of an element
     */
    struct ElementSeries
    {
        Series step;
        Series time;
        Series value;
    };

    [[nodiscard]] DatasetValues species(const Frame &frame);
    [[nodiscard]] DatasetValues atomNames(const Frame &frame);

    void boxEdges(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );
    void positions(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );
    void velocities(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );
    void forces(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );
    void charges(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );
    void potentialEnergy(
        const Frame         &frame,
        const OutputUnits   &outputUnits,
        std::vector<double> &values
    );

    [[nodiscard]] std::vector<Group> fileGroups();
    [[nodiscard]]
    std::vector<Group> frameGroups(const OutputUnits &outputUnits);

    [[nodiscard]] ElementSeries elementSeries(const Element &element);
    [[nodiscard]]
    std::vector<std::size_t> frameShape(
        const Element &element,
        std::size_t    nAtoms
    );
    [[nodiscard]] std::string path(const Group &group, std::string_view name);

}   // namespace out::h5md

#endif   // OUTPUT__H5MD_LAYOUT_HPP
