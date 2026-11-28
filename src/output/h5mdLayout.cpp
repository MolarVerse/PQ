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
#include <vector>

#include "atomicNumber.hpp"
#include "box.hpp"
#include "frame.hpp"
#include "staticMatrix.hpp"
#include "units.hpp"

namespace out::h5md
{
    /**
     * @brief the values of frame; the vectors keep their memory
     *
     * @details edges are the box vectors as rows and positions are wrapped
     * into the box
     *
     * @param frame
     */
    void FrameValues::fill(const Frame &frame)
    {
        boxEdges = linalg::transpose(frame.box->getBoxMatrix())
                       .numerical_value_in(angstrom)
                       .toStdVector();

        position.clear();
        velocity.clear();
        force.clear();
        charge.clear();

        for (const auto &atom : frame.atoms)
        {
            const auto wrapped = frame.box->wrapPositionIntoBox(atom.position)
                                     .numerical_value_in(angstrom);
            const auto atomVelocity =
                atom.velocity.numerical_value_in(angstrom / fs);
            const auto atomForce =
                atom.force.numerical_value_in(kcal_per_mol / angstrom);

            for (std::size_t dim = 0; dim < 3; ++dim)
            {
                position.push_back(static_cast<float>(wrapped[dim]));
                velocity.push_back(static_cast<float>(atomVelocity[dim]));
                force.push_back(static_cast<float>(atomForce[dim]));
            }

            charge.push_back(
                static_cast<float>(
                    atom.charge.numerical_value_in(elementary_charge)
                )
            );
        }

        potentialEnergy[0] =
            frame.potentialEnergy.numerical_value_in(kcal_per_mol);
    }

    /**
     * @brief atomic number of each atom, 0 for dummy atoms
     *
     * @param frame
     *
     * @return std::vector<int>
     */
    std::vector<int> species(const Frame &frame)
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
     * @return std::vector<std::string>
     */
    std::vector<std::string> atomNames(const Frame &frame)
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
     * @brief boundary attribute of the box: periodic in every dimension
     *
     * @return std::vector<std::string>
     */
    std::vector<std::string> boundary()
    {
        return std::vector<std::string>(
            static_cast<std::size_t>(BOX_DIMENSION),
            std::string{BOUNDARY}
        );
    }

}   // namespace out::h5md
