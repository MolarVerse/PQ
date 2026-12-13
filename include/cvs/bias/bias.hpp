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

#ifndef CVS__BIAS__BIAS_HPP
#define CVS__BIAS__BIAS_HPP

#include <string>

#include "strongTypes.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;
}   // namespace molsys

class UnitSettings;

namespace cv
{
    /**
     * Abstract base class for bias potentials applied to a simulation box.
     *
     * This class defines the interface for bias potentials, which contribute
     * to the energy of the system and may apply forces to the simulation box.
     * Derived classes must implement the apply() method.
     */
    class Bias
    {
       public:
        virtual ~Bias() = default;

        /**
         * @brief Apply the bias to the given simulation box
         *
         * @param simulationBox The simulation box to which the bias is applied
         * @return EnergyPerMol The energy contribution from the bias
         */
        [[nodiscard]]
        virtual EnergyPerMol apply(
            const molsys::SimulationBox& simulationBox
        ) = 0;

        /**
         * @brief Get the label of the collective variable associated with this
         * bias
         *
         * @return CVLabel The label of the collective variable
         */
        [[nodiscard]]
        virtual CVLabel getCVLabel() const = 0;

        /**
         * @brief one-line description of the bias and its parameters, used as
         * a comment line in the CV output file
         *
         * @return std::string
         */
        [[nodiscard]]
        virtual std::string describe() const = 0;

        /**
         * @brief Get the raw value of the collective variable associated with
         * this bias
         *
         * @param settings The unit settings to use for the conversion
         * @return double The raw value of the collective variable in the
         * specified units
         */
        [[nodiscard]]
        virtual double getRawCVValue(const UnitSettings& settings) const = 0;
    };
}   // namespace cv

#endif   // CVS__BIAS__BIAS_HPP
