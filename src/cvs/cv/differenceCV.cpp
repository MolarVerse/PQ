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

#include "cvs/cv/differenceCV.hpp"

#include <format>

#include "exceptions.hpp"

namespace cv
{
    /**
     * Constructor for DifferenceCV.
     *
     * @param cvs The two collective variables, the second is subtracted from
     * the first.
     * @param cvLabel The label of this collective variable.
     * @param settings The settings of this collective variable.
     *
     * @throws exc::InternalException if there are not exactly two CVs.
     */
    template <typename Q>
    DifferenceCV<Q>::DifferenceCV(
        const typename CVofCV<Q, CollectiveVariable<Q>>::CVs &cvs,
        const CVLabel                                        &cvLabel,
        const CVSettings                                     &settings
    )
        : CVofCV<Q, CollectiveVariable<Q>>(cvs, cvLabel, settings)
    {
        if (cvs.size() != nDependentCVs)
        {
            throw exc::InternalException(
                std::format(
                    "DifferenceCV '{}' needs exactly {} CVs, got {}",
                    cvLabel.get(),
                    nDependentCVs,
                    cvs.size()
                )
            );
        }
    }

    /**
     * @return The CV the second one is subtracted from.
     */
    template <typename Q>
    const CollectiveVariable<Q> &DifferenceCV<Q>::_first() const
    {
        return *this->_get_cvs()[0];
    }

    /**
     * @return The CV that is subtracted.
     */
    template <typename Q>
    const CollectiveVariable<Q> &DifferenceCV<Q>::_second() const
    {
        return *this->_get_cvs()[1];
    }

    /**
     * Compute the cached value of the difference between the two underlying
     * collective variables.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     *
     * @return The computed difference between the two underlying collective
     * variables.
     */
    template <typename Q>
    Q DifferenceCV<Q>::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        Q valueA = _first().calculate(simulationBox);
        Q valueB = _second().calculate(simulationBox);
        return difference(valueA, valueB);
    }

    /**
     * Compute the value of the difference between the two underlying
     * collective variables.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     *
     * @return The computed difference between the two underlying collective
     * variables.
     */
    template <typename Q>
    Q DifferenceCV<Q>::calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        return this->_getCache(simulationBox);
    }

    /**
     * Apply the bias force to the underlying collective variables.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     * @param dEdCV The derivative of the energy with respect to the collective
     * variable.
     */
    template <typename Q>
    VirialPerMol DifferenceCV<Q>::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const ForceFor<Q>           &dEdCV
    ) const
    {
        VirialPerMol virial0 = _first().applyBiasForce(simulationBox, dEdCV);
        VirialPerMol virial1 = _second().applyBiasForce(simulationBox, -dEdCV);
        return virial0 + virial1;
    }

    /**
     * Compute the difference between two values of the underlying collective
     * variables.
     *
     * @param valueA The value of the first collective variable.
     * @param valueB The value of the second collective variable.
     *
     * @return The computed difference between the two values.
     */
    template <typename Q>
    Q DifferenceCV<Q>::difference(const Q &valueA, const Q &valueB) const
    {
        return _first().difference(valueA, valueB);
    }

    /**
     * Describe the difference collective variable.
     *
     * @return A string describing the difference collective variable.
     */
    template <typename Q>
    std::string DifferenceCV<Q>::describe() const
    {
        return std::format(
            "DifferenceCV {} of cvs: {}, {}",
            this->get_label().toString(),
            _first().get_label().toString(),
            _second().get_label().toString()
        );
    }

    template class DifferenceCV<Pos>;
    template class DifferenceCV<Angle>;

}   // namespace cv
