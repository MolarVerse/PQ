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

#ifndef TESTS__INCLUDE__CVS__CV_FORCE_CHECK_HPP
#define TESTS__INCLUDE__CVS__CV_FORCE_CHECK_HPP

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "atom.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace cvtest
{
    /**
     * @brief value of a CV in its natural unit (Angstrom or rad)
     *
     * @param value the value of the CV
     * @return the number in Angstrom or rad
     */
    template <typename Q>
    double numericalValue(const Q &value)
    {
        if constexpr (std::is_same_v<Q, Angle>)
        {
            return value.numerical_value_in(rad);
        }
        else
        {
            return value.numerical_value_in(angstrom);
        }
    }

    /**
     * @brief a bias slope of one kcal/mol per unit of the CV
     *
     * @return the slope dE/dCV
     */
    template <typename Q>
    ForceFor<Q> unitSlope()
    {
        if constexpr (std::is_same_v<Q, Angle>)
        {
            return 1.0 * kcal_per_mol / rad;
        }
        else
        {
            return 1.0 * kcal_per_mol / angstrom;
        }
    }

    /**
     * @brief value of the CV for the current positions, the cache is dropped
     * first so that the geometry is evaluated anew
     *
     * @param collectiveVariable the CV
     * @param simulationBox the box with the atoms of the CV
     * @return the value in Angstrom or rad
     */
    template <typename CVType>
    double freshValue(
        CVType                      &collectiveVariable,
        const molsys::SimulationBox &simulationBox
    )
    {
        collectiveVariable.clearCache();
        return numericalValue(collectiveVariable.calculate(simulationBox));
    }

    /**
     * @brief checks the force of a CV against central differences
     *
     * @details with dE/dCV = 1 the force on every coordinate is -dCV/dx. The
     * force is applied on zeroed forces and compared with
     * -(CV(x+h) - CV(x-h)) / 2h for every coordinate of every atom.
     *
     * @param collectiveVariable the CV to check
     * @param simulationBox the box with the atoms of the CV
     * @param atoms the atoms whose forces are checked
     * @param step displacement h of a coordinate in Angstrom
     * @param tolerance relative tolerance, scaled with max(1, |expected|)
     */
    template <typename CVType>
    void expectForcesMatchFiniteDifferences(
        CVType                            &collectiveVariable,
        const molsys::SimulationBox       &simulationBox,
        const std::vector<molsys::Atom *> &atoms,
        double                             step,
        double                             tolerance
    )
    {
        using Q = typename CVType::value_type;

        for (auto *atom : atoms)
        {
            atom->set_force(Force3D::zero());
        }

        collectiveVariable.clearCache();
        static_cast<void>(
            collectiveVariable.applyBiasForce(simulationBox, unitSlope<Q>())
        );
        collectiveVariable.clearCache();

        for (auto *atom : atoms)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const auto original = atom->get_position();
                auto       shifted  = original;

                shifted[axis] = original[axis] + (step * angstrom);
                atom->set_position(shifted);
                const auto plus = freshValue(collectiveVariable, simulationBox);

                shifted[axis] = original[axis] - (step * angstrom);
                atom->set_position(shifted);
                const auto minus =
                    freshValue(collectiveVariable, simulationBox);

                atom->set_position(original);
                collectiveVariable.clearCache();

                const auto expected = -(plus - minus) / (2.0 * step);
                const auto actual = atom->get_force()[axis].numerical_value_in(
                    kcal_per_mol / angstrom
                );

                EXPECT_NEAR(
                    actual,
                    expected,
                    tolerance * std::max(1.0, std::abs(expected))
                ) << "atom "
                  << atom->get_name() << ", axis " << axis;
            }
        }
    }

    /**
     * @brief like the overload with all arguments, with a step of 1e-5
     * Angstrom and a tolerance of 1e-6
     *
     * @param collectiveVariable the CV to check
     * @param simulationBox the box with the atoms of the CV
     * @param atoms the atoms whose forces are checked
     */
    template <typename CVType>
    void expectForcesMatchFiniteDifferences(
        CVType                            &collectiveVariable,
        const molsys::SimulationBox       &simulationBox,
        const std::vector<molsys::Atom *> &atoms
    )
    {
        expectForcesMatchFiniteDifferences(
            collectiveVariable,
            simulationBox,
            atoms,
            1.0e-5,
            1.0e-6
        );
    }

}   // namespace cvtest

#endif   // TESTS__INCLUDE__CVS__CV_FORCE_CHECK_HPP
