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

#include "adam.hpp"

#include <cmath>

#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace opt
{

    /**
     * @brief Constructor
     *
     * @param nAtoms
     */
    Adam::Adam(size_t nAtoms)
    {
        _momentum1.resize(nAtoms, Force3D::zero());
        _momentum2.resize(nAtoms, Force3DSquared::zero());
    }

    /**
     * @brief Constructor
     *
     * @param beta1
     * @param beta2
     * @param nAtoms
     */
    Adam::Adam(double beta1, double beta2, size_t nAtoms)
        : _beta1(beta1), _beta2(beta2)
    {
        _momentum1.resize(nAtoms, Force3D::zero());
        _momentum2.resize(nAtoms, Force3DSquared::zero());
    }

    /**
     * @brief Default constructor
     *
     */
    Adam::Adam() = default;

    Adam::~Adam() = default;

    /**
     * @brief get the maximum history length
     *
     * @return size_t
     */
    size_t Adam::getMaxHistoryLength() const { return _maxHistoryLength; }

    /**
     * @brief update the optimizer
     *
     * @param learningRate
     * @param step
     * @param simulationBox The simulation box containing the atoms to be
     * updated during this optimization step.
     */
    void Adam::update(
        double                 learningRate,
        size_t                 step,
        molsys::SimulationBox& simulationBox
    )
    {
        for (GlobalAtomIndex i{0}; i < simulationBox.getNumberOfAtoms(); ++i)
        {
            auto&      atom  = simulationBox.get_atoms(i);
            const auto force = atom.get_force();
            const auto pos   = atom.get_position();

            _momentum1[i.get()] =
                _beta1 * _momentum1[i.get()] - (1.0 - _beta1) * force;
            _momentum2[i.get()] =
                _beta2 * _momentum2[i.get()] + (1.0 - _beta2) * force * force;

            const auto epsilon = Force3DSquared{1e-8 * ForceSquared::unit};

            const auto mom1 =
                _momentum1[i.get()] / (1.0 - std::pow(_beta1, step));
            const auto mom2 =
                _momentum2[i.get()] / (1.0 - std::pow(_beta2, step)) + epsilon;

            const auto mom2sqrt = Force3D{
                mstd::sqrt(mom2[0]),
                mstd::sqrt(mom2[1]),
                mstd::sqrt(mom2[2])
            };

            // learning rate update for the atom's position using the Adam
            // optimizer formula - for the sake of the overload we unfortunately
            // need to work unitless
            auto pos_new = pos - learningRate * angstrom * mom1 / mom2sqrt;

            simulationBox.applyPBC(pos_new);

            atom.set_positionOld(pos);
            atom.set_position(pos_new);
        }
    }

}   // namespace opt
