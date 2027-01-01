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

#ifndef CVS__CV__COLLECTIVE_VARIABLE_HPP
#define CVS__CV__COLLECTIVE_VARIABLE_HPP

#include <mstd/units/namespace.hpp>
#include <mstd/utils.hpp>
#include <string>

#include "cvs/cvInfo/cvSettings.hpp"
#include "strongTypes.hpp"
#include "units/templatedUnitTypes.hpp"

namespace molsys
{
    class Atom;            // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @class CollectiveVariable
     *
     * @brief abstract base for a scalar collective variable defined over a
     * fixed set of atoms, used to drive enhanced sampling bias potentials
     *
     * @details holds raw, non-owning Atom* -- the true owners are
     * SimulationBox/Molecule (via shared_ptr); a CollectiveVariable is a
     * pure observer/mutator of atom position and force. Unlike
     * connectivity::ConnectivityElement (used for bonded topology, which is
     * inherently molecule-scoped), a CV is addressed purely by global atom
     * identity -- it commonly spans multiple molecules (e.g. a
     * ligand-protein distance CV), matching how every comparable enhanced
     * sampling tool (PLUMED, COLVARS, GROMACS) specifies CVs by global atom
     * index rather than molecule-local index pairs.
     *
     * @note calculate() and applyBiasForce() each independently recompute
     * the underlying geometry (positions, distances, cross products). This
     * is a deliberate simplicity choice over caching intermediates between
     * the two calls: the atom counts involved are tiny (2-4 atoms), so the
     * duplicated cost is negligible, and it removes any temporal-coupling
     * requirement to call the two methods in a specific order.
     */
    template <typename Q>
    class CollectiveVariable
    {
       public:
        using value_type = Q;

       private:
        CVLabel    _label;
        CVSettings _settings;

       public:
        explicit CollectiveVariable(CVLabel label, CVSettings settings);
        virtual ~CollectiveVariable() = default;

        /**
         * @brief calculate the current value of the collective variable
         *
         * @param simulationBox the simulation box containing the atoms of
         * interest
         * @return Q
         */
        [[nodiscard]]
        virtual Q calculate(
            const molsys::SimulationBox &simulationBox
        ) const = 0;

        /**
         * @brief apply dEBias/dR = dEBias/dCV * dCV/dR onto this CV's atoms
         *
         * @details dEdCV is supplied by the caller (a Bias potential, e.g.
         * harmonic: dEdCV = k * (CV - CV0)) -- the CollectiveVariable itself
         * has no notion of a bias target or force constant, only of the
         * geometric quantity and its derivative with respect to atomic
         * positions
         *
         * @param simulationBox the simulation box containing the atoms of
         * interest
         * @param dEdCV
         *
         * @return VirialPerMol the computed virial per molecule resulting from
         * the applied bias force
         */
        virtual VirialPerMol applyBiasForce(
            const molsys::SimulationBox &simulationBox,
            const ForceFor<Q>           &dEdCV
        ) const = 0;

        /**
         * @brief compute the difference between two CV values
         *
         * @param valueA the first CV value
         * @param valueB the second CV value
         * @return Q the difference (valueA - valueB)
         */
        [[nodiscard]]
        virtual Q difference(const Q &valueA, const Q &valueB) const = 0;

        /**
         * @brief human-readable description, used in log/output
         *
         * @return std::string
         */
        [[nodiscard]] virtual std::string describe() const = 0;

        /**
         * @brief Clear any cached intermediate computations
         *
         * @note The base implementation does nothing. Derived classes that
         * maintain caches should override this method to clear them.
         */
        void virtual clearCache() = 0;

        CONST_GETTER(_label);

       protected:
        INTERNAL_CONST_GETTER(_settings);
    };

}   // namespace cv

#endif   // CVS__CV__COLLECTIVE_VARIABLE_HPP
