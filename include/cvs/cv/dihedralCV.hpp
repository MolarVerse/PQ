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

#ifndef CVS__CV__DIHEDRAL_CV_HPP
#define CVS__CV__DIHEDRAL_CV_HPP

#include <string>

#include "collectiveVariable.hpp"
#include "cvs/cv/atomicCV.hpp"

namespace molsys
{
    class Atom;            // forward declaration
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace cv
{
    /**
     * @struct DihedralResult
     *
     * @brief Holds the result of the dihedral angle calculation, including
     * the relevant position vectors and the calculated angle.
     */
    struct DihedralResult
    {
        Pos3D        dPosition12;
        Pos3D        dPosition23;
        Pos3D        dPosition43;
        PosSquared3D crossPosition123;
        PosSquared3D crossPosition432;
        Angle        phi;
    };

    /**
     * @class DihedralCV
     *
     * @brief collective variable: dihedral (torsion) angle between four
     * atoms
     *
     * @details follows PQ's existing DihedralForceField convention exactly:
     * atom2 and atom3 are the two central atoms defining the rotation
     * axis; atom1 and atom4 are the outer atoms. phi is in (-pi, pi], with
     * the same sign convention as DihedralForceField, so CV values are
     * directly comparable to any existing dihedral force field output for
     * the same four atoms
     */
    class DihedralCV : public AtomicCV<Angle, DihedralResult>
    {
       public:
        static constexpr std::size_t nAtoms = 4;

        using AtomicCV<Angle, DihedralResult>::AtomicCV;

        [[nodiscard]]
        Angle calculate(
            const molsys::SimulationBox &simulationBox
        ) const override;

        [[nodiscard]]
        Angle difference(
            const Angle &dihedralA,
            const Angle &dihedralB
        ) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        DihedralResult _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void _addForces(
            const molsys::SimulationBox &simulationBox,
            const AngleForce            &dEdCV
        ) const override;
    };

}   // namespace cv

#endif   // CVS__CV__DIHEDRAL_CV_HPP
