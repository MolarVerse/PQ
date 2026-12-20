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

#include "mShake.hpp"

#include <format>

#include "distanceKernels.hpp"
#include "mShakeReference.hpp"
#include "mathUtilities.hpp"
#include "matrix.hpp"
#include "simulationBox.hpp"
#include "stlVector.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "vector3d.hpp"

namespace constraints
{
    namespace
    {
        /**
         * @brief calculate M - Shake matrix element
         *
         */
        [[nodiscard]]
        PosSquaredInvMass calcMatrixElement(
            const std::tuple<size_t, size_t, size_t, size_t> &indices,
            const std::pair<Mass, Mass>                      &masses,
            const std::pair<Pos3D, Pos3D>                    &pos
        )
        {
            const auto elem_i = std::get<0>(indices);
            const auto elem_j = std::get<1>(indices);
            const auto elem_k = std::get<2>(indices);
            const auto elem_l = std::get<3>(indices);

            // Cast to double: kroneckerDelta returns size_t, so subtractions
            // like (ik - il) underflow to SIZE_T_MAX when the first operand is
            // 0.
            const auto kronecker_ik =
                static_cast<double>(utilities::kroneckerDelta(elem_i, elem_k));
            const auto kronecker_il =
                static_cast<double>(utilities::kroneckerDelta(elem_i, elem_l));
            const auto kronecker_jk =
                static_cast<double>(utilities::kroneckerDelta(elem_j, elem_k));
            const auto kronecker_jl =
                static_cast<double>(utilities::kroneckerDelta(elem_j, elem_l));

            const auto mass_i = masses.first;
            const auto mass_j = masses.second;

            const auto &pos_ij = pos.first;
            const auto &pos_kl = pos.second;

            auto mShakeElement  = (kronecker_ik - kronecker_il) / mass_i;
            mShakeElement      += (kronecker_jl - kronecker_jk) / mass_j;
            return mShakeElement * dot(pos_ij, pos_kl);
        }
    }   // namespace

    /**
     * @brief struct to hold the mShake matrices and their inverses
     *
     */
    struct MShake::MShakeMatrices
    {
        std::vector<linalg::Matrix<PosSquaredInvMass>> mShakeMatrices;
        std::vector<linalg::Matrix<MassInvPosSquared>> mShakeInvMatrices;
    };

    /**
     * @brief constructor
     *
     **/
    MShake::MShake() : _mShakeMatrices(std::make_unique<MShakeMatrices>()) {}

    MShake::~MShake() = default;

    /**
     * @brief init M - Shake
     *
     **/
    void MShake::initMShake() { initMShakeReferences(); }

    /**
     * @brief init M - Shake references
     *
     **/
    void MShake::initMShakeReferences()
    {
        for (auto &mShakeReference : _mShakeReferences)
        {
            auto &atoms = mShakeReference.getAtoms();

            /************************************
             * initialize the mass of all atoms *
             ************************************/
            for (auto &atom : atoms) atom.initMass();

            const auto nAtoms = mShakeReference.getNumberOfAtoms();
            const auto nBonds = nAtoms * (nAtoms - 1) / 2;

            std::vector<DistanceSquared>      rSquaredRefs;
            linalg::Matrix<PosSquaredInvMass> mShakeMatrix(nBonds, nBonds);

            size_t bond_ij = 0;

            for (size_t i = 0; i < nAtoms - 1; ++i)
            {
                const auto mass_i = atoms[i].get_mass();

                for (size_t j = i + 1; j < nAtoms; ++j)
                {
                    const auto mass_j = atoms[j].get_mass();
                    const auto pos_i  = atoms[i].get_position();
                    const auto pos_j  = atoms[j].get_position();

                    const auto [dxyz_ij, r2_ij] =
                        kernel::distVecAndDist2(pos_i, pos_j);

                    rSquaredRefs.push_back(r2_ij);

                    size_t bond_kl = 0;
                    for (size_t k = 0; k < nAtoms - 1; ++k)
                    {
                        for (size_t l = k + 1; l < nAtoms; ++l)
                        {
                            const auto pos_k = atoms[k].get_position();
                            const auto pos_l = atoms[l].get_position();

                            const auto dxyz_kl = kernel::distVec(pos_k, pos_l);

                            const auto mShakeElement = calcMatrixElement(
                                {i, j, k, l},
                                {mass_i, mass_j},
                                {dxyz_ij, dxyz_kl}
                            );

                            mShakeMatrix(bond_ij, bond_kl) = mShakeElement;

                            ++bond_kl;
                        }
                    }

                    ++bond_ij;
                }
            }

            /*********************
             * invert the matrix *
             *********************/
            const auto invMatrix = mShakeMatrix.inverse();

            /*******************************************************
             * add the calculated values to the respective vectors *
             * each molecule type has its own set of references    *
             * therefore, in the end each reference vector has a   *
             * size equal to the number of m-shake molecule types  *
             *******************************************************/
            _mShakeRSquaredRefs.push_back(rSquaredRefs);
            _mShakeMatrices->mShakeMatrices.push_back(mShakeMatrix);
            _mShakeMatrices->mShakeInvMatrices.push_back(invMatrix);
        }
    }

    /**
     * @brief applies the mShake algorithm to all bond constraints
     *
     * @param simulationBox the simulation box containing the molecules
     * @param maxIter the maximum number of iterations for the mShake algorithm
     * @param tolerance the convergence tolerance for the mShake algorithm
     * @param timeStep the integration time step used for velocity updates
     *
     */
    void MShake::applyMShake(
        molsys::SimulationBox &simulationBox,
        size_t                 maxIter,
        double                 tolerance,
        const Time            &timeStep
    )
    {
        const auto timeStepValue = timeStep;
        const auto timeFactor    = 4.0 * timeStepValue * timeStepValue;
        const auto shakeFactor   = 2.0 * timeStepValue * timeStepValue;

        for (auto molecule : simulationBox.getMolViews())
        {
            const auto moltype = molecule.get_molInfo()->get_moltype();

            if (!isMShakeType(moltype))
                continue;

            const auto mShakeIndex  = findMShakeReferenceIndex(moltype);
            const auto mShakeR2Refs = _mShakeRSquaredRefs[mShakeIndex];
            const auto nAtoms = molecule.get_molInfo()->getNumberOfAtoms();
            const auto nBonds =
                _mShakeMatrices->mShakeInvMatrices[mShakeIndex].rows();

            std::vector<Pos3D>                bondsUnconstrained(nBonds);
            std::vector<Pos3D>                bondsPrevious(nBonds);
            std::vector<VelSquared>           shakeVector(nBonds);
            linalg::Matrix<PosSquaredInvMass> mShakeMatrix(nBonds, nBonds);

            std::vector<Pos3D> posUnconstrained;

            /******************************************************
             * initialize the unconstrained positions of all atoms *
             *******************************************************/

            for (const auto &atom : molecule.get_atoms())
                posUnconstrained.push_back(atom.get_position());

            /****************************************
             * initialize pre while loop iterations *
             ****************************************/

            size_t index_ij = 0;

            for (size_t i = 0; i < nAtoms - 1; ++i)
            {
                const auto &atom_i = molecule.get_atoms(MolecularAtomIndex(i));

                for (size_t j = i + 1; j < nAtoms; ++j)
                {
                    const auto &atom_j =
                        molecule.get_atoms(MolecularAtomIndex(j));

                    /*************************************************
                     * determine bond vector of integrated positions *
                     *************************************************/

                    const auto pos_i = atom_i.get_position();
                    const auto pos_j = atom_j.get_position();

                    const auto [dxyz, rSquared] =
                        kernel::distVecAndDist2(pos_i, pos_j, simulationBox);

                    bondsUnconstrained[index_ij] = dxyz;

                    /**************************************************
                     * shake vector from the deviation of the length  *
                     * of the bond vector from the reference value.   *
                     * Divide by the time factor to get a measurement *
                     * of a force.                                    *
                     **************************************************/

                    const auto r2Ref = mShakeR2Refs[index_ij];

                    const auto r2Deviation = rSquared - r2Ref;

                    shakeVector[index_ij] = r2Deviation / timeFactor;

                    /*****************************************************
                     * determine bond vector of not integrated positions *
                     *****************************************************/

                    const auto posOld_i = atom_i.get_positionOld();
                    const auto posOld_j = atom_j.get_positionOld();

                    const auto dxyz_prev =
                        kernel::distVec(posOld_i, posOld_j, simulationBox);

                    bondsPrevious[index_ij] = dxyz_prev;

                    ++index_ij;
                }
            }

            size_t iteration = 0;

            while (true)
            {
                auto converged = true;
                index_ij       = 0;

                ++iteration;

                /*****************************************
                 * fill (nBonds x nBonds) m-Shake matrix *
                 *****************************************/

                for (size_t i = 0; i < nAtoms - 1; ++i)
                {
                    const auto &atom_i =
                        molecule.get_atoms(MolecularAtomIndex(i));
                    const auto mass_i = atom_i.get_mass();

                    for (size_t j = i + 1; j < nAtoms; ++j)
                    {
                        const auto &atom_j =
                            molecule.get_atoms(MolecularAtomIndex(j));
                        const auto mass_j   = atom_j.get_mass();
                        size_t     index_kl = 0;

                        for (size_t k = 0; k < nAtoms - 1; ++k)
                        {
                            for (size_t l = k + 1; l < nAtoms; ++l)
                            {
                                const auto mShakeElement = calcMatrixElement(
                                    {i, j, k, l},
                                    {mass_i, mass_j},
                                    {bondsUnconstrained[index_ij],
                                     bondsUnconstrained[index_kl]}
                                );

                                mShakeMatrix(index_ij, index_kl) =
                                    mShakeElement;

                                ++index_kl;
                            }
                        }

                        ++index_ij;
                    }
                }

                /*********************************************************
                 * solve the linear system of equations                  *
                 *        b = A * x                                      *
                 * where b is the shakeVector, A is the mShakeMatrix and *
                 * x is the solutionVector                               *
                 *********************************************************/

                const auto solutionVector = mShakeMatrix.solve(shakeVector);

                index_ij = 0;

                /********************************************
                 * adjust velocities and positions of atoms *
                 ********************************************/

                for (size_t i = 0; i < nAtoms - 1; ++i)
                {
                    auto &atom_i = molecule.get_atoms(MolecularAtomIndex(i));
                    const auto mass_i = atom_i.get_mass();

                    for (size_t j = i + 1; j < nAtoms; ++j)
                    {
                        auto &atom_j =
                            molecule.get_atoms(MolecularAtomIndex(j));
                        const auto mass_j = atom_j.get_mass();

                        const auto &bondPrev = bondsPrevious[index_ij];
                        const auto &solution = solutionVector[index_ij];

                        auto posAdjustment = solution * bondPrev * shakeFactor;

                        posUnconstrained[i] -= posAdjustment / mass_i;
                        posUnconstrained[j] += posAdjustment / mass_j;

                        atom_i.add_velocity(
                            -posAdjustment / (mass_i * timeStep)
                        );
                        atom_j.add_velocity(
                            posAdjustment / (mass_j * timeStep)
                        );

                        ++index_ij;
                    }
                }

                index_ij = 0;

                for (size_t i = 0; i < nAtoms - 1; ++i)
                {
                    for (size_t j = i + 1; j < nAtoms; ++j)
                    {
                        /*************************************************
                         * determine bond vector of integrated positions *
                         *************************************************/

                        const auto [dxyz, rSquared] = kernel::distVecAndDist2(
                            posUnconstrained[i],
                            posUnconstrained[j],
                            simulationBox
                        );

                        bondsUnconstrained[index_ij] = dxyz;

                        /**************************************************
                         * shake vector from the deviation of the length  *
                         * of the bond vector from the reference value.   *
                         * Divide by the time factor to get a measurement *
                         * of a force.                                    *
                         **************************************************/

                        const auto r2Ref       = mShakeR2Refs[index_ij];
                        const auto r2Deviation = rSquared - r2Ref;
                        shakeVector[index_ij]  = r2Deviation / timeFactor;

                        /******************************************************
                         * check if the deviation of the bond length from the *
                         * reference value is larger than the tolerance value *
                         ******************************************************/

                        if (mstd::fabs(r2Deviation) / (2.0 * r2Ref) > tolerance)
                            converged = false;

                        ++index_ij;
                    }
                }

                if (converged)
                    break;

                if (iteration >= maxIter)
                {
                    throw exc::MShakeException(
                        std::format(
                            "M-Shake did not converge within {} iterations for "
                            "molecule type {}",
                            maxIter,
                            moltype.toString()
                        )
                    );
                }
            }

            for (size_t i = 0; i < nAtoms; ++i)
                molecule.get_atoms(MolecularAtomIndex(i))
                    .set_position(posUnconstrained[i]);

            molecule.get_molInfo()->calculateCenterOfMass(
                *simulationBox.get_box()
            );
        }
    }

    /**
     * @brief apply M - Rattle to correct velocities
     *
     * @param simulationBox
     *
     */
    void MShake::applyMRattle(molsys::SimulationBox &simulationBox)
    {
        for (auto molecule : simulationBox.getMolViews())
        {
            const auto moltype = molecule.get_molInfo()->get_moltype();

            if (!isMShakeType(moltype))
                continue;

            const auto mShakeIndex  = findMShakeReferenceIndex(moltype);
            const auto mShakeR2Refs = _mShakeRSquaredRefs[mShakeIndex];
            auto       mShakeInvMatrix =
                _mShakeMatrices->mShakeInvMatrices[mShakeIndex];
            const auto nAtoms = molecule.get_molInfo()->getNumberOfAtoms();
            const auto nBonds = mShakeInvMatrix.rows();

            std::vector<PosVel3D> rattleVector(nBonds);
            std::vector<Pos3D>    bonds(nBonds);

            size_t index_ij = 0;
            for (size_t i = 0; i < nAtoms - 1; ++i)
            {
                const auto &atom_i = molecule.get_atoms(MolecularAtomIndex(i));
                for (size_t j = i + 1; j < nAtoms; ++j)
                {
                    const auto &atom_j =
                        molecule.get_atoms(MolecularAtomIndex(j));
                    const auto dxyz = kernel::distVec(
                        atom_i.get_position(),
                        atom_j.get_position(),
                        simulationBox
                    );

                    const auto &v_i     = atom_i.get_velocity();
                    const auto &v_j     = atom_j.get_velocity();
                    const auto  delta_v = v_i - v_j;

                    bonds[index_ij]        = dxyz;
                    rattleVector[index_ij] = dot(dxyz, delta_v);

                    ++index_ij;
                }
            }

            index_ij = 0;
            for (size_t i = 0; i < nAtoms - 1; ++i)
            {
                auto      &atom_i = molecule.get_atoms(MolecularAtomIndex(i));
                const auto mass_i = atom_i.get_mass();

                for (size_t j = i + 1; j < nAtoms; ++j)
                {
                    auto &atom_j = molecule.get_atoms(MolecularAtomIndex(j));
                    const auto mass_j = atom_j.get_mass();

                    auto velConstraint =
                        -stl::dot(mShakeInvMatrix(index_ij), rattleVector);

                    const auto velAdjustment = velConstraint * bonds[index_ij];

                    atom_i.add_velocity(velAdjustment / mass_i);
                    atom_j.add_velocity(-velAdjustment / mass_j);

                    ++index_ij;
                }
            }
        }
    }

    /**
     * @brief check if molecule type is M - Shake type
     *
     * @param moltype
     *
     * @return bool
     */
    bool MShake::isMShakeType(MolType moltype) const
    {
        bool isMShake = false;

        for (const auto &mShakeReference : _mShakeReferences)
        {
            const auto &moleculeType = mShakeReference.getMoleculeType();

            if (moleculeType.get_moltype() == moltype)
            {
                isMShake = true;
                break;
            }
        }

        return isMShake;
    }

    /**
     * @brief find M - Shake reference by molecule type
     *
     * @param moltype
     *
     * @return bool
     *
     * @throw exc::MShakeException if no M - Shake reference is
     * found
     */
    const MShakeReference &MShake::findMShakeRef(MolType moltype) const
    {
        for (const auto &mShakeReference : _mShakeReferences)
        {
            const auto &moleculeType = mShakeReference.getMoleculeType();

            if (moleculeType.get_moltype() == moltype)
                return mShakeReference;
        }

        throw exc::MShakeException(
            std::format(
                "No M-Shake reference found for molecule type {}",
                moltype.toString()
            )
        );
    }

    /**
     * @brief find M - Shake reference index by molecule type
     *
     * @param moltype
     *
     * @return size_t
     *
     * @throw exc::MShakeException if no M - Shake reference is
     * found
     */
    size_t MShake::findMShakeReferenceIndex(MolType moltype) const
    {
        size_t index = 0;

        for (const auto &mShakeReference : _mShakeReferences)
        {
            const auto &moleculeType = mShakeReference.getMoleculeType();

            if (moleculeType.get_moltype() == moltype)
                return index;

            ++index;
        }

        throw exc::MShakeException(
            std::format(
                "No M-Shake reference found for molecule type {}",
                moltype.toString()
            )
        );
    }

    /**
     * @brief add M - Shake reference
     *
     **/
    void MShake::addMShakeReference(const MShakeReference &mShakeReference)
    {
        _mShakeReferences.push_back(mShakeReference);
    }

    /**
     * @brief get M - Shake references
     *
     * @return const std::vector<MShakeReference>&
     **/
    const std::vector<MShakeReference> &MShake::getMShakeReferences() const
    {
        return _mShakeReferences;
    }

    /**
     * @brief calculate number of M - Shake molecules
     *
     * @param simulationBox Simulation box containing the molecules
     *
     * @return size_t Number of M-Shake molecules
     */
    size_t MShake::calcNumberOfMShakeMolecules(
        molsys::SimulationBox &simulationBox
    ) const
    {
        size_t nMShakeMolecules = 0;

        for (const auto &molecule : simulationBox.getMolViews())
        {
            const auto moltype = molecule.get_molInfo()->get_moltype();

            if (isMShakeType(moltype))
                ++nMShakeMolecules;
        }

        return nMShakeMolecules;
    }

    /**
     * @brief calculate number of bond constraints for M-Shake molecules
     *
     * @param simulationBox Simulation box containing the molecules
     *
     * @return size_t Number of bond constraints for M-Shake molecules
     */
    size_t MShake::calcNumberOfBondConstraints(
        molsys::SimulationBox &simulationBox
    ) const
    {
        size_t nBondConstraints = 0;

        for (const auto &molecule : simulationBox.getMolViews())
        {
            const auto moltype = molecule.get_molInfo()->get_moltype();

            if (isMShakeType(moltype))
            {
                const auto mShakeIndex = findMShakeReferenceIndex(moltype);
                nBondConstraints += _mShakeRSquaredRefs[mShakeIndex].size();
            }
        }

        return nBondConstraints;
    }

}   // namespace constraints
