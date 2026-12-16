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

#ifndef POTENTIAL__NON_COULOMB__FORCE_FIELD_NON_COULOMB_HPP
#define POTENTIAL__NON_COULOMB__FORCE_FIELD_NON_COULOMB_HPP

#include <optional>
#include <unordered_map>
#include <vector>

#include "nonCoulombPotential.hpp"
#include "strongTypes.hpp"

class TestNonCoulombPotentialFF;   // forward declaration

namespace benchSetup
{
    struct BenchNonCoulombFFPot;   // forward declaration
}   // namespace benchSetup

namespace pot
{
    class ForceFieldNonCoulomb : public NonCoulombPotential
    {
       private:
        std::vector<std::shared_ptr<NonCoulombPair>> _nonCoulPairsVec;

        struct matrix;
        std::unique_ptr<matrix> _nonCoulPairsMatPtr;

       public:
        ForceFieldNonCoulomb();
        ~ForceFieldNonCoulomb() override;

        ForceFieldNonCoulomb(const ForceFieldNonCoulomb &);
        ForceFieldNonCoulomb &operator=(const ForceFieldNonCoulomb &);
        ForceFieldNonCoulomb(ForceFieldNonCoulomb &&) noexcept;
        ForceFieldNonCoulomb &operator=(ForceFieldNonCoulomb &&) noexcept;

        void setupNonCoulombicCutoffs();
        void determineInternalGlobalVdwTypes(
            const std::unordered_map<ExtVdwType, VdwType> &
        );
        void fillDiagOfNonCoulPairsMatrix(
            std::vector<std::shared_ptr<NonCoulombPair>> &
        );
        void        fillOffDiagOfNonCoulPairsMatrix();
        static void sortNonCoulombicsPairs(
            std::vector<std::shared_ptr<NonCoulombPair>> &diagonalElements
        );
        void setOffDiagonalElement(VdwType atomType1, VdwType atomType2);

        [[nodiscard]]
        std::vector<std::shared_ptr<
            NonCoulombPair>> getSelfInteractionNonCoulPairs() const;

        [[nodiscard]]
        std::
            optional<std::shared_ptr<NonCoulombPair>> findNonCoulPairByInternalTypes(
                VdwType intType1,
                VdwType intType2
            ) const;

        void addNonCoulombicPair(const std::shared_ptr<NonCoulombPair> &pair);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]]
        std::shared_ptr<NonCoulombPair> getNonCoulPair(
            const std::tuple<MolType, MolType, AtomType, AtomType>
                & /*indices*/,
            const std::pair<VdwType, VdwType> &vdwTypes
        ) const override;

        [[nodiscard]]
        std::vector<std::shared_ptr<NonCoulombPair>> &getNonCoulombPairsVector(
        );

        friend class ::TestNonCoulombPotentialFF;
        friend struct benchSetup::BenchNonCoulombFFPot;

        /***************************
         * standard setter methods *
         ***************************/

        void setNonCoulombPairsVector(
            const std::vector<std::shared_ptr<NonCoulombPair>> &vec
        );
    };

}   // namespace pot

#endif   // POTENTIAL__NON_COULOMB__FORCE_FIELD_NON_COULOMB_HPP
