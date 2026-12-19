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

#ifndef TESTS__INCLUDE__POTENTIAL__NON_COULOMB__TEST_FORCE_FIELD_NON_COULOMB_HPP
#define TESTS__INCLUDE__POTENTIAL__NON_COULOMB__TEST_FORCE_FIELD_NON_COULOMB_HPP

#include <gtest/gtest.h>

#include <memory>

#include "coulombShiftedPotential.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "forceFieldNonCoulombImpl.hpp"
#include "lennardJonesPair.hpp"
#include "matrix.hpp"
#include "settings.hpp"

class TestNonCoulombPotentialFF : public ::testing::Test
{
   protected:
    std::unique_ptr<pot::ForceFieldNonCoulomb>    _nonCoulombPotential;
    std::unique_ptr<pot::CoulombShiftedPotential> _coulombPotential;
    Settings                                      _settings;

    void SetUp() override;

    [[nodiscard]]
    linalg::Matrix<
        std::shared_ptr<pot::NonCoulombPair>> _getNonCoulombPairsMatrix() const;

    [[nodiscard]]
    static linalg::
        Matrix<std::shared_ptr<pot::NonCoulombPair>> _getNonCoulombPairsMatrix(
            const pot::ForceFieldNonCoulomb &potential
        );

    void _setNonCoulombPairsMatrix(
        const linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>> &matrix
    );

    static void _setNonCoulombPairsMatrix(
        pot::ForceFieldNonCoulomb                                  &potential,
        const linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>> &matrix
    );

    void _setNonCoulombPairsMatrix(
        size_t                       row,
        size_t                       col,
        const pot::LennardJonesPair &pair
    );

    static void _setNonCoulombPairsMatrix(
        pot::ForceFieldNonCoulomb   &potential,
        size_t                       row,
        size_t                       col,
        const pot::LennardJonesPair &pair
    );
};

inline void TestNonCoulombPotentialFF::SetUp()
{
    _coulombPotential = std::make_unique<pot::CoulombShiftedPotential>(
        _settings.potentialSettings
    );
    _nonCoulombPotential = std::make_unique<pot::ForceFieldNonCoulomb>();
}

inline linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>> TestNonCoulombPotentialFF::
    _getNonCoulombPairsMatrix() const
{
    return _getNonCoulombPairsMatrix(*_nonCoulombPotential);
}

inline linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>> TestNonCoulombPotentialFF::
    _getNonCoulombPairsMatrix(const pot::ForceFieldNonCoulomb &potential)
{
    return potential._nonCoulPairsMatPtr->matrix;
}

inline void TestNonCoulombPotentialFF::_setNonCoulombPairsMatrix(
    const linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>> &matrix
)
{
    _setNonCoulombPairsMatrix(*_nonCoulombPotential, matrix);
}

inline void TestNonCoulombPotentialFF::_setNonCoulombPairsMatrix(
    pot::ForceFieldNonCoulomb                                  &potential,
    const linalg::Matrix<std::shared_ptr<pot::NonCoulombPair>> &matrix
)
{
    potential._nonCoulPairsMatPtr->matrix = matrix;
}

inline void TestNonCoulombPotentialFF::_setNonCoulombPairsMatrix(
    size_t                       row,
    size_t                       col,
    const pot::LennardJonesPair &pair
)
{
    _setNonCoulombPairsMatrix(*_nonCoulombPotential, row, col, pair);
}

inline void TestNonCoulombPotentialFF::_setNonCoulombPairsMatrix(
    pot::ForceFieldNonCoulomb   &potential,
    size_t                       row,
    size_t                       col,
    const pot::LennardJonesPair &pair
)
{
    potential._nonCoulPairsMatPtr->matrix(row, col) =
        std::make_shared<pot::LennardJonesPair>(pair);
}

#endif   // TESTS__INCLUDE__POTENTIAL__NON_COULOMB__TEST_FORCE_FIELD_NON_COULOMB_HPP
