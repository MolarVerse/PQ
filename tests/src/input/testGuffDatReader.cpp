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

#include "testGuffDatReader.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "buckinghamPair.hpp"
#include "defaults.hpp"
#include "engine.hpp"
#include "enums/potential.hpp"
#include "exceptions.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "gmock/gmock.h"
#include "guffDatReader.hpp"
#include "guffPair.hpp"
#include "lennardJonesPair.hpp"
#include "morsePair.hpp"
#include "potentialSettings.hpp"
#include "strongTypes.hpp"
#include "testNonCoulombPairUtils.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief tests parseLine function of input::guffdat::GuffDatReader
 *
 * @details expects throw if mol types are not found
 *
 */
TEST_F(TestGuffDatReader, parseLineErrorMoltypeNotFound)
{
    auto line = std::vector<std::string>{"3", "1", "1"};
    EXPECT_THROW_MSG(
        _parseLine(line),
        exc::GuffDatException,
        "Invalid molecule type in line 1"
    );

    line = std::vector<std::string>{"1", "1", "3"};
    EXPECT_THROW_MSG(
        _parseLine(line),
        exc::GuffDatException,
        "Invalid molecule type in line 1"
    );
}

/**
 * @brief tests parseLine function of input::guffdat::GuffDatReader
 *
 * @details expects throw if atom types are not found
 *
 */
TEST_F(TestGuffDatReader, parseLineErrorAtomTypeNotFound)
{
    auto line = std::vector<std::string>{"1", "0", "2", "3"};
    EXPECT_THROW_MSG(
        _parseLine(line),
        exc::GuffDatException,
        "Invalid atom type in line 1"
    );

    line = std::vector<std::string>{"1", "1", "2", "1"};
    EXPECT_THROW_MSG(
        _parseLine(line),
        exc::GuffDatException,
        "Invalid atom type in line 1"
    );
}

/**
 * @brief tests setupGuffMaps function of input::guffdat::GuffDatReader
 *
 */
TEST_F(TestGuffDatReader, setupGuffMaps)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    EXPECT_NO_THROW(
        _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential)
    );

    const auto &nonCoulombPairs = potential.getNonCoulombPairs();

    EXPECT_EQ(nonCoulombPairs.size(), 2);
    EXPECT_EQ(nonCoulombPairs[0].size(), 2);
    EXPECT_EQ(nonCoulombPairs[0].size(), 2);
    EXPECT_EQ(nonCoulombPairs[0][0].size(), 2);
    EXPECT_EQ(nonCoulombPairs[0][1].size(), 2);
    EXPECT_EQ(nonCoulombPairs[1][0].size(), 1);
    EXPECT_EQ(nonCoulombPairs[1][1].size(), 1);
    EXPECT_EQ(nonCoulombPairs[0][0][0].size(), 2);
    EXPECT_EQ(nonCoulombPairs[0][0][1].size(), 2);
    EXPECT_EQ(nonCoulombPairs[0][1][0].size(), 1);
    EXPECT_EQ(nonCoulombPairs[0][1][1].size(), 1);
    EXPECT_EQ(nonCoulombPairs[1][0][0].size(), 2);
    EXPECT_EQ(nonCoulombPairs[1][1][0].size(), 1);

    const auto &coulombCoefficients =
        _guffDatReader->getGuffCoulombCoefficients();

    EXPECT_EQ(coulombCoefficients.size(), 2);
    EXPECT_EQ(coulombCoefficients[0].size(), 2);
    EXPECT_EQ(coulombCoefficients[1].size(), 2);
    EXPECT_EQ(coulombCoefficients[0][0].size(), 2);
    EXPECT_EQ(coulombCoefficients[0][1].size(), 2);
    EXPECT_EQ(coulombCoefficients[1][0].size(), 1);
    EXPECT_EQ(coulombCoefficients[1][1].size(), 1);
    EXPECT_EQ(coulombCoefficients[0][0][0].size(), 2);
    EXPECT_EQ(coulombCoefficients[0][0][1].size(), 2);
    EXPECT_EQ(coulombCoefficients[0][1][0].size(), 1);
    EXPECT_EQ(coulombCoefficients[0][1][1].size(), 1);
    EXPECT_EQ(coulombCoefficients[1][0][0].size(), 2);
    EXPECT_EQ(coulombCoefficients[1][1][0].size(), 1);

    const auto &isGuffPairSet = _guffDatReader->getIsGuffPairSet();

    EXPECT_EQ(isGuffPairSet.size(), 2);
    EXPECT_EQ(isGuffPairSet[0].size(), 2);
    EXPECT_EQ(isGuffPairSet[1].size(), 2);
    EXPECT_EQ(isGuffPairSet[0][0].size(), 2);
    EXPECT_EQ(isGuffPairSet[0][1].size(), 2);
    EXPECT_EQ(isGuffPairSet[1][0].size(), 1);
    EXPECT_EQ(isGuffPairSet[1][1].size(), 1);
    EXPECT_EQ(isGuffPairSet[0][0][0].size(), 2);
    EXPECT_EQ(isGuffPairSet[0][0][1].size(), 2);
    EXPECT_EQ(isGuffPairSet[0][1][0].size(), 1);
    EXPECT_EQ(isGuffPairSet[0][1][1].size(), 1);
    EXPECT_EQ(isGuffPairSet[1][0][0].size(), 2);
    EXPECT_EQ(isGuffPairSet[1][1][0].size(), 1);
}

/**
 * @brief tests parseLine function
 *
 */
TEST_F(TestGuffDatReader, parseLine)
{
    const auto line = std::vector<std::string>{
        "1",   "2",   "2",   "3",   "-1.0", "10.0", "2.0", "2.0", "3.0", "2.0",
        "2.0", "2.0", "2.0", "2.0", "2.0",  "2.0",  "2.0", "2.0", "2.0", "2.0",
        "2.0", "2.0", "2.0", "2.0", "2.0",  "2.0",  "2.0", "2.0"
    };
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);
    _settings.potentialSettings.set_nonCoulombTypeByUser(NonCoulombType::LJ);
    EXPECT_NO_THROW(_parseLine(line));

    EXPECT_EQ(
        _guffDatReader->getGuffCoulombCoefficients()[0][1][1][0],
        10.0 * kcal_per_mol * angstrom
    );
    EXPECT_EQ(
        _guffDatReader->getGuffCoulombCoefficients()[1][0][0][1],
        10.0 * kcal_per_mol * angstrom
    );
    EXPECT_TRUE(_guffDatReader->getIsGuffPairSet()[0][1][1][0]);
    EXPECT_TRUE(_guffDatReader->getIsGuffPairSet()[1][0][0][1]);

    const auto &pair =
        dynamic_cast<pot::LennardJonesPair &>(*potential.getNonCoulPair(
            {MolType{1}, MolType{2}, AtomType{1}, AtomType{0}},
            {VdwType{1}, VdwType{0}}
        ));

    EXPECT_EQ(
        pair,
        pot::LennardJonesPair(
            _settings.potentialSettings.get_coulombRadiusCutoff(),
            LJParams{
                2.0 * kcal_per_mol * angstrom6,
                3.0 * kcal_per_mol * angstrom12
            }
        )
    );
}

TEST_F(TestGuffDatReader, addLennardJonesPair)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    input::guffdat::GuffDatReader::addLennardJonesPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {1.0, 2.0, 3.0},
        10.0 * angstrom,
        potential
    );

    const auto &pair = dynamic_cast<pot::LennardJonesPair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{1}, MolType{2}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{0}}
        ))
    );

    EXPECT_EQ(
        TestLJPairUtils::params(&pair).c6,
        1.0 * kcal_per_mol * angstrom6
    );
    EXPECT_EQ(
        TestLJPairUtils::params(&pair).c12,
        3.0 * kcal_per_mol * angstrom12
    );
    EXPECT_EQ(pair.get_radialCutoff(), 10.0 * angstrom);

    // FIXME: Does not work on macos using EXPECT_EQ
    EXPECT_NEAR(
        pair.get_energyCutoff().numerical_value_in(kcal_per_mol),
        (1.0 / ::pow(10.0, 6)) + (3.0 / ::pow(10.0, 12)),
        1e-5
    );
    EXPECT_EQ(
        pair.get_forceCutoff().numerical_value_in(kcal_per_mol / angstrom),
        (6.0 / ::pow(10.0, 7)) + (12.0 * 3.0 / ::pow(10.0, 13))
    );

    const auto &pair2 = dynamic_cast<pot::LennardJonesPair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{1}}
        ))
    );

    EXPECT_EQ(pair, pair2);
}

TEST_F(TestGuffDatReader, addBuckinghamPair)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    input::guffdat::GuffDatReader::addBuckinghamPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {1.0, 2.0, 3.0},
        10.0 * angstrom,
        potential
    );

    const auto &pair = dynamic_cast<pot::BuckinghamPair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{1}, MolType{2}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{0}}
        ))
    );

    EXPECT_EQ(
        TestBuckinghamPairUtils::params(&pair).scaling,
        1.0 * kcal_per_mol
    );
    EXPECT_EQ(TestBuckinghamPairUtils::params(&pair).dRho, 2.0 / angstrom);
    EXPECT_EQ(
        TestBuckinghamPairUtils::params(&pair).c6,
        3.0 * kcal_per_mol * angstrom6
    );
    EXPECT_EQ(pair.get_radialCutoff(), 10.0 * angstrom);
    EXPECT_EQ(
        pair.get_energyCutoff().numerical_value_in(kcal_per_mol),
        (1.0 * ::exp(10.0 * 2.0)) + (3.0 / ::pow(10.0, 6))
    );
    EXPECT_EQ(
        pair.get_forceCutoff().numerical_value_in(kcal_per_mol / angstrom),
        (-2.0 * ::exp(10.0 * 2.0)) + (6.0 * 3.0 / ::pow(10.0, 7))
    );

    const auto &pair2 = dynamic_cast<pot::BuckinghamPair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{1}}
        ))
    );

    EXPECT_EQ(pair, pair2);
}

TEST_F(TestGuffDatReader, addMorsePair)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    input::guffdat::GuffDatReader::addMorsePair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {1.0, 2.0, 3.0},
        10.0 * angstrom,
        potential
    );

    const auto &pair = dynamic_cast<pot::MorsePair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{1}, MolType{2}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{0}}
        ))
    );

    const auto &params = TestMorsePairUtils::params(&pair);

    EXPECT_EQ(params.dissociationEnergy, 1.0 * kcal_per_mol);
    EXPECT_EQ(params.wellWidth, 2.0 / angstrom);
    EXPECT_EQ(params.equilibriumDistance, 3.0 * angstrom);
    EXPECT_EQ(pair.get_radialCutoff(), 10.0 * angstrom);
    EXPECT_EQ(
        pair.get_energyCutoff().numerical_value_in(kcal_per_mol),
        1.0 * ::pow((1.0 - ::exp(-2.0 * (10.0 - 3.0))), 2)
    );
    EXPECT_EQ(
        pair.get_forceCutoff().numerical_value_in(kcal_per_mol / angstrom),
        -2.0 * (1.0 - ::exp(-2.0 * (10.0 - 3.0))) * ::exp(-2.0 * (10.0 - 3.0)) *
            2.0
    );

    const auto &pair2 = dynamic_cast<pot::MorsePair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{1}}
        ))
    );

    EXPECT_EQ(pair, pair2);
}

TEST_F(TestGuffDatReader, addGuffPair)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    input::guffdat::GuffDatReader::addGuffPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2},
        10.0 * angstrom,
        potential
    );

    const auto &pair = dynamic_cast<pot::GuffPair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{1}, MolType{2}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{0}}
        ))
    );

    EXPECT_THAT(
        TestGuffPairUtils::coeffs(&pair),
        testing::ElementsAre(
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2
        )
    );
    EXPECT_EQ(pair.get_radialCutoff(), 10.0 * angstrom);
    EXPECT_EQ(pair.get_energyCutoff(), 3.0121946291700612e+35 * kcal_per_mol);
    EXPECT_EQ(
        pair.get_forceCutoff(),
        -5.4219503325061099e+36 * kcal_per_mol / angstrom
    );

    const auto &pair2 = dynamic_cast<pot::GuffPair &>(
        *(_engine->getPotential()->getNonCoulombPotential().getNonCoulPair(
            {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
            {VdwType{0}, VdwType{1}}
        ))
    );

    EXPECT_THAT(
        TestGuffPairUtils::coeffs(&pair2),
        testing::ElementsAre(
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            2
        )
    );
    EXPECT_EQ(pair2.get_radialCutoff(), 10.0 * angstrom);
    EXPECT_EQ(pair2.get_energyCutoff(), 3.0121946291700612e+35 * kcal_per_mol);
    EXPECT_EQ(
        pair2.get_forceCutoff(),
        -5.4219503325061099e+36 * kcal_per_mol / angstrom
    );
}

TEST_F(TestGuffDatReader, addNonCoulombPair)
{
    const auto &guffCoefficients =
        std::array<double, defaults::NUM_GUFF_COEFFICIENTS>{
            1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 2
        };
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    _settings.potentialSettings.set_nonCoulombTypeByUser(NonCoulombType::LJ);
    input::guffdat::GuffDatReader::addNonCoulombPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {guffCoefficients.begin(), guffCoefficients.end()},
        10.0 * angstrom,
        potential,
        _settings.potentialSettings.get_nonCoulombType()
    );

    EXPECT_NO_THROW(
        [[maybe_unused]] const auto &dummy =
            dynamic_cast<pot::LennardJonesPair &>(
                *(_engine->getPotential()
                      ->getNonCoulombPotential()
                      .getNonCoulPair(
                          {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
                          {VdwType{0}, VdwType{1}}
                      )
                      .get())
            )
    );

    _settings.potentialSettings.set_nonCoulombTypeByUser(
        NonCoulombType::BUCKINGHAM
    );
    input::guffdat::GuffDatReader::addNonCoulombPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {guffCoefficients.begin(), guffCoefficients.end()},
        10.0 * angstrom,
        potential,
        _settings.potentialSettings.get_nonCoulombType()
    );

    EXPECT_NO_THROW(
        [[maybe_unused]] const auto &dummy =
            dynamic_cast<pot::BuckinghamPair &>(
                *(_engine->getPotential()
                      ->getNonCoulombPotential()
                      .getNonCoulPair(
                          {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
                          {VdwType{0}, VdwType{1}}
                      )
                      .get())
            )
    );

    _settings.potentialSettings.set_nonCoulombTypeByUser(NonCoulombType::MORSE);
    input::guffdat::GuffDatReader::addNonCoulombPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {guffCoefficients.begin(), guffCoefficients.end()},
        10.0 * angstrom,
        potential,
        _settings.potentialSettings.get_nonCoulombType()
    );

    EXPECT_NO_THROW(
        [[maybe_unused]] const auto &dummy = dynamic_cast<pot::MorsePair &>(
            *(_engine->getPotential()
                  ->getNonCoulombPotential()
                  .getNonCoulPair(
                      {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
                      {VdwType{0}, VdwType{1}}
                  )
                  .get())
        )
    );

    _settings.potentialSettings.set_nonCoulombTypeByUser(NonCoulombType::GUFF);
    input::guffdat::GuffDatReader::addNonCoulombPair(
        MolType{1},
        MolType{2},
        AtomType{0},
        AtomType{0},
        {guffCoefficients.begin(), guffCoefficients.end()},
        10.0 * angstrom,
        potential,
        _settings.potentialSettings.get_nonCoulombType()
    );

    EXPECT_NO_THROW(
        [[maybe_unused]] const auto &dummy = dynamic_cast<pot::GuffPair &>(
            *(_engine->getPotential()
                  ->getNonCoulombPotential()
                  .getNonCoulPair(
                      {MolType{2}, MolType{1}, AtomType{0}, AtomType{0}},
                      {VdwType{1}, VdwType{2}}
                  )
                  .get())
        )
    );

    _settings.potentialSettings.set_nonCoulombTypeByUser(
        NonCoulombType::LJ_9_12
    );

    EXPECT_THROW_MSG(
        input::guffdat::GuffDatReader::addNonCoulombPair(
            MolType{1},
            MolType{2},
            AtomType{0},
            AtomType{0},
            {guffCoefficients.begin(), guffCoefficients.end()},
            10.0 * angstrom,
            potential,
            _settings.potentialSettings.get_nonCoulombType()
        ),
        exc::UserInputException,
        std::format(
            "Invalid nonCoulombic type {} given",
            NonCoulombTypeMeta::toString(
                _settings.potentialSettings.get_nonCoulombType()
            )
        )
    );
}

/**
 * @brief tests read function
 *
 * @details error number of line arguments
 *
 */
TEST_F(TestGuffDatReader, readErrorNumberOfLineArguments)
{
    _guffDatReader = std::make_unique<input::guffdat::GuffDatReader>(
        "data/guffDatReader/guffNumberLineElementsError.dat"
    );
    EXPECT_THROW_MSG(
        _guffDatReader->read(
            _engine->get_simulationBox(),
            _settings.potentialSettings.get_nonCoulombRadiusCutoff(),
            dynamic_cast<pot::GuffNonCoulomb &>(
                _engine->getPotential()->getNonCoulombPotential()
            ),
            _settings.potentialSettings.get_nonCoulombType(),
            _settings.waterModelSettings.isInterWaterModelSetAndNotNone()
        ),
        exc::GuffDatException,
        "Invalid number of commands (5) in line 3 - " +
            std::to_string(defaults::NUMBER_OF_GUFF_ENTRIES) + " are allowed"
    );
}

TEST_F(TestGuffDatReader, checkPartialChargesNotMatchingCoefficients)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{0},
        AtomType{0},
        1.0 * kcal_per_mol * angstrom
    );

    EXPECT_THROW_MSG(
        _guffDatReader->checkPartialCharges(
            _engine->get_simulationBox(),
            _settings.waterModelSettings.isInterWaterModelSetAndNotNone()
        ),
        exc::GuffDatException,
        "Invalid coulomb coefficient guff file for molecule "
        "types 1 and 1 and the 1. and the 1. atom type. The coulomb "
        "coefficient should be 83.01592827960259 Å kcal/mol but is 1 Å kcal/mol"
    );
}

TEST_F(TestGuffDatReader, checkPartialCharges)
{
    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );
    _guffDatReader->setupGuffMaps(_engine->get_simulationBox(), potential);

    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{0},
        AtomType{0},
        0.5 * 0.5 * coulomb_prefactor * elementary_charge * elementary_charge
    );
    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{1},
        AtomType{0},
        -0.5 * 0.25 * coulomb_prefactor * elementary_charge * elementary_charge
    );
    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{0},
        AtomType{1},
        -0.5 * 0.25 * coulomb_prefactor * elementary_charge * elementary_charge
    );
    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{1},
        AtomType{1},
        0.25 * 0.25 * coulomb_prefactor * elementary_charge * elementary_charge
    );

    EXPECT_NO_THROW(_guffDatReader->checkPartialCharges(
        _engine->get_simulationBox(),
        _settings.waterModelSettings.isInterWaterModelSetAndNotNone()
    ));
}

TEST_F(TestGuffDatReader, checkNecessaryGuffPairs)
{
    Settings             settings;
    engine::MMMDEngine   engine{settings};
    molsys::Molecule     molecule1{MolType{1}};
    molsys::Molecule     molecule2{MolType{2}};
    molsys::MoleculeType moleculeType1(MolType{1});
    molsys::MoleculeType moleculeType2(MolType{2});
    molsys::MoleculeType moleculeType3(MolType{3});

    auto atom1 = std::make_shared<molsys::Atom>();
    auto atom2 = std::make_shared<molsys::Atom>();
    auto atom3 = std::make_shared<molsys::Atom>();

    atom1->set_atomType(AtomType{0});
    atom2->set_atomType(AtomType{1});
    atom1->set_externalAtomType(ExtAtomType{1});
    atom1->set_externalAtomType(ExtAtomType{4});
    molecule1.add_atoms(atom1);
    molecule1.add_atoms(atom2);

    moleculeType1.add_atomTypes(AtomType{0});
    moleculeType1.add_atomTypes(AtomType{1});
    moleculeType1.add_externalAtomTypes(ExtAtomType{1});
    moleculeType1.add_externalAtomTypes(ExtAtomType{4});
    moleculeType1.setNumberOfAtoms(2);

    atom3->set_atomType(AtomType{0});
    atom3->set_externalAtomType(ExtAtomType{2});
    molecule2.add_atoms(atom3);

    moleculeType2.add_atomTypes(AtomType{0});
    moleculeType2.add_externalAtomTypes(ExtAtomType{2});
    moleculeType2.setNumberOfAtoms(1);

    moleculeType3.add_atomTypes(AtomType{0});
    moleculeType3.add_atomTypes(AtomType{1});
    moleculeType3.add_atomTypes(AtomType{1});
    moleculeType3.add_externalAtomTypes(ExtAtomType{1});
    moleculeType3.add_externalAtomTypes(ExtAtomType{2});
    moleculeType3.add_externalAtomTypes(ExtAtomType{2});
    moleculeType3.setNumberOfAtoms(3);

    engine.get_simulationBox().add_molecules(molecule1);
    engine.get_simulationBox().add_molecules(molecule2);
    engine.get_simulationBox().add_moleculeTypes(moleculeType1);
    engine.get_simulationBox().add_moleculeTypes(moleculeType2);
    engine.get_simulationBox().add_moleculeTypes(moleculeType3);

    input::guffdat::GuffDatReader guffDatReader(
        _settings.fileSettings.get_guffDatFile()
    );

    engine.getPotential()->setNonCoulombPotential(
        std::make_shared<pot::GuffNonCoulomb>()
    );

    guffDatReader.setupGuffMaps(
        engine.get_simulationBox(),
        dynamic_cast<pot::GuffNonCoulomb &>(
            engine.getPotential()->getNonCoulombPotential()
        )
    );

    guffDatReader.setIsGuffPairSet(
        MolType{0},
        MolType{0},
        AtomType{0},
        AtomType{0},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{0},
        MolType{0},
        AtomType{1},
        AtomType{0},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{0},
        MolType{0},
        AtomType{0},
        AtomType{1},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{0},
        MolType{0},
        AtomType{1},
        AtomType{1},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{1},
        MolType{0},
        AtomType{0},
        AtomType{0},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{1},
        MolType{0},
        AtomType{0},
        AtomType{1},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{0},
        MolType{1},
        AtomType{0},
        AtomType{0},
        true
    );
    guffDatReader.setIsGuffPairSet(
        MolType{0},
        MolType{1},
        AtomType{1},
        AtomType{0},
        true
    );

    EXPECT_THROW_MSG(
        guffDatReader.checkNecessaryGuffPairs(
            engine.get_simulationBox(),
            _settings.waterModelSettings.isInterWaterModelSetAndNotNone()
        ),
        exc::GuffDatException,
        "No guff pair set for molecule types MolType(2) and MolType(2) and "
        "atom types ExtAtomType(2) and the ExtAtomType(2)"
    );

    guffDatReader.setIsGuffPairSet(
        MolType{1},
        MolType{1},
        AtomType{0},
        AtomType{0},
        true
    );

    EXPECT_NO_THROW(guffDatReader.checkNecessaryGuffPairs(
        engine.get_simulationBox(),
        _settings.waterModelSettings.isInterWaterModelSetAndNotNone()
    ));
}

TEST_F(TestGuffDatReader, calculatePartialCharges)
{
    _guffDatReader->setupGuffMaps(
        _engine->get_simulationBox(),
        dynamic_cast<pot::GuffNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    );

    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{0},
        AtomType{0},
        0.5 * 0.5 * coulomb_prefactor * elementary_charge * elementary_charge
    );
    _guffDatReader->setGuffCoulombCoefficients(
        MolType{0},
        MolType{0},
        AtomType{1},
        AtomType{1},
        0.25 * 0.25 * coulomb_prefactor * elementary_charge * elementary_charge
    );

    _guffDatReader->calculatePartialCharges(_engine->get_simulationBox());

    // EXPECT_EQ(_engine->get_simulationBox().getMolecule(0).getPartialCharges()[0],
    // 0.5);
    // EXPECT_EQ(_engine->get_simulationBox().getMolecule(0).getPartialCharges()[1],
    // -0.25);
}

/**
 * @brief readGuffdat function testing
 *
 */
TEST_F(TestGuffDatReader, readGuffDat)
{
    _guffDatReader = std::make_unique<input::guffdat::GuffDatReader>(
        "data/guffDatReader/guff.dat"
    );
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::OFF);
    _settings.fileSettings.set_guffDatFileByUser("data/guffDatReader/guff.dat");
    EXPECT_NO_THROW(
        input::guffdat::readGuffDat(
            _settings,
            _engine->get_simulationBox(),
            dynamic_cast<pot::GuffNonCoulomb &>(
                _engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getLogOutput()
        )
    );

    auto &potential = dynamic_cast<pot::GuffNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );

    const auto &pair = dynamic_cast<pot::GuffPair &>(*potential.getNonCoulPair(
        {MolType{1}, MolType{1}, AtomType{0}, AtomType{0}},
        {VdwType{0}, VdwType{0}}
    ));

    EXPECT_EQ(
        pair.get_radialCutoff(),
        _settings.potentialSettings.get_coulombRadiusCutoff()
    );
}

TEST_F(TestGuffDatReader, readGuffDatErrorButNoThrowNotActivated)
{
    _guffDatReader = std::make_unique<input::guffdat::GuffDatReader>(""
    );   // just to produce any kind of error
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::OFF);
    EXPECT_NO_THROW(
        input::guffdat::readGuffDat(
            _settings,
            _engine->get_simulationBox(),
            dynamic_cast<pot::GuffNonCoulomb &>(
                _engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getLogOutput()
        )
    );
}

TEST_F(TestGuffDatReader, readGuffDatErrorButNoThrowMMNotActivated)
{
    _guffDatReader = std::make_unique<input::guffdat::GuffDatReader>(""
    );   // just to produce any kind of error
    _settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    EXPECT_NO_THROW(
        input::guffdat::readGuffDat(
            _settings,
            _engine->get_simulationBox(),
            dynamic_cast<pot::GuffNonCoulomb &>(
                _engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getLogOutput()
        )
    );
}

/**
 * @brief tests the isNeeded function
 *
 * @details not needed if MM is not activated, or if the force field
 * non-coulombics are active (guff.dat is only needed as a fallback)
 */
TEST_F(TestGuffDatReader, isNeeded)
{
    Settings settings;

    settings.generalSettings.set_jobTypeByUser(JobType::QM);
    EXPECT_FALSE(input::guffdat::isNeeded(settings));

    settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
    settings.forceFieldSettings.set_typeByUser(ForceFieldType::OFF);
    EXPECT_TRUE(input::guffdat::isNeeded(settings));

    settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    EXPECT_FALSE(input::guffdat::isNeeded(settings));
}
