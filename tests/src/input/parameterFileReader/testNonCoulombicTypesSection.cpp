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

#include <gtest/gtest.h>

#include "buckinghamPair.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "forceFieldNonCoulomb.hpp"
#include "lennardJonesPair.hpp"
#include "morsePair.hpp"
#include "nonCoulombicsSection.hpp"
#include "potentialSettings.hpp"
#include "strongTypes.hpp"
#include "testBeginEnd.hpp"
#include "testNonCoulombPairUtils.hpp"
#include "testParameterFileSection.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

struct TestNonCoulombicsSectionUtils : public TestBeginEndSectionUtils
{
    static void processLJ(
        input::parameterFile::NonCoulombicsSection &section,
        const std::vector<std::string>             &lineElements,
        size_t                                      lineNumber
    );

    static void processBuckingham(
        input::parameterFile::NonCoulombicsSection &section,
        const std::vector<std::string>             &lineElements,
        size_t                                      lineNumber
    );

    static void processMorse(
        input::parameterFile::NonCoulombicsSection &section,
        const std::vector<std::string>             &lineElements,
        size_t                                      lineNumber
    );
};

void TestNonCoulombicsSectionUtils::processLJ(
    input::parameterFile::NonCoulombicsSection &section,
    const std::vector<std::string>             &lineElements,
    size_t                                      lineNumber
)
{
    section._processLJ(lineElements, lineNumber);
}
void TestNonCoulombicsSectionUtils::processBuckingham(
    input::parameterFile::NonCoulombicsSection &section,
    const std::vector<std::string>             &lineElements,
    size_t                                      lineNumber
)
{
    section._processBuckingham(lineElements, lineNumber);
}
void TestNonCoulombicsSectionUtils::processMorse(
    input::parameterFile::NonCoulombicsSection &section,
    const std::vector<std::string>             &lineElements,
    size_t                                      lineNumber
)
{
    section._processMorse(lineElements, lineNumber);
}

TEST_F(TestParameterFileSection, processSectionLennardJones)
{
    auto &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );

    input::parameterFile::NonCoulombicsSection nonCoulombicsSection{
        _settings.fileSettings.get_parameterFile(),
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    };

    std::vector<std::string> lineElements =
        {"0", "1", "1.22", "234.3", "324.3"};
    TestNonCoulombicsSectionUtils::processLJ(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 1);

    const auto *pairVector = potential.getNonCoulombPairsVector()[0].get();
    const auto *pair = dynamic_cast<const pot::LennardJonesPair *>(pairVector);
    EXPECT_EQ(pair->getVanDerWaalsType1(), ExtVdwType{0});
    EXPECT_EQ(pair->getVanDerWaalsType2(), ExtVdwType{1});
    EXPECT_EQ(
        TestLJPairUtils::params(pair).c6,
        1.22 * kcal_per_mol * angstrom6
    );
    EXPECT_EQ(
        TestLJPairUtils::params(pair).c12,
        234.3 * kcal_per_mol * angstrom12
    );
    EXPECT_EQ(pair->get_radialCutoff(), 324.3 * angstrom);

    lineElements = {"0", "1", "1.22", "234.3"};
    TestNonCoulombicsSectionUtils::processLJ(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 2);

    const auto *pairVector2 = potential.getNonCoulombPairsVector()[1].get();
    const auto *pair2 =
        dynamic_cast<const pot::LennardJonesPair *>(pairVector2);
    EXPECT_EQ(pair2->getVanDerWaalsType1(), ExtVdwType{0});
    EXPECT_EQ(pair2->getVanDerWaalsType2(), ExtVdwType{1});
    EXPECT_EQ(
        TestLJPairUtils::params(pair2).c6,
        1.22 * kcal_per_mol * angstrom6
    );
    EXPECT_EQ(
        TestLJPairUtils::params(pair2).c12,
        234.3 * kcal_per_mol * angstrom12
    );
    EXPECT_EQ(pair2->get_radialCutoff(), 12.5 * angstrom);

    lineElements = {"1", "2", "1.0", "0", "2", "3.3"};
    EXPECT_THROW_MSG(
        TestNonCoulombicsSectionUtils::processLJ(
            nonCoulombicsSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file in Lennard Jones "
        "nonCoulombics section at line 0 - number of elements has to be 4 or 5!"
    );
}

TEST_F(TestParameterFileSection, processSectionBuckingham)
{
    auto &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );

    input::parameterFile::NonCoulombicsSection nonCoulombicsSection{
        "dummyFileName",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    };

    std::vector<std::string> lineElements =
        {"0", "1", "1.22", "234.3", "324.3", "435"};
    TestNonCoulombicsSectionUtils::processBuckingham(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 1);

    const auto *pairVector = potential.getNonCoulombPairsVector()[0].get();
    const auto *pair = dynamic_cast<const pot::BuckinghamPair *>(pairVector);
    EXPECT_EQ(pair->getVanDerWaalsType1(), ExtVdwType{0});
    EXPECT_EQ(pair->getVanDerWaalsType2(), ExtVdwType{1});
    EXPECT_EQ(
        TestBuckinghamPairUtils::params(pair).scaling,
        1.22 * kcal_per_mol
    );
    EXPECT_EQ(TestBuckinghamPairUtils::params(pair).dRho, 234.3 / angstrom);
    EXPECT_EQ(
        TestBuckinghamPairUtils::params(pair).c6,
        324.3 * kcal_per_mol * angstrom6
    );
    EXPECT_EQ(pair->get_radialCutoff(), 435.0 * angstrom);

    lineElements = {"0", "1", "1.22", "234.3", "324.3"};
    TestNonCoulombicsSectionUtils::processBuckingham(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 2);

    const auto *pairVector2 = potential.getNonCoulombPairsVector()[1].get();
    const auto *pair2 = dynamic_cast<const pot::BuckinghamPair *>(pairVector2);
    EXPECT_EQ(pair2->getVanDerWaalsType1(), ExtVdwType{0});
    EXPECT_EQ(pair2->getVanDerWaalsType2(), ExtVdwType{1});
    EXPECT_EQ(
        TestBuckinghamPairUtils::params(pair2).scaling,
        1.22 * kcal_per_mol
    );
    EXPECT_EQ(TestBuckinghamPairUtils::params(pair2).dRho, 234.3 / angstrom);
    EXPECT_EQ(
        TestBuckinghamPairUtils::params(pair2).c6,
        324.3 * kcal_per_mol * angstrom6
    );
    EXPECT_EQ(pair2->get_radialCutoff(), 12.5 * angstrom);

    lineElements = {"1", "2", "1.0", "0", "2", "3.3", "345"};
    EXPECT_THROW_MSG(
        TestNonCoulombicsSectionUtils::processBuckingham(
            nonCoulombicsSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file in Buckingham "
        "nonCoulombics section at line 0 - number of elements has to be 5 or 6!"
    );
}

TEST_F(TestParameterFileSection, processSectionMorse)
{
    auto &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );

    input::parameterFile::NonCoulombicsSection nonCoulombicsSection{
        "dummyFileName",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    };

    std::vector<std::string> lineElements =
        {"0", "1", "1.22", "234.3", "324.3", "435"};
    TestNonCoulombicsSectionUtils::processMorse(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 1);
    const auto *pair = dynamic_cast<const pot::MorsePair *>(
        potential.getNonCoulombPairsVector()[0].get()
    );
    EXPECT_EQ(pair->getVanDerWaalsType1(), ExtVdwType{0});
    EXPECT_EQ(pair->getVanDerWaalsType2(), ExtVdwType{1});

    const auto &morseParams = TestMorsePairUtils::params(pair);
    EXPECT_EQ(morseParams.dissociationEnergy, 1.22 * kcal_per_mol);
    EXPECT_EQ(morseParams.wellWidth, 234.3 / angstrom);
    EXPECT_EQ(morseParams.equilibriumDistance, 324.3 * angstrom);
    EXPECT_EQ(pair->get_radialCutoff(), 435.0 * angstrom);

    lineElements = {"0", "1", "1.22", "234.3", "324.3"};
    TestNonCoulombicsSectionUtils::processMorse(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 2);
    const auto *pair2 = dynamic_cast<const pot::MorsePair *>(
        potential.getNonCoulombPairsVector()[1].get()
    );
    EXPECT_EQ(pair2->getVanDerWaalsType1(), ExtVdwType{0});
    EXPECT_EQ(pair2->getVanDerWaalsType2(), ExtVdwType{1});

    const auto &morseParams2 = TestMorsePairUtils::params(pair2);
    EXPECT_EQ(morseParams2.dissociationEnergy, 1.22 * kcal_per_mol);
    EXPECT_EQ(morseParams2.wellWidth, 234.3 / angstrom);
    EXPECT_EQ(morseParams2.equilibriumDistance, 324.3 * angstrom);
    EXPECT_EQ(pair2->get_radialCutoff(), 12.5 * angstrom);

    lineElements = {"1", "2", "1.0", "0", "2", "3.3", "345"};
    EXPECT_THROW_MSG(
        TestNonCoulombicsSectionUtils::processMorse(
            nonCoulombicsSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file in Morse nonCoulombics "
        "section at line 0 - number of elements has to be 5 or 6!"
    );
}

TEST_F(TestParameterFileSection, processHeader)
{
    std::vector<std::string>                   lineElements = {"noncoulombics"};
    input::parameterFile::NonCoulombicsSection nonCoulombicsSection(
        "dummyFileName",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    );
    TestNonCoulombicsSectionUtils::processHeader(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(
        _settings.potentialSettings.get_nonCoulombType(),
        NonCoulombType::LJ
    );

    lineElements = {"noncoulombics", "lj"};
    TestNonCoulombicsSectionUtils::processHeader(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(
        _settings.potentialSettings.get_nonCoulombType(),
        NonCoulombType::LJ
    );

    lineElements = {"noncoulombics", "buckingham"};
    TestNonCoulombicsSectionUtils::processHeader(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(
        _settings.potentialSettings.get_nonCoulombType(),
        NonCoulombType::BUCKINGHAM
    );

    lineElements = {"noncoulombics", "morse"};
    TestNonCoulombicsSectionUtils::processHeader(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(
        _settings.potentialSettings.get_nonCoulombType(),
        NonCoulombType::MORSE
    );

    lineElements = {"noncoulombics", "lj", "dummy"};
    EXPECT_NO_THROW(
        TestNonCoulombicsSectionUtils::processHeader(
            nonCoulombicsSection,
            lineElements,
            0
        )
    );

    lineElements = {"noncoulombics", "noValidType"};
    EXPECT_THROW_MSG(
        TestNonCoulombicsSectionUtils::processHeader(
            nonCoulombicsSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Invalid type of nonCoulombic in parameter file \"dummyFileName\" "
        "nonCoulombic section at line 0 - has to be lj, buckingham or morse!"
    );
}

TEST_F(TestParameterFileSection, processSectionNonCoulombics)
{
    auto &potential = dynamic_cast<pot::ForceFieldNonCoulomb &>(
        _engine->getPotential()->getNonCoulombPotential()
    );

    std::vector<std::string> lineElements =
        {"0", "1", "1.22", "234.3", "324.3"};
    input::parameterFile::NonCoulombicsSection nonCoulombicsSection{
        "dummyFileName",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    };
    _settings.potentialSettings.set_nonCoulombTypeByUser(NonCoulombType::LJ);
    TestNonCoulombicsSectionUtils::processSection(
        nonCoulombicsSection,
        lineElements,
        0
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 1);
    EXPECT_NO_THROW(
        [[maybe_unused]] auto ret = dynamic_cast<const pot::LennardJonesPair *>(
            potential.getNonCoulombPairsVector()[0].get()
        )
    );

    lineElements = {"0", "1", "1.22", "234.3", "324.3"};
    _settings.potentialSettings.set_nonCoulombTypeByUser(
        NonCoulombType::BUCKINGHAM
    );
    EXPECT_NO_THROW(
        TestNonCoulombicsSectionUtils::processSection(
            nonCoulombicsSection,
            lineElements,
            0
        )
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 2);
    EXPECT_NO_THROW(
        [[maybe_unused]] auto ret = dynamic_cast<const pot::BuckinghamPair *>(
            potential.getNonCoulombPairsVector()[0].get()
        )
    );

    lineElements = {"0", "1", "1.22", "234.3", "324.3"};
    _settings.potentialSettings.set_nonCoulombTypeByUser(NonCoulombType::MORSE);
    EXPECT_NO_THROW(
        TestNonCoulombicsSectionUtils::processSection(
            nonCoulombicsSection,
            lineElements,
            0
        )
    );
    EXPECT_EQ(potential.getNonCoulombPairsVector().size(), 3);
    EXPECT_NO_THROW(
        [[maybe_unused]] auto ret = dynamic_cast<const pot::MorsePair *>(
            potential.getNonCoulombPairsVector()[0].get()
        )
    );

    lineElements = {"0", "1", "1.22", "234.3", "324.3"};
    _settings.potentialSettings.set_nonCoulombTypeByUser(
        NonCoulombType::LJ_9_12
    );
    EXPECT_THROW_MSG(
        TestNonCoulombicsSectionUtils::processSection(
            nonCoulombicsSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Wrong type of nonCoulombic in parameter file nonCoulombic section at "
        "line 0  - has to be lj, buckingham or morse!"
    );
}

TEST_F(TestParameterFileSection, endedNormallyNonCoulombic)
{
    auto nonCoulombicsSection = input::parameterFile::NonCoulombicsSection(
        "dummyFileName",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb &>(
            _engine->getPotential()->getNonCoulombPotential()
        )
    );
    ASSERT_NO_THROW(
        TestNonCoulombicsSectionUtils::endedNormally(nonCoulombicsSection, true)
    );

    ASSERT_THROW_MSG(
        TestNonCoulombicsSectionUtils::endedNormally(
            nonCoulombicsSection,
            false
        ),
        exc::ParameterFileException,
        "Section noncoulombics section ended abnormally in file dummyFileName!"
    );
}
