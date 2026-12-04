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

#include "testParameterFileReader.hpp"

#include "angleSection.hpp"
#include "bondSection.hpp"
#include "dihedralSection.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "improperDihedralSection.hpp"
#include "jCouplingSection.hpp"
#include "nonCoulombicsSection.hpp"
#include "parameterFileReader.hpp"
#include "throwWithMessage.hpp"
#include "typesSection.hpp"

/**
 * @brief tests determine section function
 *
 */
TEST_F(TestParameterFileReader, determineSection)
{
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        7
    );

    const auto *section = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"types"}
    );
    EXPECT_EQ(typeid(*section), typeid(input::parameterFile::TypesSection));

    const auto *section1 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"bonds"}
    );
    EXPECT_EQ(typeid(*section1), typeid(input::parameterFile::BondSection));

    const auto *section2 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"angles"}
    );
    EXPECT_EQ(typeid(*section2), typeid(input::parameterFile::AngleSection));

    const auto *section3 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"dihedrals"}
    );
    EXPECT_EQ(typeid(*section3), typeid(input::parameterFile::DihedralSection));

    const auto *section4 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"impropers"}
    );
    EXPECT_EQ(
        typeid(*section4),
        typeid(input::parameterFile::ImproperDihedralSection)
    );

    const auto *section5 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"nonCoulombics"}
    );
    EXPECT_EQ(
        typeid(*section5),
        typeid(input::parameterFile::NonCoulombicsSection)
    );

    const auto *section6 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"j_couplings"}
    );
    EXPECT_EQ(
        typeid(*section6),
        typeid(input::parameterFile::JCouplingSection)
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestParameterFileReaderUtils::determineSection(
                *_parameterFileReader,
                {"N.A."}
            ),
        exc::ParameterFileException,
        "Unknown or already parsed keyword \"N.A.\" in parameter file"
    );
}

/**
 * @brief tests delete section function
 *
 * @details if section is found, section should be deleted
 *
 */
TEST_F(TestParameterFileReader, deleteSection)
{
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        7
    );

    auto *section = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"types"}
    );
    TestParameterFileReaderUtils::deleteSection(*_parameterFileReader, section);
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        6
    );

    auto *section1 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"bonds"}
    );
    TestParameterFileReaderUtils::deleteSection(
        *_parameterFileReader,
        section1
    );
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        5
    );

    auto *section2 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"angles"}
    );
    TestParameterFileReaderUtils::deleteSection(
        *_parameterFileReader,
        section2
    );
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        4
    );

    auto *section3 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"dihedrals"}
    );
    TestParameterFileReaderUtils::deleteSection(
        *_parameterFileReader,
        section3
    );
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        3
    );

    auto *section4 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"impropers"}
    );
    TestParameterFileReaderUtils::deleteSection(
        *_parameterFileReader,
        section4
    );
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        2
    );

    auto *section5 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"nonCoulombics"}
    );
    TestParameterFileReaderUtils::deleteSection(
        *_parameterFileReader,
        section5
    );
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        1
    );

    auto *section6 = TestParameterFileReaderUtils::determineSection(
        *_parameterFileReader,
        {"j_couplings"}
    );
    TestParameterFileReaderUtils::deleteSection(
        *_parameterFileReader,
        section6
    );
    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        0
    );
}

/**
 * @brief tests readParameterFile function
 *
 * @details if filename is empty, exception should be thrown
 *
 */
TEST_F(TestParameterFileReader, readFileNameEmpty)
{
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    _settings.fileSettings = FileSettings{};
    EXPECT_THROW_MSG(
        input::parameterFile::readParameterFile(
            _settings,
            dynamic_cast<pot::ForceFieldNonCoulomb *>(
                &_engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getForceField().get(),
            _engine->getLogOutput()
        ),
        exc::InputFileException,
        "Parameter file needed for requested simulation setup"
    );
}

/**
 * @brief tests that reading a non-existent file does not throw and simply
 * leaves all sections unconsumed, since the underlying std::ifstream never
 * reports failure to the caller
 */
TEST_F(TestParameterFileReader, readFileDoesNotExist)
{
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/doesNotExist.param"
    );
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/doesNotExist.param",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb *>(
            &_engine->getPotential()->getNonCoulombPotential()
        ),
        _engine->getForceField().get()
    );
    EXPECT_NO_THROW(reader.read());
    EXPECT_EQ(TestParameterFileReaderUtils::getSections(reader).size(), 7);
}

/**
 * @brief tests read function successfully parses all sections and that
 * every section is consumed exactly once (no section left over)
 */
TEST_F(TestParameterFileReader, readParameterFile)
{
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/param.param"
    );
    EXPECT_NO_THROW(_parameterFileReader->read());

    EXPECT_EQ(
        TestParameterFileReaderUtils::getSections(*_parameterFileReader).size(),
        2
    );

    const auto &remaining =
        TestParameterFileReaderUtils::getSections(*_parameterFileReader);
    for (const auto &section : remaining)
        EXPECT_NE(section->getTitle(), "bonds");
}

/**
 * @brief tests that reading a parameter file with a duplicated section
 * keyword throws, since the section is deleted after being processed once
 */
TEST_F(TestParameterFileReader, readParameterFileDuplicateSection)
{
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/paramDuplicateSection.param"
    );
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/paramDuplicateSection.param",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb *>(
            &_engine->getPotential()->getNonCoulombPotential()
        ),
        _engine->getForceField().get()
    );
    EXPECT_THROW_MSG(
        reader.read(),
        exc::ParameterFileException,
        "Unknown or already parsed keyword \"BONDS\" in parameter file"
    );
}

/**
 * @brief tests that reading a parameter file with an unknown section
 * keyword throws
 */
TEST_F(TestParameterFileReader, readParameterFileUnknownSection)
{
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/paramUnknownSection.param"
    );
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/paramUnknownSection.param",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb *>(
            &_engine->getPotential()->getNonCoulombPotential()
        ),
        _engine->getForceField().get()
    );
    EXPECT_THROW_MSG(
        reader.read(),
        exc::ParameterFileException,
        "Unknown or already parsed keyword \"N.A.\" in parameter file"
    );
}

/**
 * @brief tests that lines starting with a comment character are ignored
 * and the rest of the line is still parsed correctly
 */
TEST_F(TestParameterFileReader, readParameterFileWithComments)
{
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/paramWithComments.param"
    );
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/paramWithComments.param",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb *>(
            &_engine->getPotential()->getNonCoulombPotential()
        ),
        _engine->getForceField().get()
    );
    EXPECT_NO_THROW(reader.read());
    EXPECT_EQ(TestParameterFileReaderUtils::getSections(reader).size(), 2);
}

/**
 * @brief tests the free readParameterFile function end to end, including
 * that it is a no-op when the force field is not active
 */
TEST_F(TestParameterFileReader, readParameterFileFreeFunction)
{
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/param.param"
    );
    EXPECT_NO_THROW(
        input::parameterFile::readParameterFile(
            _settings,
            dynamic_cast<pot::ForceFieldNonCoulomb *>(
                &_engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getForceField().get(),
            _engine->getLogOutput()
        )
    );
}

TEST_F(TestParameterFileReader, nameNotSetButNotNeeded)
{
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::OFF);
    EXPECT_NO_THROW(
        input::parameterFile::readParameterFile(
            _settings,
            dynamic_cast<pot::ForceFieldNonCoulomb *>(
                &_engine->getPotential()->getNonCoulombPotential()
            ),
            _engine->getForceField().get(),
            _engine->getLogOutput()
        )
    );
}
