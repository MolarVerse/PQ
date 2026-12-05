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

#include <gmock/gmock.h>

#include <string>
#include <vector>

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
#include "testBeginEnd.hpp"
#include "throwWithMessage.hpp"
#include "typesSection.hpp"

/**
 * @brief tests determine section function
 *
 */
TEST_F(TestParameterFileReader, determineSection)
{
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        7
    );

    const auto *section = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"types"}
    );
    EXPECT_EQ(typeid(*section), typeid(input::parameterFile::TypesSection));

    const auto *section1 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"bonds"}
    );
    EXPECT_EQ(typeid(*section1), typeid(input::parameterFile::BondSection));

    const auto *section2 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"angles"}
    );
    EXPECT_EQ(typeid(*section2), typeid(input::parameterFile::AngleSection));

    const auto *section3 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"dihedrals"}
    );
    EXPECT_EQ(typeid(*section3), typeid(input::parameterFile::DihedralSection));

    const auto *section4 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"impropers"}
    );
    EXPECT_EQ(
        typeid(*section4),
        typeid(input::parameterFile::ImproperDihedralSection)
    );

    const auto *section5 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"nonCoulombics"}
    );
    EXPECT_EQ(
        typeid(*section5),
        typeid(input::parameterFile::NonCoulombicsSection)
    );

    const auto *section6 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"j_couplings"}
    );
    EXPECT_EQ(
        typeid(*section6),
        typeid(input::parameterFile::JCouplingSection)
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(
                *_parameterFileReader,
                {"N.A."}
            ),
        exc::ParameterFileException,
        "Unknown section \"N.A.\" in file "
        "\"data/parameterFileReader/param.param\""
    );
}

/**
 * @brief section titles are matched case insensitively and dashes are treated
 * as underscores
 */
TEST_F(TestParameterFileReader, determineSectionCaseAndDashInsensitive)
{
    const auto *section = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"BONDS"}
    );
    EXPECT_EQ(typeid(*section), typeid(input::parameterFile::BondSection));

    const auto *section1 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"J-Couplings"}
    );
    EXPECT_EQ(
        typeid(*section1),
        typeid(input::parameterFile::JCouplingSection)
    );
}

/**
 * @brief a section that was already found cannot be determined again once it
 * was deleted, and the error says so
 */
TEST_F(TestParameterFileReader, determineSectionAlreadyParsed)
{
    auto *section = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"bonds"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section);

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(
                *_parameterFileReader,
                {"Bonds"}
            ),
        exc::ParameterFileException,
        "Section with title \"Bonds\" has already been parsed in file "
        "\"data/parameterFileReader/param.param\""
    );
}

/**
 * @brief without force field / non-coulomb potential the sections that need
 * them are valid names but cannot be used
 */
TEST_F(TestParameterFileReader, constructorWithoutForceFieldAndNonCoulomb)
{
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/param.param",
        _settings.potentialSettings,
        nullptr,
        nullptr
    );

    // only the types section is available
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 1);

    for (const auto *title :
         {"bonds",
          "angles",
          "dihedrals",
          "impropers",
          "j_couplings",
          "noncoulombics"})
    {
        EXPECT_THROW_MSG(
            [[maybe_unused]] const auto dummy =
                TestBeginEndReaderUtils::determineSection(reader, {title}),
            exc::ParameterFileException,
            "Section with title \"" + std::string(title) +
                "\" is a valid Section for file "
                "\"data/parameterFileReader/param.param\", but with the "
                "current configuration it cannot be used"
        );
    }

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(reader, {"N.A."}),
        exc::ParameterFileException,
        "Unknown section \"N.A.\" in file "
        "\"data/parameterFileReader/param.param\""
    );
}

/**
 * @brief only a force field: all bonded sections are available, the
 * nonCoulombics section is not
 */
TEST_F(TestParameterFileReader, constructorOnlyForceField)
{
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/param.param",
        _settings.potentialSettings,
        nullptr,
        _engine->getForceField().get()
    );

    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 6);
    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(
                reader,
                {"noncoulombics"}
            ),
        exc::ParameterFileException,
        "Section with title \"noncoulombics\" is a valid Section for file "
        "\"data/parameterFileReader/param.param\", but with the current "
        "configuration it cannot be used"
    );
}

/**
 * @brief only a non-coulomb potential: types and nonCoulombics are available,
 * the bonded sections are not
 */
TEST_F(TestParameterFileReader, constructorOnlyNonCoulomb)
{
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/param.param",
        _settings.potentialSettings,
        dynamic_cast<pot::ForceFieldNonCoulomb *>(
            &_engine->getPotential()->getNonCoulombPotential()
        ),
        nullptr
    );

    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 2);
    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(reader, {"bonds"}),
        exc::ParameterFileException,
        "Section with title \"bonds\" is a valid Section for file "
        "\"data/parameterFileReader/param.param\", but with the current "
        "configuration it cannot be used"
    );
}

/**
 * @brief reading a file that contains a section that cannot be used with the
 * current configuration throws
 */
TEST_F(TestParameterFileReader, readParameterFileUnusableSection)
{
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/param.param",
        _settings.potentialSettings,
        nullptr,
        nullptr
    );
    EXPECT_THROW_MSG(
        reader.read(),
        exc::ParameterFileException,
        "Section with title \"BONDS\" is a valid Section for file "
        "\"data/parameterFileReader/param.param\", but with the current "
        "configuration it cannot be used"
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
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        7
    );

    auto *section = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"types"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        6
    );

    auto *section1 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"bonds"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section1);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        5
    );

    auto *section2 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"angles"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section2);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        4
    );

    auto *section3 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"dihedrals"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section3);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        3
    );

    auto *section4 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"impropers"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section4);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        2
    );

    auto *section5 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"nonCoulombics"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section5);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        1
    );

    auto *section6 = TestBeginEndReaderUtils::determineSection(
        *_parameterFileReader,
        {"j_couplings"}
    );
    TestBeginEndReaderUtils::deleteSection(*_parameterFileReader, section6);
    EXPECT_EQ(
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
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
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 7);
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
        TestBeginEndReaderUtils::getSections(*_parameterFileReader).size(),
        2
    );

    const auto &remaining =
        TestBeginEndReaderUtils::getSections(*_parameterFileReader);

    std::vector<std::string> remainingTitles;
    remainingTitles.reserve(remaining.size());
    for (const auto &section : remaining)
    {
        remainingTitles.push_back(section->getTitle());
    }

    // param.param contains neither a types nor a j_couplings section
    EXPECT_THAT(
        remainingTitles,
        ::testing::UnorderedElementsAre("types", "j_couplings")
    );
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
        "Section with title \"BONDS\" has already been parsed in file "
        "\"data/parameterFileReader/paramDuplicateSection.param\""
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
        "Unknown section \"N.A.\" in file "
        "\"data/parameterFileReader/paramUnknownSection.param\""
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
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 2);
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

/**
 * @brief adding a section whose title is already known is a developer error
 */
TEST_F(TestParameterFileReader, addSectionDuplicate)
{
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/param.param",
        _settings.potentialSettings,
        nullptr,
        nullptr
    );

    try
    {
        TestBeginEndReaderUtils::addSection(
            reader,
            std::make_unique<input::parameterFile::TypesSection>(
                "data/parameterFileReader/param.param",
                _settings.potentialSettings
            )
        );
        FAIL() << "Expected an InternalException, nothing was thrown";
    }
    catch (const exc::InternalException &exception)
    {
        EXPECT_THAT(
            std::string{exception.what()},
            ::testing::HasSubstr(
                "Section with title types already exists when setting up "
                "reader for file data/parameterFileReader/param.param!"
            )
        );
    }
    EXPECT_EQ(TestBeginEndReaderUtils::getSections(reader).size(), 1);
}

/**
 * @brief a possible section name can be registered once, also names of
 * sections that were added with a section are taken
 */
TEST_F(TestParameterFileReader, addPossibleSectionName)
{
    auto reader = input::parameterFile::ParameterFileReader(
        "data/parameterFileReader/param.param",
        _settings.potentialSettings,
        nullptr,
        nullptr
    );

    EXPECT_NO_THROW(
        TestBeginEndReaderUtils::addPossibleSectionName(reader, "cv")
    );
    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            TestBeginEndReaderUtils::determineSection(reader, {"cv"}),
        exc::ParameterFileException,
        "Section with title \"cv\" is a valid Section for file "
        "\"data/parameterFileReader/param.param\", but with the current "
        "configuration it cannot be used"
    );

    for (const auto *name : {"cv", "bonds", "types"})
    {
        try
        {
            TestBeginEndReaderUtils::addPossibleSectionName(reader, name);
            FAIL() << "Expected an InternalException, nothing was thrown";
        }
        catch (const exc::InternalException &exception)
        {
            EXPECT_THAT(
                std::string{exception.what()},
                ::testing::HasSubstr(
                    "Possible section name " + std::string(name) +
                    " already exists when setting up reader for file "
                    "data/parameterFileReader/param.param!"
                )
            );
        }
    }
}

/**
 * @brief the free function builds the reader without force field and
 * non-coulomb potential if none are given, so bonded sections cannot be used
 */
TEST_F(TestParameterFileReader, readParameterFileFreeFunctionWithoutPointers)
{
    _settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    _settings.fileSettings.set_parameterFileByUser(
        "data/parameterFileReader/param.param"
    );
    EXPECT_THROW_MSG(
        input::parameterFile::readParameterFile(
            _settings,
            nullptr,
            nullptr,
            _engine->getLogOutput()
        ),
        exc::ParameterFileException,
        "Section with title \"BONDS\" is a valid Section for file "
        "\"data/parameterFileReader/param.param\", but with the current "
        "configuration it cannot be used"
    );
}
