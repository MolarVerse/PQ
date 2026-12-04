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

#include "testParameterFileSection.hpp"

#include <gmock/gmock.h>

#include <fstream>
#include <ostream>
#include <string>
#include <vector>

#include "angleSection.hpp"
#include "bondSection.hpp"
#include "dihedralSection.hpp"
#include "exceptions.hpp"
#include "improperDihedralSection.hpp"
#include "input/common/beginEndSection.hpp"
#include "jCouplingSection.hpp"
#include "throwWithMessage.hpp"

/**
 * @brief tests full process function TODO: think of a clever way to test this
 *
 */
TEST_F(TestParameterFileSection, processParameterSection)
{
    input::parameterFile::BondSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };

    std::ofstream outputStream(_parameterFileName.c_str());

    outputStream << "bonds\n";
    outputStream << "1 2 1.0\n";
    outputStream << "         \n";
    outputStream << "2 3 1.2\n";
    outputStream << "end" << '\n' << std::flush;

    outputStream.close();

    auto         lineElements = std::vector{std::string("")};
    std::fstream file(_parameterFileName.c_str());
    getline(file, lineElements[0]);

    size_t lineNumber = 1;

    EXPECT_NO_THROW(section.process(lineElements, lineNumber, file));

    EXPECT_EQ(lineNumber, 5);
}

/**
 * @brief the header of a regular section has to match the title of the
 * section (case and dash insensitive)
 */
TEST_F(TestParameterFileSection, processHeaderTitleMatches)
{
    input::parameterFile::BondSection bondSection{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };

    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(bondSection, {"bonds"}, 1)
    );
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(bondSection, {"BONDS"}, 1)
    );

    input::parameterFile::JCouplingSection jCouplingSection{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    EXPECT_NO_THROW(
        TestBeginEndSectionUtils::processHeader(
            jCouplingSection,
            {"J-Couplings"},
            1
        )
    );
}

/**
 * @brief a wrong or missing header keyword throws for every regular section
 */
TEST_F(TestParameterFileSection, processHeaderWrongTitle)
{
    const auto fileName = _settings.fileSettings.get_parameterFile();

    input::parameterFile::BondSection bondSection{
        fileName,
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(bondSection, {"angles"}, 3),
        exc::ParameterFileException,
        "Expected section bonds not found at line 3 in file " + fileName + "!"
    );
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(bondSection, {}, 4),
        exc::ParameterFileException,
        "Expected section bonds not found at line 4 in file " + fileName + "!"
    );

    input::parameterFile::AngleSection angleSection{
        fileName,
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(angleSection, {"bonds"}, 1),
        exc::ParameterFileException,
        "Expected section angles not found at line 1 in file " + fileName + "!"
    );

    input::parameterFile::DihedralSection dihedralSection{
        fileName,
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(
            dihedralSection,
            {"impropers"},
            1
        ),
        exc::ParameterFileException,
        "Expected section dihedrals not found at line 1 in file " + fileName +
            "!"
    );

    input::parameterFile::ImproperDihedralSection improperSection{
        fileName,
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(
            improperSection,
            {"dihedrals"},
            1
        ),
        exc::ParameterFileException,
        "Expected section impropers not found at line 1 in file " + fileName +
            "!"
    );

    input::parameterFile::JCouplingSection jCouplingSection{
        fileName,
        *_engine->getForceField()
    };
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processHeader(jCouplingSection, {"bonds"}, 1),
        exc::ParameterFileException,
        "Expected section j_couplings not found at line 1 in file " + fileName +
            "!"
    );
}

/**
 * @brief the titles of the sections as used by the reader
 */
TEST_F(TestParameterFileSection, sectionTitles)
{
    const auto fileName   = _settings.fileSettings.get_parameterFile();
    auto      &forceField = *_engine->getForceField();

    EXPECT_EQ(
        input::parameterFile::BondSection(fileName, forceField).getTitle(),
        input::parameterFile::BondSection::getTitleStatic()
    );
    EXPECT_EQ(input::parameterFile::BondSection::getTitleStatic(), "bonds");
    EXPECT_EQ(input::parameterFile::AngleSection::getTitleStatic(), "angles");
    EXPECT_EQ(
        input::parameterFile::DihedralSection::getTitleStatic(),
        "dihedrals"
    );
    EXPECT_EQ(
        input::parameterFile::ImproperDihedralSection::getTitleStatic(),
        "impropers"
    );
    EXPECT_EQ(
        input::parameterFile::JCouplingSection::getTitleStatic(),
        "j_couplings"
    );
}
