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

#include <string>
#include <vector>

#include "exceptions.hpp"
#include "potentialSettings.hpp"
#include "testParameterFileSection.hpp"
#include "throwWithMessage.hpp"
#include "typesSection.hpp"

/**
 * @brief test types section processing one line
 *
 */
TEST_F(TestParameterFileSection, processSectionTypes)
{
    std::vector<std::string> lineElements =
        {"1", "2", "1.0", "0", "s", "f", "0.23", "0.99"};
    input::parameterFile::TypesSection typesSection{
        _settings.fileSettings.get_parameterFile(),
        _settings.potentialSettings
    };
    size_t lineNumber = 0;
    TestParameterFileSectionUtils::processSection(
        typesSection,
        lineElements,
        lineNumber
    );
    EXPECT_EQ(_settings.potentialSettings.get_scale14Coulomb(), 0.23);
    EXPECT_EQ(_settings.potentialSettings.get_scale14VDW(), 0.99);

    lineElements = {"1", "2", "1.0", "0", "s", "f", "0.23"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(
            typesSection,
            lineElements,
            lineNumber
        ),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file types section at line 0 - "
        "number of elements has to be 8!"
    );

    lineElements = {"1", "2", "1.0", "0", "s", "f", "0.23", "1.01"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(
            typesSection,
            lineElements,
            lineNumber
        ),
        exc::ParameterFileException,
        "Wrong scaleVanDerWaals in parameter file types section at line 0 - "
        "has to be between 0 and 1!"
    );

    lineElements = {"1", "2", "1.0", "0", "s", "f", "1.23", "0.01"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(
            typesSection,
            lineElements,
            lineNumber
        ),
        exc::ParameterFileException,
        "Wrong scaleCoulomb in parameter file types section at line 0 - has to "
        "be "
        "between 0 and 1!"
    );

    lineElements = {"1", "2", "1.0", "0", "s", "f", "-0.23", "0.01"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(
            typesSection,
            lineElements,
            lineNumber
        ),
        exc::ParameterFileException,
        "Wrong scaleCoulomb in parameter file types section at line 0 - has to "
        "be "
        "between 0 and 1!"
    );

    lineElements = {"1", "2", "1.0", "0", "s", "f", "0.23", "-0.01"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(
            typesSection,
            lineElements,
            lineNumber
        ),
        exc::ParameterFileException,
        "Wrong scaleVanDerWaals in parameter file types section at line 0 - "
        "has to be between 0 and 1!"
    );
}

TEST_F(TestParameterFileSection, endedNormallyTypes)
{
    auto typesSection = input::parameterFile::TypesSection(
        _settings.fileSettings.get_parameterFile(),
        _settings.potentialSettings
    );
    ASSERT_NO_THROW(
        TestParameterFileSectionUtils::endedNormally(typesSection, true)
    );

    ASSERT_THROW_MSG(
        TestParameterFileSectionUtils::endedNormally(typesSection, false),
        exc::ParameterFileException,
        "Parameter file types section ended abnormally!"
    );
}

/**
 * @brief just a dummy test for processHeader of types section as it is not used
 *
 */
TEST_F(TestParameterFileSection, dummyHeaderTest)
{
    auto typesSection = input::parameterFile::TypesSection(
        _settings.fileSettings.get_parameterFile(),
        _settings.potentialSettings
    );
    auto lineElements = std::vector<std::string>({"dummy"});
    EXPECT_NO_THROW(
        TestParameterFileSectionUtils::processHeader(
            typesSection,
            lineElements,
            0
        )
    );
}
