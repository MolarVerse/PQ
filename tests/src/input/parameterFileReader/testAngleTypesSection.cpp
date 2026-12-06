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

#include "angleSection.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "testBeginEnd.hpp"
#include "testParameterFileSection.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief test bonds section processing one line
 *
 */
TEST_F(TestParameterFileSection, processSectionAngle)
{
    std::vector<std::string>           lineElements = {"0", "1.22", "234.3"};
    input::parameterFile::AngleSection angleSection{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    TestBeginEndSectionUtils::processSection(angleSection, lineElements, 0);

    const auto &angleTypes = _engine->getForceField()->getAngleTypes();

    EXPECT_EQ(angleTypes.size(), 1);
    EXPECT_EQ(angleTypes[0].getId(), AngleId{0});
    EXPECT_EQ(angleTypes[0].getParams().equilibrium, 1.22 * deg);
    EXPECT_EQ(
        angleTypes[0].getParams().forceConstant,
        234.3 * kcal_per_mol / rad / rad
    );

    lineElements = {"1", "2", "1.0", "0"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(angleSection, lineElements, 0),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file angle section at line 0 - "
        "number of elements has to be 3!"
    );
}

TEST_F(TestParameterFileSection, endedNormallyAngle)
{
    auto angleSection = input::parameterFile::AngleSection(
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    );
    ASSERT_NO_THROW(
        TestBeginEndSectionUtils::endedNormally(angleSection, true)
    );

    ASSERT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(angleSection, false),
        exc::ParameterFileException,
        "Section angles section ended abnormally in file " +
            _settings.fileSettings.get_parameterFile() + "!"
    );
}
