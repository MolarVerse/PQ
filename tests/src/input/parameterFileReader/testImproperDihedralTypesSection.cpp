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

#include "engine.hpp"
#include "exceptions.hpp"
#include "improperDihedralSection.hpp"
#include "testBeginEnd.hpp"
#include "testParameterFileSection.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief test bonds section processing one line
 *
 */
TEST_F(TestParameterFileSection, processSectionImproperDihedral)
{
    std::vector<std::string> lineElements = {"0", "1.22", "234.3", "324.3"};
    input::parameterFile::ImproperDihedralSection improperDihedralSection(
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    );
    TestBeginEndSectionUtils::processSection(
        improperDihedralSection,
        lineElements,
        0
    );

    const auto &improperDihedralTypes =
        _engine->getForceField()->getImproperTypes();

    EXPECT_EQ(improperDihedralTypes.size(), 1);
    EXPECT_EQ(improperDihedralTypes[0].getId(), DihedralId{0});
    EXPECT_EQ(
        improperDihedralTypes[0].getParams().forceConstant,
        1.22 * kcal_per_mol
    );
    EXPECT_EQ(improperDihedralTypes[0].getParams().frequency, 234.3);
    EXPECT_EQ(
        improperDihedralTypes[0].getParams().phaseShift,
        (324.3 * deg).in(rad)
    );

    lineElements = {"1", "2", "1.0", "0", "2"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            improperDihedralSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file improper section at line "
        "0 - number of elements has to be 4!"
    );

    lineElements = {"1", "2", "-1.0", "3"};
    EXPECT_THROW_MSG(
        TestBeginEndSectionUtils::processSection(
            improperDihedralSection,
            lineElements,
            0
        ),
        exc::ParameterFileException,
        "Parameter file improper section at line 0 - periodicity has to be "
        "positive!"
    );
}

TEST_F(TestParameterFileSection, endedNormallyDihedral)
{
    auto improperDihedralSection =
        input::parameterFile::ImproperDihedralSection(
            _settings.fileSettings.get_parameterFile(),
            *_engine->getForceField()
        );
    ASSERT_NO_THROW(
        TestBeginEndSectionUtils::endedNormally(improperDihedralSection, true)
    );

    ASSERT_THROW_MSG(
        TestBeginEndSectionUtils::endedNormally(improperDihedralSection, false),
        exc::ParameterFileException,
        "Section impropers section ended abnormally in file " +
            _settings.fileSettings.get_parameterFile() + "!"
    );
}
