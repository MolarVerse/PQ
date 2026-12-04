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
#include "jCouplingSection.hpp"
#include "testParameterFileSection.hpp"
#include "throwWithMessage.hpp"

TEST_F(TestParameterFileSection, jCouplingSectionKeyword)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    EXPECT_EQ(section.getTitle(), "j_couplings");
}

TEST_F(TestParameterFileSection, jCouplingSectionProcessSevenElements)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    // id, J0, fc, a, b, c, phase
    std::vector<std::string> lineElements =
        {"7", "1.0", "2.0", "3.0", "4.0", "5.0", "30.0"};
    TestParameterFileSectionUtils::processSection(section, lineElements, 0);

    const auto &types = _engine->getForceField()->getJCouplTypes();
    ASSERT_EQ(types.size(), 1U);
    EXPECT_EQ(types[0].getId(), 7U);
    EXPECT_DOUBLE_EQ(types[0].getParams().J0, 1.0);
    EXPECT_DOUBLE_EQ(types[0].getParams().forceConstant, 2.0);
    EXPECT_DOUBLE_EQ(types[0].getParams().a, 3.0);
    EXPECT_DOUBLE_EQ(types[0].getParams().b, 4.0);
    EXPECT_DOUBLE_EQ(types[0].getParams().c, 5.0);
}

TEST_F(TestParameterFileSection, jCouplingSectionAcceptsZeroSymmetry)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    std::vector<std::string> lineElements =
        {"1", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "0"};
    EXPECT_NO_THROW(
        TestParameterFileSectionUtils::processSection(section, lineElements, 0)
    );
    EXPECT_EQ(_engine->getForceField()->getJCouplTypes().size(), 1U);
}

TEST_F(TestParameterFileSection, jCouplingSectionAcceptsPlusSymmetry)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    std::vector<std::string> lineElements =
        {"2", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "+"};
    EXPECT_NO_THROW(
        TestParameterFileSectionUtils::processSection(section, lineElements, 0)
    );
}

TEST_F(TestParameterFileSection, jCouplingSectionAcceptsMinusSymmetry)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    std::vector<std::string> lineElements =
        {"3", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "-"};
    EXPECT_NO_THROW(
        TestParameterFileSectionUtils::processSection(section, lineElements, 0)
    );
}

TEST_F(TestParameterFileSection, jCouplingSectionThrowsOnTooFewElements)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    std::vector<std::string> lineElements = {"1", "2", "3"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(section, lineElements, 0),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file j-coupling section at "
        "line 0 - number of elements has to be 7 or 8!"
    );
}

TEST_F(TestParameterFileSection, jCouplingSectionThrowsOnTooManyElements)
{
    input::parameterFile::JCouplingSection section{
        _settings.fileSettings.get_parameterFile(),
        *_engine->getForceField()
    };
    std::vector<std::string> lineElements =
        {"1", "0.0", "0.0", "0.0", "0.0", "0.0", "0.0", "+", "extra"};
    EXPECT_THROW_MSG(
        TestParameterFileSectionUtils::processSection(section, lineElements, 0),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file j-coupling section at "
        "line 0 - number of elements has to be 7 or 8!"
    );
}
