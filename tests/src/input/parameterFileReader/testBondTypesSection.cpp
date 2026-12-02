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

#include "bondSection.hpp"
#include "engine.hpp"
#include "exceptions.hpp"
#include "testParameterFileSection.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief test bonds section processing one line
 *
 */
TEST_F(TestParameterFileSection, processSectionBonds)
{
    std::vector<std::string>          lineElements = {"0", "1.22", "234.3"};
    input::parameterFile::BondSection bondSection;
    bondSection.processSection(lineElements, 0, *_processData);
    const auto &bondTypes = _engine->getForceField()->getBondTypes();
    EXPECT_EQ(bondTypes.size(), 1);
    EXPECT_EQ(bondTypes[0].getId(), BondId{0});
    EXPECT_EQ(bondTypes[0].getParams().equilibrium, 1.22 * angstrom);
    EXPECT_EQ(
        bondTypes[0].getParams().forceConstant,
        234.3 * kcal_per_mol / angstrom / angstrom
    );

    lineElements = {"1", "2", "1.0", "0"};
    EXPECT_THROW_MSG(
        bondSection.processSection(lineElements, 0, *_processData),
        exc::ParameterFileException,
        "Wrong number of arguments in parameter file bond section at line 0 - "
        "number of elements has to be 3!"
    );

    lineElements = {"1", "-2", "1.0"};
    EXPECT_THROW_MSG(
        bondSection.processSection(lineElements, 0, *_processData),
        exc::ParameterFileException,
        "Parameter file bond section at line 0 - equilibrium distance has to "
        "be positive!"
    );
}

TEST_F(TestParameterFileSection, endedNormallyBonds)
{
    auto bondSection = input::parameterFile::BondSection();
    ASSERT_NO_THROW(bondSection.endedNormally(true));

    ASSERT_THROW_MSG(
        bondSection.endedNormally(false),
        exc::ParameterFileException,
        "Parameter file bonds section ended abnormally!"
    );
}
