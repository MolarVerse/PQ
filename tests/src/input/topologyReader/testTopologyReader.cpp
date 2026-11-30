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

#include "testTopologyReader.hpp"

#include <memory>

#include "constraintSettings.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "throwWithMessage.hpp"
#include "topologyReader.hpp"

/**
 * @brief tests isNeeded function
 *
 * @return true if shake is enabled
 * @return true if forceField is enabled
 * @return false
 */
TEST_F(TestTopologyReader, isNeeded)
{
    Settings settings;
    EXPECT_FALSE(input::topology::isNeeded(settings));

    settings.constraintSettings.activateShakeByUser();
    EXPECT_TRUE(input::topology::isNeeded(settings));

    settings.constraintSettings.deactivateShakeByUser();
    settings.forceFieldSettings.set_typeByUser(ForceFieldType::ON);
    EXPECT_TRUE(input::topology::isNeeded(settings));
}

/**
 * @brief tests determineSection function
 *
 */
TEST_F(TestTopologyReader, determineSection)
{
    EXPECT_NO_THROW(
        [[maybe_unused]] const auto dummy =
            _topologyReader->determineSection({"shake"})
    );
    EXPECT_THROW_MSG(
        const auto _ = _topologyReader->determineSection({"unknown"}),
        exc::TopologyException,
        "Unknown or already parsed keyword \"unknown\" in topology file"
    );
}

/**
 * @brief tests reading a topology file
 */
TEST_F(TestTopologyReader, read)
{
    EXPECT_NO_THROW(_topologyReader->read(*_data));

    _settings.constraintSettings.activateShakeByUser();
    const auto topologyReader = input::topology::TopologyReader(
        _settings.fileSettings.get_topologyFile()
    );
    EXPECT_NO_THROW(_topologyReader->read(*_data));

    _settings.fileSettings = FileSettings{};
    EXPECT_THROW_MSG(
        input::topology::readTopologyFile(
            _settings,
            *_data,
            _engine->getLogOutput()
        ),
        exc::InputFileException,
        "Topology file needed for requested simulation setup"
    );
}

/**
 * @brief tests the readTopologyFile function
 *
 * @note this test does not check any logic, but it is here for completeness
 */
TEST_F(TestTopologyReader, readTopologyFile)
{
    _settings.fileSettings.set_topologyFileByUser("topology.top");
    input::topology::readTopologyFile(
        _settings,
        *_data,
        _engine->getLogOutput()
    );
}
