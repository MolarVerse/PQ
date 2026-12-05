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

#ifndef TESTS__INCLUDE__INPUT__TEST_TOPOLOGY_READER_HPP
#define TESTS__INCLUDE__INPUT__TEST_TOPOLOGY_READER_HPP

#include <gtest/gtest.h>

#include <memory>

#include "fileSettings.hpp"
#include "mmmdEngine.hpp"
#include "molecule.hpp"
#include "topologyReader.hpp"
#include "topologySection.hpp"

/**
 * @class TestTopologyReader
 *
 * @brief Fixture class for testing the TopologyReader class
 *
 */
class TestTopologyReader : public ::testing::Test
{
   protected:
    Settings                                              _settings;
    std::unique_ptr<engine::Engine>                       _engine;
    std::unique_ptr<input::topology::TopologyReader>      _topologyReader;
    std::unique_ptr<input::topology::TopologyProcessData> _data;

    void SetUp() override;
};

inline void TestTopologyReader::SetUp()
{
    molsys::Molecule molecule1;
    molsys::Molecule molecule2;

    molsys::Atom atom1_1;
    molsys::Atom atom2_1;
    molsys::Atom atom2_2;

    molecule1.addAtom(std::make_shared<molsys::Atom>(atom1_1));
    molecule2.addAtom(std::make_shared<molsys::Atom>(atom2_1));
    molecule2.addAtom(std::make_shared<molsys::Atom>(atom2_2));

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);

    _engine->get_simulationBox().addMolecule(molecule1);
    _engine->get_simulationBox().addMolecule(molecule2);

    _settings.fileSettings.set_topologyFileByUser(
        "data/topologyReader/topology.top"
    );
    _topologyReader = std::make_unique<input::topology::TopologyReader>(
        _settings.fileSettings.get_topologyFile()
    );
    _data = std::make_unique<input::topology::TopologyProcessData>(
        _engine->get_simulationBox(),
        _engine->get_constraints(),
        *_engine->getForceField()
    );
}

#endif   // TESTS__INCLUDE__INPUT__TEST_TOPOLOGY_READER_HPP
