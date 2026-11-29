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

#ifndef TESTS__INCLUDE__INPUT__TEST_TOPOLOGY_SECTION_HPP
#define TESTS__INCLUDE__INPUT__TEST_TOPOLOGY_SECTION_HPP

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>

#include "mmmdEngine.hpp"
#include "molecule.hpp"
#include "topologySection.hpp"

/**
 * @class TestTopologySection
 *
 * @brief Fixture class for testing the TopologySection class
 *
 */
class TestTopologySection : public ::testing::Test
{
   protected:
    Settings                        _settings;
    std::unique_ptr<engine::Engine> _engine;
    std::string                     _topologyFileName = "shake.top";
    std::unique_ptr<input::topology::TopologyProcessData> _data;

    void SetUp() override;

    void TearDown() override;
};

inline void TestTopologySection::SetUp()
{
    auto molecule1 = molsys::Molecule();
    auto molecule2 = molsys::Molecule();

    molsys::Atom atom1_1;
    molsys::Atom atom2_1;
    molsys::Atom atom2_2;
    molsys::Atom atom2_3;
    molsys::Atom atom2_4;

    molecule1.addAtom(std::make_shared<molsys::Atom>(atom1_1));
    molecule2.addAtom(std::make_shared<molsys::Atom>(atom2_1));
    molecule2.addAtom(std::make_shared<molsys::Atom>(atom2_2));
    molecule2.addAtom(std::make_shared<molsys::Atom>(atom2_3));
    molecule2.addAtom(std::make_shared<molsys::Atom>(atom2_4));

    // NOTE: use dummy engine for testing
    //       this is implemented by base class Engine
    //       and works therefore for all derived classes
    _engine = std::make_unique<engine::MMMDEngine>(_settings);

    _engine->get_simulationBox().addMolecule(molecule1);
    _engine->get_simulationBox().addMolecule(molecule2);

    _data = std::make_unique<input::topology::TopologyProcessData>(
        input::topology::TopologyProcessData{
            .simulationBox = _engine->get_simulationBox(),
            .constraints   = _engine->get_constraints(),
            .forceField    = *_engine->getForceField()
        }
    );
}

inline void TestTopologySection::TearDown()
{
    static_cast<void>(std::filesystem::remove(_topologyFileName));
}

#endif   // TESTS__INCLUDE__INPUT__TEST_TOPOLOGY_SECTION_HPP
