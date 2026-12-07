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

#include <cstddef>

#include "engine.hpp"
#include "enums/potential.hpp"
#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "moldescriptorReader.hpp"
#include "moleculeType.hpp"
#include "simulationBox.hpp"
#include "testMoldesctripotReader.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

/**
 * @brief tests constructor of input::molDescriptor::MoldescriptorReader
 *
 */
TEST_F(TestMoldescriptorReader, constructor)
{
    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptor.dat"
    );
    ASSERT_NO_THROW(
        input::molDescriptor::MoldescriptorReader reader(
            _settings->fileSettings.get_molDescriptorFile()
        )
    );
}

/**
 * @brief tests if line entry has at least 2 elements
 *
 */
TEST_F(TestMoldescriptorReader, argumentsInMoldescriptor)
{
    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithOneWordLine.dat"
    );
    const auto                                engine = _makeEngine(*_settings);
    input::molDescriptor::MoldescriptorReader reader(
        _settings->fileSettings.get_molDescriptorFile()
    );
    ASSERT_THROW_MSG(
        reader.read(
            engine->get_simulationBox(),
            _settings->forceFieldSettings.isNonCoulombicActive()
        ),
        exc::MolDescriptorException,
        "Error in moldescriptor file at line 1"
    );
}

/**
 * @brief tests number of entries for molecule section in moldescriptor
 *
 */
TEST_F(TestMoldescriptorReader, argumentsInMoleculeSection)
{
    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithErrorInAtomArguments.dat"
    );
    const auto                                engine = _makeEngine(*_settings);
    input::molDescriptor::MoldescriptorReader reader(
        _settings->fileSettings.get_molDescriptorFile()
    );
    ASSERT_THROW_MSG(
        reader.read(
            engine->get_simulationBox(),
            _settings->forceFieldSettings.isNonCoulombicActive()
        ),
        exc::MolDescriptorException,
        "Atom line in moldescriptor file at line 4 has to have 3 or 4 elements"
    );

    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithErrorInAtomArguments2.dat"
    );
    const auto                                engine2 = _makeEngine(*_settings);
    input::molDescriptor::MoldescriptorReader reader2(
        _settings->fileSettings.get_molDescriptorFile()
    );
    ASSERT_THROW_MSG(
        reader2.read(
            engine2->get_simulationBox(),
            _settings->forceFieldSettings.isNonCoulombicActive()
        ),
        exc::MolDescriptorException,
        "Atom line in moldescriptor file at line 5 has to have 3 or 4 elements"
    );

    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithErrorInMolArguments.dat"
    );
    const auto                                engine3 = _makeEngine(*_settings);
    input::molDescriptor::MoldescriptorReader reader3(
        _settings->fileSettings.get_molDescriptorFile()
    );
    ASSERT_THROW_MSG(
        reader3.read(
            engine3->get_simulationBox(),
            _settings->forceFieldSettings.isNonCoulombicActive()
        ),
        exc::MolDescriptorException,
        "Not enough arguments in moldescriptor file at line 3"
    );
}

/**
 * @brief test reading of moldescriptor.dat
 *
 */
TEST_F(TestMoldescriptorReader, moldescriptorReader)
{
    _settings->fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    const auto                                engine = _makeEngine(*_settings);
    input::molDescriptor::MoldescriptorReader reader(
        _settings->fileSettings.get_molDescriptorFile()
    );
    ASSERT_NO_THROW(reader.read(
        engine->get_simulationBox(),
        _settings->forceFieldSettings.isNonCoulombicActive()
    ));
}

/**
 * @brief test reading of special types
 *
 */
TEST_F(TestMoldescriptorReader, specialTypes)
{
    auto engine = _makeEngine(*_settings);
    ASSERT_EQ(engine->get_simulationBox().get_waterType(), std::nullopt);
    _settings->fileSettings.set_molDescriptorFileByUser(
        "examples/setup/moldescriptor.dat"
    );
    input::molDescriptor::readMolDescriptor(
        engine->get_simulationBox(),
        *_settings,
        engine->getLogOutput()
    );
    ASSERT_EQ(engine->get_simulationBox().get_waterType(), MolType{1});
    ASSERT_EQ(engine->get_simulationBox().get_ammoniaType(), MolType{2});
}

/**
 * @brief tests if there are to many atoms per moltype
 *
 */
TEST_F(TestMoldescriptorReader, toManyAtomsPerMoltype)
{
    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorTooManyAtomsPerMoltype.dat"
    );
    const auto                                engine = _makeEngine(*_settings);
    input::molDescriptor::MoldescriptorReader reader2(
        _settings->fileSettings.get_molDescriptorFile()
    );
    ASSERT_THROW_MSG(
        reader2.read(
            engine->get_simulationBox(),
            _settings->forceFieldSettings.isNonCoulombicActive()
        ),
        exc::MolDescriptorException,
        "Error reading of moldescriptor stopped before last molecule was "
        "finished"
    );
}

/**
 * @brief tests if non coulombic force field is activated but no global can der
 * Waals parameter given
 *
 */
TEST_F(TestMoldescriptorReader, globalVdwTypes)
{
    _settings->forceFieldSettings.set_typeByUser(ForceFieldType::ON);

    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptor_withGlobalVdwTypes.dat"
    );
    EXPECT_NO_THROW(
        input::molDescriptor::readMolDescriptor(
            _makeEngine(*_settings)->get_simulationBox(),
            *_settings,
            _makeEngine(*_settings)->getLogOutput()
        )
    );

    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptor_withMissingGlobalVdwTypes.dat"
    );
    EXPECT_THROW_MSG(
        input::molDescriptor::readMolDescriptor(
            _makeEngine(*_settings)->get_simulationBox(),
            *_settings,
            _makeEngine(*_settings)->getLogOutput()
        ),
        exc::MolDescriptorException,
        "Error in moldescriptor file at line 6 - force field noncoulombics is "
        "activated but no global van der Waals "
        "parameter given"
    );
}

/**
 * @brief tests the optional QM reference energy line of a molecule
 *
 */
TEST_F(TestMoldescriptorReader, qmReferenceEnergy)
{
    auto engine = _makeEngine(*_settings);
    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithQMReferenceEnergy.dat"
    );
    input::molDescriptor::readMolDescriptor(
        engine->get_simulationBox(),
        *_settings,
        engine->getLogOutput()
    );

    auto &simBox = engine->get_simulationBox();
    EXPECT_DOUBLE_EQ(
        simBox.findMoleculeType(MolType{1})
            .getQMReferenceEnergy()
            .numerical_value_in(kcal_per_mol),
        -2554.71
    );
    EXPECT_EQ(
        simBox.findMoleculeType(MolType{1}).getNumberOfAtoms(),
        size_t{3}
    );
    EXPECT_DOUBLE_EQ(
        simBox.findMoleculeType(MolType{2})
            .getQMReferenceEnergy()
            .numerical_value_in(kcal_per_mol),
        0.0
    );
    EXPECT_TRUE(simBox.findMoleculeType(MolType{2}).hasQMReferenceEnergy());

    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithInvalidQMReferenceEnergy.dat"
    );
    EXPECT_THROW_MSG(
        input::molDescriptor::readMolDescriptor(
            _makeEngine(*_settings)->get_simulationBox(),
            *_settings,
            _makeEngine(*_settings)->getLogOutput()
        ),
        exc::MolDescriptorException,
        "Invalid QM reference energy line in moldescriptor file at line 3 - "
        "expected \"qm_reference_energy <energy>\""
    );

    _settings->fileSettings.set_molDescriptorFileByUser(
        "data/moldescriptorReader/moldescriptorWithMissingQMReferenceEnergy.dat"
    );
    EXPECT_THROW_MSG(
        input::molDescriptor::readMolDescriptor(
            _makeEngine(*_settings)->get_simulationBox(),
            *_settings,
            _makeEngine(*_settings)->getLogOutput()
        ),
        exc::MolDescriptorException,
        "Moltype K has no qm_reference_energy line - once one moltype has a "
        "QM reference energy, every moltype needs one"
    );
}
