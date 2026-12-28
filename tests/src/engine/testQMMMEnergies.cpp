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
#include <unordered_set>

#include "exceptions.hpp"
#include "mdEngine.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "physicalData.hpp"
#include "qmCapableEngine.hpp"
#include "qmmmMDEngine.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

class QMMMEnergiesTest : public ::testing::Test
{
   protected:
    molsys::SimulationBox      _simulationBox;
    physicalData::PhysicalData _physicalData;

    static void _scaleAndAccumulate(engine::QMMMMDEngine &engine, double smF);

    static void _moveEnergies(engine::QMMMMDEngine &engine);

    static void _calculateReference(engine::QMMMMDEngine &engine);

    static std::unordered_set<size_t> _inactiveSet(
        size_t bits,
        size_t nMolecules
    );

    static size_t _numberOfConfigurations(size_t nMolecules);

    static physicalData::PhysicalData _getPhysicalData(
        engine::QMMMMDEngine &engine
    );
};

void QMMMEnergiesTest::_scaleAndAccumulate(
    engine::QMMMMDEngine &engine,
    double                smF
)
{
    engine._scaleAndAccumulateEnergies(smF);
}

void QMMMEnergiesTest::_moveEnergies(engine::QMMMMDEngine &engine)
{
    engine._moveEnergiesToPhysicalData();
}

void QMMMEnergiesTest::_calculateReference(engine::QMMMMDEngine &engine)
{
    engine._calculateQMReferenceEnergy();
}

std::unordered_set<size_t> QMMMEnergiesTest::_inactiveSet(
    size_t bits,
    size_t nMolecules
)
{
    return engine::QMMMMDEngine::_generateInactiveSmoothingMoleculeSet(
        bits,
        nMolecules
    );
}

size_t QMMMEnergiesTest::_numberOfConfigurations(size_t nMolecules)
{
    return engine::QMMMMDEngine::_numberOfSmoothingConfigurations(nMolecules);
}

physicalData::PhysicalData QMMMEnergiesTest::_getPhysicalData(
    engine::QMMMMDEngine &engine
)
{
    return *engine._get_physicalData();
}

TEST_F(QMMMEnergiesTest, exactSmoothingCountsIntraEnergyOnce)
{
    Settings                    settings;
    engine::EngineData          engineData{settings};
    engine::MDEngineData        mdEngineData{settings};
    engine::QMCapableEngineData qmCapableEngineData;

    engineData.physicalData->resetEnergies();
    engineData.physicalData->addCoulombEnergy(10.0 * kcal_per_mol);
    engineData.physicalData->addIntraCoulombEnergy(1.0 * kcal_per_mol);
    engineData.physicalData->addNonCoulombEnergy(20.0 * kcal_per_mol);
    engineData.physicalData->addIntraNonCoulombEnergy(2.0 * kcal_per_mol);
    engineData.physicalData->set_qmReferenceEnergy(-4.0 * kcal_per_mol);

    ASSERT_DOUBLE_EQ(
        engineData.physicalData->get_coulombEnergy().numerical_value_in(
            kcal_per_mol
        ),
        11.0
    );
    ASSERT_DOUBLE_EQ(
        engineData.physicalData->get_nonCoulombEnergy().numerical_value_in(
            kcal_per_mol
        ),
        22.0
    );

    engine::QMMMMDEngine engine{
        settings,
        engineData,
        mdEngineData,
        qmCapableEngineData
    };

    _scaleAndAccumulate(engine, 0.5);
    _scaleAndAccumulate(engine, 0.5);
    _moveEnergies(engine);

    auto physicalData = _getPhysicalData(engine);

    EXPECT_DOUBLE_EQ(
        physicalData.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        11.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        22.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.get_intraCoulombEnergy().numerical_value_in(kcal_per_mol),
        1.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.get_intraNonCoulombEnergy().numerical_value_in(
            kcal_per_mol
        ),
        2.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.get_qmReferenceEnergy().numerical_value_in(kcal_per_mol),
        -4.0
    );
}

TEST_F(QMMMEnergiesTest, exactSmoothingHandlesMoleculeIndicesAbove31)
{
    EXPECT_EQ(
        _inactiveSet(size_t{1} << 40U, 41),
        std::unordered_set<size_t>{40}
    );
    EXPECT_EQ(_inactiveSet(0b101, 3), (std::unordered_set<size_t>{0, 2}));

    EXPECT_EQ(_numberOfConfigurations(0), size_t{1});
    EXPECT_EQ(_numberOfConfigurations(40), size_t{1} << 40U);
    EXPECT_THROW_MSG(
        static_cast<void>(_numberOfConfigurations(64)),
        exc::HybridMDEngineException,
        "Exact smoothing supports at most 63 smoothing molecules, found 64"
    );
}

TEST_F(QMMMEnergiesTest, sumsReferenceEnergiesOfActiveMolecules)
{
    Settings                    settings;
    engine::EngineData          engineData{settings};
    engine::MDEngineData        mdEngineData{settings};
    engine::QMCapableEngineData qmCapableEngineData;

    auto water = molsys::MoleculeType{MolType{1}};
    water.setQMReferenceEnergy(-10.0 * kcal_per_mol);
    auto ion = molsys::MoleculeType{MolType{2}};
    ion.setQMReferenceEnergy(3.0 * kcal_per_mol);

    auto &simBox = *engineData.simulationBox;
    simBox.add_moleculeTypes(water);
    simBox.add_moleculeTypes(ion);

    auto inactiveWater = molsys::Molecule{MolType{1}};

    simBox.addMolecule({.molecule = molsys::Molecule{MolType{1}}, .atoms = {}});
    simBox.addMolecule({.molecule = molsys::Molecule{MolType{1}}, .atoms = {}});
    simBox.addMolecule({.molecule = inactiveWater, .atoms = {}});
    simBox.getMolView(MoleculeIndex{simBox.getNumberOfMolecules() - 1})
        .deactivateMolecule();
    simBox.addMolecule({.molecule = molsys::Molecule{MolType{2}}, .atoms = {}});
    simBox.addMolecule({.molecule = molsys::Molecule{MolType{0}}, .atoms = {}});

    engineData.physicalData->set_qmEnergy(100.0 * kcal_per_mol);

    engine::QMMMMDEngine engine{
        settings,
        engineData,
        mdEngineData,
        qmCapableEngineData
    };
    _calculateReference(engine);

    auto physicalData = _getPhysicalData(engine);

    // 2 * -10 + 3; inactive and moltype-0 molecules add nothing
    EXPECT_DOUBLE_EQ(
        physicalData.get_qmEnergy().numerical_value_in(kcal_per_mol),
        100.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.get_qmReferenceEnergy().numerical_value_in(kcal_per_mol),
        -17.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.getTotalEnergy().numerical_value_in(kcal_per_mol),
        117.0
    );
}
