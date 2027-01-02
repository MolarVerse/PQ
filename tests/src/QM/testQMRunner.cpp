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

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "atom.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "qmRunner.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vectorNear.hpp"
#include "virial.hpp"

class FakeQMRunner : public QM::QMRunner
{
   public:
    std::array<Force3D, 3> forces{};
    std::vector<Pos3D>     sentPositions;
    bool                   stress      = false;
    molsys::Periodicity    periodicity = molsys::Periodicity::NON_PERIODIC;

    using QM::QMRunner::QMRunner;

    void run(
        molsys::SimulationBox &simulationBox,
        physicalData::PhysicalData & /*physicalData*/,
        molsys::Periodicity per,
        const FileSettings & /*fileSettings*/,
        const HybridSettings & /*hybridSettings*/
    ) override;

    [[nodiscard]] bool hasStress() const override;
};

void FakeQMRunner::run(
    molsys::SimulationBox &simulationBox,
    physicalData::PhysicalData & /*physicalData*/,
    molsys::Periodicity per,
    const FileSettings & /*fileSettings*/,
    const HybridSettings & /*hybridSettings*/
)
{
    periodicity = per;
    sentPositions.clear();

    std::size_t index = 0;
    for (auto &atom : simulationBox.getActiveAtoms())
    {
        sentPositions.push_back(atom.get_position());
        atom.set_force(forces.at(index));
        ++index;
    }
}

bool FakeQMRunner::hasStress() const { return stress; }

class TestQMRunner : public testing::Test
{
   protected:
    Settings                      _settings;
    molsys::SimulationBox         _simulationBox;
    physicalData::PhysicalData    _physicalData;
    std::unique_ptr<FakeQMRunner> _runner;

    void SetUp() override;

    static void _addAtoms(
        molsys::SimulationBox &simulationBox,
        const linalg::Vec3D   &shift
    );
    static std::vector<Pos3D> _addWater(
        molsys::SimulationBox &simulationBox,
        const linalg::Vec3D   &shift
    );
    void _runQM(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData
    );
};

void TestQMRunner::SetUp()
{
    _runner = std::make_unique<FakeQMRunner>(_settings.qmSettings);

    // net force zero, as for a converged QM calculation
    _runner->forces = {
        Force3D{linalg::Vec3D{0.4, -1.0, 0.3} * kcal_per_mol / angstrom},
        Force3D{linalg::Vec3D{-0.1, 0.6, 0.5} * kcal_per_mol / angstrom},
        Force3D{linalg::Vec3D{-0.3, 0.4, -0.8} * kcal_per_mol / angstrom}
    };
}

void TestQMRunner::_addAtoms(
    molsys::SimulationBox &simulationBox,
    const linalg::Vec3D   &shift
)
{
    const auto positions = std::array{
        linalg::Vec3D{0.0, 0.0, 0.0},
        linalg::Vec3D{1.0, 0.5, -0.2},
        linalg::Vec3D{-0.3, 1.2, 0.7}
    };

    std::vector<molsys::Atom> atoms(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index)
        atoms[index].set_position((positions.at(index) + shift) * angstrom);

    simulationBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}}, .atoms = atoms}
    );
}

/**
 * @brief adds one water molecule in a 10 Angstrom box, wrapped atom by atom
 *
 * @return the positions before wrapping
 */
std::vector<Pos3D> TestQMRunner::_addWater(
    molsys::SimulationBox &simulationBox,
    const linalg::Vec3D   &shift
)
{
    simulationBox.setBox(
        molsys::OrthorhombicBox{
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        },
        false
    );

    const auto positions = std::array{
        linalg::Vec3D{0.0, 0.0, 0.0},
        linalg::Vec3D{0.757, 0.586, 0.0},
        linalg::Vec3D{-0.757, 0.586, 0.0}
    };

    std::vector<Pos3D>        unwrapped;
    std::vector<molsys::Atom> atoms(positions.size());
    for (std::size_t index = 0; index < positions.size(); ++index)
    {
        Pos3D wrapped = (positions.at(index) + shift) * angstrom;
        unwrapped.push_back(wrapped);
        simulationBox.applyPBC(wrapped);
        atoms[index].set_position(wrapped);
    }
    simulationBox.addMolecule(
        {.molecule = molsys::Molecule{MolType{0}}, .atoms = atoms}
    );

    return unwrapped;
}

void TestQMRunner::_runQM(
    molsys::SimulationBox      &simulationBox,
    physicalData::PhysicalData &physicalData
)
{
    QM::QMRunner &runner = *_runner;
    runner.run(
        simulationBox,
        physicalData,
        _settings.fileSettings,
        _settings.hybridSettings
    );
}

TEST_F(TestQMRunner, runWithoutStressAddsTheVirialFromPositionsAndForces)
{
    _addAtoms(_simulationBox, linalg::Vec3D{0.0, 0.0, 0.0});
    _runQM(_simulationBox, _physicalData);

    // sum over atoms of r_i * F_j, not symmetric for these forces
    const auto expected = std::array<std::array<double, 3>, 3>{
        {{-0.01, 0.48, 0.74}, {-0.41, 0.78, -0.71}, {-0.19, 0.16, -0.66}}
    };

    const auto &virial = _physicalData.get_virial();
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                virial[row][col].numerical_value_in(kcal_per_mol),
                expected.at(row).at(col),
                1e-12
            );
        }
    }
    EXPECT_EQ(_runner->periodicity, molsys::Periodicity::XYZ);
}

TEST_F(TestQMRunner, runWithoutStressGivesTheQMMMVirial)
{
    _addAtoms(_simulationBox, linalg::Vec3D{0.0, 0.0, 0.0});
    _runQM(_simulationBox, _physicalData);

    EXPECT_EQ(
        _physicalData.get_virial(),
        virial::calculateQMVirial(_simulationBox)
    );
}

TEST_F(TestQMRunner, runWithoutStressVirialIsTranslationInvariant)
{
    _addAtoms(_simulationBox, linalg::Vec3D{0.0, 0.0, 0.0});
    _runQM(_simulationBox, _physicalData);

    molsys::SimulationBox      shiftedBox;
    physicalData::PhysicalData shiftedData;
    _addAtoms(shiftedBox, linalg::Vec3D{5.0, -3.0, 12.0});
    _runQM(shiftedBox, shiftedData);

    const auto &reference = _physicalData.get_virial();
    const auto &shifted   = shiftedData.get_virial();
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                shifted[row][col].numerical_value_in(kcal_per_mol),
                reference[row][col].numerical_value_in(kcal_per_mol),
                1e-12
            );
        }
    }
}

TEST_F(TestQMRunner, runWithStressLeavesTheVirialToTheRunner)
{
    _runner->stress = true;
    _addAtoms(_simulationBox, linalg::Vec3D{0.0, 0.0, 0.0});
    _runQM(_simulationBox, _physicalData);

    EXPECT_EQ(_physicalData.get_virial(), VirialPerMol::zero());
}

TEST_F(TestQMRunner, runWithoutStressSendsASplitMoleculeWhole)
{
    const auto unsplit =
        _addWater(_simulationBox, linalg::Vec3D{4.6, 0.0, 0.0});

    std::vector<Pos3D> wrapped;
    for (const auto &atom : _simulationBox.getActiveAtoms())
    {
        wrapped.push_back(atom.get_position());
    }
    ASSERT_LT(wrapped.at(1).numerical_value_in(angstrom)[0], 0.0);

    _runQM(_simulationBox, _physicalData);

    ASSERT_EQ(_runner->sentPositions.size(), unsplit.size());
    for (std::size_t index = 0; index < unsplit.size(); ++index)
    {
        EXPECT_VECTOR_NEAR(
            _runner->sentPositions.at(index).numerical_value_in(angstrom),
            unsplit.at(index).numerical_value_in(angstrom),
            1e-12
        );
        EXPECT_EQ(
            _simulationBox.get_atoms(GlobalAtomIndex{index}).get_position(),
            wrapped.at(index)
        );
        EXPECT_EQ(
            _simulationBox.get_atoms(GlobalAtomIndex{index}).get_force(),
            _runner->forces.at(index)
        );
    }
}

TEST_F(TestQMRunner, runWithoutStressVirialIsTheSameForASplitMolecule)
{
    _addWater(_simulationBox, linalg::Vec3D{0.0, 0.0, 0.0});
    _runQM(_simulationBox, _physicalData);

    molsys::SimulationBox      splitBox;
    physicalData::PhysicalData splitData;
    _addWater(splitBox, linalg::Vec3D{4.6, -2.0, 4.8});
    _runQM(splitBox, splitData);

    const auto &reference = _physicalData.get_virial();
    const auto &split     = splitData.get_virial();
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t col = 0; col < 3; ++col)
        {
            EXPECT_NEAR(
                split[row][col].numerical_value_in(kcal_per_mol),
                reference[row][col].numerical_value_in(kcal_per_mol),
                1e-12
            );
        }
    }
}

TEST_F(TestQMRunner, runWithStressSendsWrappedPositions)
{
    _runner->stress = true;
    _addWater(_simulationBox, linalg::Vec3D{4.6, 0.0, 0.0});

    std::vector<Pos3D> wrapped;
    for (const auto &atom : _simulationBox.getActiveAtoms())
    {
        wrapped.push_back(atom.get_position());
    }

    _runQM(_simulationBox, _physicalData);

    EXPECT_EQ(_runner->sentPositions, wrapped);
}
