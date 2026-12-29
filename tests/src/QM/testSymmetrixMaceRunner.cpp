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

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "exceptions.hpp"
#include "hybridSettings.hpp"
#include "physicalData.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "symmetrixEvaluator.hpp"
#include "symmetrixMaceRunner.hpp"
#include "throwWithMessage.hpp"
#include "triclinicBox.hpp"
#include "units/units.hpp"

class FakeEvaluator : public QM::symmetrix::Evaluator
{
   public:
    std::vector<double>   positions;
    std::vector<int>      atomicNumbers;
    std::array<double, 9> cell{};
    std::array<bool, 3>   periodic{};
    bool                  fail = false;

    double compute(
        int           nAtoms,
        const double *coordinates,
        const int    *numbers,
        const double *cellVectors,
        const bool   *pbc,
        double       *forces,
        double       *virial,
        double       *energies
    ) override;
};

double FakeEvaluator::compute(
    int           nAtoms,
    const double *coordinates,
    const int    *numbers,
    const double *cellVectors,
    const bool   *pbc,
    double       *forces,
    double       *virial,
    double * /*energies*/
)
{
    if (fail)
    {
        throw std::runtime_error("fake failure");
    }

    const auto count      = static_cast<std::size_t>(nAtoms);
    const auto xyz        = std::span(coordinates, 3 * count);
    const auto numberSpan = std::span(numbers, count);
    positions.assign(xyz.begin(), xyz.end());
    atomicNumbers.assign(numberSpan.begin(), numberSpan.end());
    std::ranges::copy(std::span(cellVectors, 9), cell.begin());
    std::ranges::copy(std::span(pbc, 3), periodic.begin());

    // the two atoms of the fixture: x1, y1, z1, x2, y2, z2
    std::ranges::copy(std::array{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, forces);

    // xx, yy, zz, xy, xz, yz
    std::ranges::copy(std::array{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, virial);

    return 2.0;
}

class TestSymmetrixMaceRunner : public ::testing::Test
{
   protected:
    Settings                                 _settings;
    HybridSettings                           _hybridSettings;
    molsys::SimulationBox                    _simulationBox;
    physicalData::PhysicalData               _physicalData;
    std::unique_ptr<QM::SymmetrixMaceRunner> _runner;
    FakeEvaluator                           *_evaluator = nullptr;

    void SetUp() override;
    void _run();
};

void TestSymmetrixMaceRunner::SetUp()
{
    // a triclinic box shows if the lattice vectors are passed as rows
    const molsys::TriclinicBox box{
        {10.0 * angstrom, 12.0 * angstrom, 14.0 * angstrom},
        linalg::Vec3D{90.0, 90.0, 60.0} * deg,
        false
    };
    _simulationBox.setBox(box, false);

    for (const auto number : {1UZ, 8UZ})
    {
        const auto   coordinate = static_cast<double>(number);
        molsys::Atom atom;
        atom.set_atomicNumber(AtomNumber{number});
        atom.set_position(
            {coordinate * angstrom, 2.0 * angstrom, 3.0 * angstrom}
        );
        _simulationBox.addMolecule(
            {.molecule = molsys::Molecule(MolType{0}), .atoms = {atom}}
        );
    }

    // the runner converts the default model only in its first run
    _runner = std::make_unique<QM::SymmetrixMaceRunner>(
        _settings.qmSettings,
        _settings.maceSettings,
        _settings.generalSettings
    );
    auto evaluator      = std::make_unique<FakeEvaluator>();
    _evaluator          = evaluator.get();
    _runner->_evaluator = std::move(evaluator);
}

void TestSymmetrixMaceRunner::_run()
{
    _runner->run(
        _simulationBox,
        _physicalData,
        molsys::Periodicity::XY,
        _settings.fileSettings,
        _hybridSettings
    );
}

TEST_F(TestSymmetrixMaceRunner, passesAtomsCellRowsAndPeriodicity)
{
    _run();

    EXPECT_EQ(
        _evaluator->positions,
        (std::vector{1.0, 2.0, 3.0, 8.0, 2.0, 3.0})
    );
    EXPECT_EQ(_evaluator->atomicNumbers, (std::vector{1, 8}));
    EXPECT_EQ(_evaluator->periodic, (std::array{true, true, false}));

    EXPECT_NEAR(_evaluator->cell[0], 10.0, 1e-12);
    EXPECT_NEAR(_evaluator->cell[1], 0.0, 1e-12);
    EXPECT_NEAR(_evaluator->cell[3], 6.0, 1e-12);
    EXPECT_NEAR(_evaluator->cell[4], 6.0 * std::sqrt(3.0), 1e-12);
    EXPECT_NEAR(_evaluator->cell[8], 14.0, 1e-12);
}

TEST_F(TestSymmetrixMaceRunner, convertsEnergyForcesAndVirial)
{
    EXPECT_TRUE(_runner->hasStress());
    _run();

    const auto perMol =
        (1.0 * eV * avogadro_constant).numerical_value_in(kcal_per_mol);
    const auto &virial = _physicalData.get_virial();
    const auto  force =
        _simulationBox.get_atoms()[static_cast<std::ptrdiff_t>(1)].get_force();

    EXPECT_DOUBLE_EQ(
        _physicalData.get_qmEnergy().numerical_value_in(kcal_per_mol),
        2.0 * perMol
    );
    EXPECT_DOUBLE_EQ(
        force[2].numerical_value_in(kcal_per_mol / angstrom),
        6.0 * perMol
    );
    EXPECT_DOUBLE_EQ(
        virial[1][0].numerical_value_in(kcal_per_mol),
        4.0 * perMol
    );
    EXPECT_DOUBLE_EQ(
        virial[0][2].numerical_value_in(kcal_per_mol),
        5.0 * perMol
    );
    EXPECT_DOUBLE_EQ(
        virial[2][1].numerical_value_in(kcal_per_mol),
        6.0 * perMol
    );
    EXPECT_DOUBLE_EQ(
        _physicalData.get_stressTensor()[1][2].numerical_value_in(
            kcal_per_mol / angstrom3
        ),
        6.0 * perMol / _simulationBox.getVolume().numerical_value_in(angstrom3)
    );
}

TEST_F(TestSymmetrixMaceRunner, reportsEvaluationErrors)
{
    _evaluator->fail = true;

    EXPECT_THROW_MSG(
        _run(),
        exc::QMRunnerException,
        "Symmetrix evaluation failed: fake failure"
    );
}

TEST_F(TestSymmetrixMaceRunner, passesContinuousPositionsAcrossTheBoxBoundary)
{
    _run();

    // the first atom leaves the box at x = 0 and PQ wraps it to x = 9.9
    _simulationBox.get_atoms()[0].set_position(
        {9.9 * angstrom, 2.0 * angstrom, 3.0 * angstrom}
    );
    _run();

    EXPECT_NEAR(_evaluator->positions[0], -0.1, 1e-12);
    EXPECT_NEAR(_evaluator->positions[3], 8.0, 1e-12);
}
