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

#include <memory>

#include "atom.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "ringPolymerqmmdEngine.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "vectorNear.hpp"

/**
 * @class TestRingPolymerEngine
 *
 * @brief one atom in a 10 Å box and two beads of it, without a QM runner
 */
class TestRingPolymerEngine : public ::testing::Test
{
   protected:
    std::unique_ptr<Settings>                      _settings;
    std::unique_ptr<engine::RingPolymerQMMDEngine> _engine;

    // owned by the engine, kept to fill the simulation box of the test
    molsys::SimulationBox *_simulationBox = nullptr;

    void SetUp() override;
    void _placeBeads(double firstX, double secondX);
};

void TestRingPolymerEngine::SetUp()
{
    constexpr auto boxLength = 10.0;
    constexpr auto nBeads    = 2;

    _settings = std::make_unique<Settings>();
    _settings->generalSettings.set_jobTypeByUser(JobType::RING_POLYMER_QM_MD);
    _settings->kinetics.set_targetTemperatureByUser(toTemperature(300.0));
    _settings->finalize();

    engine::EngineData          engineData{*_settings};
    engine::MDEngineData        mdEngineData{*_settings};
    engine::QMCapableEngineData qmCapableEngineData;

    _simulationBox = engineData.simulationBox.get();

    _engine = std::make_unique<engine::RingPolymerQMMDEngine>(
        *_settings,
        engineData,
        mdEngineData,
        qmCapableEngineData
    );

    auto &box = *_simulationBox;
    box.setBox(
        molsys::OrthorhombicBox{
            {boxLength * angstrom, boxLength * angstrom, boxLength * angstrom}
        },
        false
    );

    molsys::Atom atom;
    atom.set_name("O");
    atom.set_mass(16.0 * g_per_mol);

    molsys::Molecule molecule{MolType{1}};
    box.addMolecule({.molecule = molecule, .atoms = {atom}});

    for (auto bead = 0; bead < nBeads; ++bead)
    {
        molsys::SimulationBox copy = box;
        _engine->addRingPolymerBead(copy);
    }
    _engine->resizeRingPolymerBeadPhysicalData(nBeads);
}

/**
 * @brief puts the atom of the two beads at firstX and secondX (Å) and clears
 * their forces and ring polymer energies
 */
void TestRingPolymerEngine::_placeBeads(double firstX, double secondX)
{
    auto &beads = _engine->getRingPolymerBeads();
    beads[0]
        .get_atoms(GlobalAtomIndex{0})
        .set_position(linalg::Vec3D{firstX, 0.0, 0.0} * angstrom);
    beads[1]
        .get_atoms(GlobalAtomIndex{0})
        .set_position(linalg::Vec3D{secondX, 0.0, 0.0} * angstrom);

    for (auto &bead : beads)
    {
        bead.get_atoms(GlobalAtomIndex{0}).set_force(Force3D::zero());
    }
    for (auto &data : _engine->getRingPolymerBeadsPhysicalData())
    {
        data.set_ringPolymerEnergy(EnergyPerMol::zero());
    }
}

TEST_F(TestRingPolymerEngine, couplingUsesTheMinimumImage)
{
    auto &beads = _engine->getRingPolymerBeads();
    auto &data  = _engine->getRingPolymerBeadsPhysicalData();

    _placeBeads(4.9, 5.1);
    _engine->coupleRingPolymerBeads();
    const auto force  = beads[0].get_atoms(GlobalAtomIndex{0}).get_force();
    const auto energy = data[0].get_ringPolymerEnergy();

    // the second bead wrapped into the box: the same 0.2 Å spring
    _placeBeads(4.9, -4.9);
    _engine->coupleRingPolymerBeads();

    EXPECT_VECTOR_NEAR(
        beads[0]
            .get_atoms(GlobalAtomIndex{0})
            .get_force()
            .numerical_value_in(kcal_per_mol / angstrom),
        force.numerical_value_in(kcal_per_mol / angstrom),
        1e-9
    );
    EXPECT_NEAR(
        data[0].get_ringPolymerEnergy().numerical_value_in(kcal_per_mol),
        energy.numerical_value_in(kcal_per_mol),
        1e-9
    );
    EXPECT_GT(force.numerical_value_in(kcal_per_mol / angstrom)[0], 0.0);
}

TEST_F(TestRingPolymerEngine, centroidUsesTheMinimumImage)
{
    // the second bead at 5.1 Å, wrapped into the box
    _placeBeads(4.7, -4.9);
    _engine->combineBeads();

    EXPECT_VECTOR_NEAR(
        _simulationBox->get_atoms(GlobalAtomIndex{0})
            .get_position()
            .numerical_value_in(angstrom),
        linalg::Vec3D({4.9, 0.0, 0.0}),
        1e-12
    );
}
