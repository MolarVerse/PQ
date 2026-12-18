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
#include <unordered_set>
#include <vector>

#include "atom.hpp"
#include "exceptions.hpp"
#include "hybridConfigurator.hpp"
#include "hybridSettings.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "vectorNear.hpp"

TEST(testHybridConfigurator, calculateInnerRegionCenterAndShiftAtoms)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};
    molsys::SimulationBox            simBox;
    hybridSettings.set_innerRegionCenterByUser({});

    EXPECT_THROW_MSG(
        hybridConfigurator.calculateInnerRegionCenter(simBox),
        exc::HybridConfiguratorException,
        "Cannot calculate inner region center: no center atoms specified"
    );

    const auto center =
        linalg::Vec3D({0.43662598672853264, 0.60446640043437561, 0.0});

    molsys::Atom atom1;
    atom1.set_position(linalg::Vec3D{0.40084395, 0.55383599, 0.0} * angstrom);
    atom1.set_name("O");
    atom1.initMass();

    molsys::Atom atom2;
    atom2.set_position(linalg::Vec3D{1.36084395, 0.55383599, 0.0} * angstrom);
    atom2.set_name("H");
    atom2.initMass();

    molsys::Atom atom3;
    atom3.set_position(linalg::Vec3D{0.08038937, 1.45877182, 0.0} * angstrom);
    atom3.set_name("H");
    atom3.initMass();

    molsys::Atom atom4;
    atom4.set_position(linalg::Vec3D{4.0, -4.5, -2.0} * angstrom);
    atom4.set_name("Zr");
    atom4.initMass();

    simBox.add_atoms(std::make_shared<molsys::Atom>(atom1));
    simBox.add_atoms(std::make_shared<molsys::Atom>(atom2));
    simBox.add_atoms(std::make_shared<molsys::Atom>(atom3));
    simBox.add_atoms(std::make_shared<molsys::Atom>(atom4));

    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);
    hybridSettings.set_innerRegionCenterByUser(
        {GlobalAtomIndex{0}, GlobalAtomIndex{1}, GlobalAtomIndex{2}}
    );

    hybridConfigurator.calculateInnerRegionCenter(simBox);

    EXPECT_VECTOR_NEAR(
        hybridConfigurator.getInnerRegionCenter().numerical_value_in(angstrom),
        center,
        1e-10
    );

    hybridConfigurator.shiftAtomsToInnerRegionCenter(simBox);

    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{0})
            .get_position()
            .numerical_value_in(angstrom),
        linalg::Vec3D({-0.03578203672853264, -0.05063041043437561, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{1})
            .get_position()
            .numerical_value_in(angstrom),
        linalg::Vec3D({0.92421796327146732, -0.05063041043437561, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{2})
            .get_position()
            .numerical_value_in(angstrom),
        linalg::Vec3D({-0.35623661672853263, 0.85430541956562439, 0.0}),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{3})
            .get_position()
            .numerical_value_in(angstrom),
        linalg::Vec3D({3.5633740132714674, 4.8955335995656242, -2.0}),
        1e-10
    );

    hybridConfigurator.shiftAtomsBackToInitialPositions(simBox);

    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{0})
            .get_position()
            .numerical_value_in(angstrom),
        atom1.get_position().numerical_value_in(angstrom),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{1})
            .get_position()
            .numerical_value_in(angstrom),
        atom2.get_position().numerical_value_in(angstrom),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{2})
            .get_position()
            .numerical_value_in(angstrom),
        atom3.get_position().numerical_value_in(angstrom),
        1e-10
    );
    EXPECT_VECTOR_NEAR(
        simBox.get_atoms(GlobalAtomIndex{3})
            .get_position()
            .numerical_value_in(angstrom),
        atom4.get_position().numerical_value_in(angstrom),
        1e-10
    );
}

TEST(testHybridConfigurator, assignHybridZones)
{
    HybridSettings hybridSettings;
    hybridSettings.set_coreRadiusByUser(6.0 * angstrom);
    hybridSettings.set_layerRadiusByUser(12.0 * angstrom);
    hybridSettings.set_smoothingRegionThicknessByUser(2.0 * angstrom);
    hybridSettings.set_pointChargeThicknessByUser(7.0 * angstrom);
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};
    molsys::SimulationBox            simBox;

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    auto atom1 = std::make_shared<molsys::Atom>();
    atom1->set_position(linalg::Vec3D{3.95, 3.15, 1.95} * angstrom);
    // C atom: r ≈ 5.41 < 6.0 (inside core)
    atom1->set_name("C");
    atom1->initMass();

    auto atom2 = std::make_shared<molsys::Atom>();
    atom2->set_position(linalg::Vec3D{4.45, 3.95, 2.45} * angstrom);
    // O atom: r ≈ 6.44 > 6.0 (outside core)
    atom2->set_name("O");
    atom2->initMass();

    // mol1 com: (4.22, 3.58, 2.22), r ≈ 5.96 < 6.0 (inside core)
    auto mol1 = molsys::Molecule();
    mol1.add_atoms(atom1);
    mol1.add_atoms(atom2);
    simBox.add_molecules(mol1);

    auto atom3 = std::make_shared<molsys::Atom>();
    atom3->set_position(linalg::Vec3D{6.5, 5.0, 3.5} * angstrom);
    atom3->set_name("Ar");
    atom3->initMass();

    auto mol2 = molsys::Molecule();
    mol2.add_atoms(atom3);
    simBox.add_molecules(mol2);

    auto atom4 = std::make_shared<molsys::Atom>();
    atom4->set_position(linalg::Vec3D{0.0, 0.0, 12.0} * angstrom);
    atom4->set_name("Re");
    atom4->initMass();

    auto mol3 = molsys::Molecule();
    mol3.add_atoms(atom4);
    simBox.add_molecules(mol3);

    auto atom5 = std::make_shared<molsys::Atom>();
    atom5->set_position(linalg::Vec3D{0.0, 19.0, 0.0} * angstrom);
    atom5->set_name("Zr");
    atom5->initMass();

    auto mol4 = molsys::Molecule();
    mol4.add_atoms(atom5);
    simBox.add_molecules(mol4);

    auto atom6 = std::make_shared<molsys::Atom>();
    atom6->set_position(linalg::Vec3D{19.0, 0.001, 0.0} * angstrom);
    atom6->set_name("Tc");
    atom6->initMass();

    auto mol5 = molsys::Molecule();
    mol5.add_atoms(atom6);
    simBox.add_molecules(mol5);

    hybridConfigurator.assignHybridZones(simBox);

    using enum molsys::HybridZone;
    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{0}).get_hybridZone(), CORE);
    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{1}).get_hybridZone(), LAYER);
    EXPECT_EQ(
        simBox.get_molecules(MoleculeIndex{2}).get_hybridZone(),
        SMOOTHING
    );
    EXPECT_EQ(
        simBox.get_molecules(MoleculeIndex{3}).get_hybridZone(),
        POINT_CHARGE
    );
    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{4}).get_hybridZone(), OUTER);
}

TEST(testHybridConfigurator, assignHybridZonesCoreZero)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};
    molsys::SimulationBox            simBox;

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    hybridSettings.set_coreRadiusByUser(0.0 * angstrom);
    hybridSettings.set_layerRadiusByUser(7.0 * angstrom);
    hybridSettings.set_smoothingRegionThicknessByUser(0.2 * angstrom);
    hybridSettings.set_pointChargeThicknessByUser(7.0 * angstrom);

    auto atom = std::make_shared<molsys::Atom>();
    atom->set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom->set_name("Dy");
    atom->initMass();

    auto molecule = molsys::Molecule();
    molecule.add_atoms(atom);
    simBox.add_molecules(molecule);

    hybridConfigurator.assignHybridZones(simBox);

    using enum molsys::HybridZone;
    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{0}).get_hybridZone(), LAYER);

    hybridSettings.set_coreRadiusByUser(0.00001 * angstrom);
    hybridConfigurator.assignHybridZones(simBox);

    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{0}).get_hybridZone(), CORE);
}

TEST(testHybridConfigurator, forcedZonesOverrideDistanceAssignment)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};
    molsys::SimulationBox            simBox;

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    hybridSettings.set_coreRadiusByUser(2.0 * angstrom);
    hybridSettings.set_layerRadiusByUser(4.0 * angstrom);
    hybridSettings.set_smoothingRegionThicknessByUser(1.0 * angstrom);
    hybridSettings.set_pointChargeThicknessByUser(2.0 * angstrom);

    auto makeMolecule = [](const linalg::Vec3D &position)
    {
        auto atom = std::make_shared<molsys::Atom>();
        atom->set_position(linalg::Vec3D{position} * angstrom);
        atom->set_mass(1.0 * g_per_mol);

        auto molecule = molsys::Molecule();
        molecule.add_atoms(atom);
        return molecule;
    };

    auto forcedCore = makeMolecule({20.0, 0.0, 0.0});
    forcedCore.set_isForcedCore(true);
    simBox.add_molecules(forcedCore);

    auto forcedLayer = makeMolecule({20.0, 0.0, 0.0});
    forcedLayer.set_isForcedLayer(true);
    simBox.add_molecules(forcedLayer);

    hybridConfigurator.assignHybridZones(simBox);

    using enum molsys::HybridZone;
    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{0}).get_hybridZone(), CORE);
    EXPECT_EQ(simBox.get_molecules(MoleculeIndex{1}).get_hybridZone(), LAYER);
}

TEST(testHybridConfigurator, activateDeactivateMolecules)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};
    molsys::SimulationBox            simBox;

    using enum molsys::HybridZone;

    auto atom1 = std::make_shared<molsys::Atom>();
    auto mol1  = molsys::Molecule();
    mol1.add_atoms(atom1);
    mol1.set_hybridZone(CORE);

    auto atom2 = std::make_shared<molsys::Atom>();
    auto mol2  = molsys::Molecule();
    mol2.add_atoms(atom2);
    mol2.set_hybridZone(LAYER);

    auto atom3 = std::make_shared<molsys::Atom>();
    auto mol3  = molsys::Molecule();
    mol3.add_atoms(atom3);
    mol3.set_hybridZone(SMOOTHING);

    auto atom4 = std::make_shared<molsys::Atom>();
    auto mol4  = molsys::Molecule();
    mol4.add_atoms(atom4);
    mol4.set_hybridZone(SMOOTHING);

    auto atom5 = std::make_shared<molsys::Atom>();
    auto mol5  = molsys::Molecule();
    mol5.add_atoms(atom5);
    mol5.set_hybridZone(POINT_CHARGE);

    auto atom6 = std::make_shared<molsys::Atom>();
    auto mol6  = molsys::Molecule();
    mol6.add_atoms(atom6);
    mol6.set_hybridZone(OUTER);

    simBox.add_molecules(mol1);
    simBox.add_molecules(mol2);
    simBox.add_molecules(mol3);
    simBox.add_molecules(mol4);
    simBox.add_molecules(mol5);
    simBox.add_molecules(mol6);

    configurator::HybridConfigurator::activateMolecules(simBox);

    const auto &nMol = simBox.get_molecules().size();
    for (size_t i = 0; i < nMol; ++i)
    {
        auto &molecule = simBox.get_molecules(MoleculeIndex{i});
        EXPECT_EQ(molecule.get_isActive(), true);
        EXPECT_EQ(
            molecule.get_atoms(MolecularAtomIndex{0})->get_isActive(),
            true
        );
    }

    configurator::HybridConfigurator::deactivateOuterMolecules(simBox);

    std::vector<bool> expected = {true, true, true, true, false, false};
    for (size_t i = 0; i < 6; ++i)
    {
        auto &molecule = simBox.get_molecules(MoleculeIndex{i});
        EXPECT_EQ(molecule.get_isActive(), expected[i]);
        EXPECT_EQ(
            molecule.get_atoms(MolecularAtomIndex{0})->get_isActive(),
            expected[i]
        );
    }

    configurator::HybridConfigurator::deactivateSmoothingMolecules(
        std::unordered_set<size_t>{0},
        simBox
    );

    expected = {true, true, false, true, false, false};
    for (size_t i = 0; i < 6; ++i)
    {
        auto &molecule = simBox.get_molecules(MoleculeIndex{i});
        EXPECT_EQ(molecule.get_isActive(), expected[i]);
        EXPECT_EQ(
            molecule.get_atoms(MolecularAtomIndex{0})->get_isActive(),
            expected[i]
        );
    }

    configurator::HybridConfigurator::toggleMoleculeActivation(simBox);

    expected = {false, false, true, false, true, true};
    for (size_t i = 0; i < 6; ++i)
    {
        auto &molecule = simBox.get_molecules(MoleculeIndex{i});
        EXPECT_EQ(molecule.get_isActive(), expected[i]);
        EXPECT_EQ(
            molecule.get_atoms(MolecularAtomIndex{0})->get_isActive(),
            expected[i]
        );
    }
}

TEST(testHybridConfigurator, calculateSmoothingFactors)
{
    HybridSettings                   hybridSettings;
    configurator::HybridConfigurator hybridConfigurator{hybridSettings};
    molsys::SimulationBox            simBox;

    molsys::OrthorhombicBox orthoBox{
        {100.0 * angstrom, 100.0 * angstrom, 100.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    hybridSettings.set_layerRadiusByUser(12.0 * angstrom);
    hybridSettings.set_smoothingRegionThicknessByUser(2.0 * angstrom);

    using enum molsys::HybridZone;

    auto atom1 = std::make_shared<molsys::Atom>();
    atom1->set_position(linalg::Vec3D{10.0, 0.0, 0.0} * angstrom);
    atom1->set_name("Au");
    atom1->initMass();

    auto mol1 = molsys::Molecule();
    mol1.add_atoms(atom1);
    mol1.set_hybridZone(SMOOTHING);
    simBox.add_molecules(mol1);

    auto atom2 = std::make_shared<molsys::Atom>();
    atom2->set_position(linalg::Vec3D{11.0, 0.0, 0.0} * angstrom);
    atom2->set_name("Ag");
    atom2->initMass();

    auto mol2 = molsys::Molecule();
    mol2.add_atoms(atom2);
    mol2.set_hybridZone(SMOOTHING);
    simBox.add_molecules(mol2);

    auto atom3 = std::make_shared<molsys::Atom>();
    atom3->set_position(linalg::Vec3D{12.0, 0.0, 0.0} * angstrom);
    atom3->set_name("As");
    atom3->initMass();

    auto mol3 = molsys::Molecule();
    mol3.add_atoms(atom3);
    mol3.set_hybridZone(SMOOTHING);
    simBox.add_molecules(mol3);

    auto atom4 = std::make_shared<molsys::Atom>();
    atom4->set_position(linalg::Vec3D{11.73, 0.0, 0.0} * angstrom);
    atom4->set_name("At");
    atom4->initMass();

    auto mol4 = molsys::Molecule();
    mol4.add_atoms(atom4);
    mol4.set_hybridZone(SMOOTHING);
    simBox.add_molecules(mol4);

    hybridConfigurator.calculateSmoothingFactors(simBox);

    EXPECT_NEAR(
        simBox.get_molecules(MoleculeIndex{0})
            .getSmoothingFactor()
            .numerical_value_in(one),
        1.0,
        1e-10
    );
    EXPECT_NEAR(
        simBox.get_molecules(MoleculeIndex{1})
            .getSmoothingFactor()
            .numerical_value_in(one),
        0.5,
        1e-10
    );
    EXPECT_NEAR(
        simBox.get_molecules(MoleculeIndex{2})
            .getSmoothingFactor()
            .numerical_value_in(one),
        0.0,
        1e-10
    );
    EXPECT_NEAR(
        simBox.get_molecules(MoleculeIndex{3})
            .getSmoothingFactor()
            .numerical_value_in(one),
        0.019890532631249892,
        1e-10
    );

    auto atom5 = std::make_shared<molsys::Atom>();
    atom5->set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom5->set_name("Al");
    atom5->initMass();

    auto mol5 = molsys::Molecule();
    mol5.add_atoms(atom5);
    mol5.set_hybridZone(SMOOTHING);
    simBox.add_molecules(mol5);

    EXPECT_THROW_MSG(
        hybridConfigurator.calculateSmoothingFactors(simBox),
        exc::HybridConfiguratorException,
        "Cannot calculate smoothing factor for molecule outside the "
        "smoothing region"
    );
}

TEST(testHybridConfigurator, restorePositionsRefreshesMoleculeCenters)
{
    molsys::SimulationBox box;
    box.setBox(
        molsys::OrthorhombicBox(
            {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
        ),
        false
    );
    for (const auto &positions :
         {std::vector<double>{4.9}, std::vector<double>{-0.2, 0.2}})
    {
        molsys::Molecule molecule;
        for (const auto x : positions)
        {
            auto atom = std::make_shared<molsys::Atom>();
            atom->set_position(linalg::Vec3D{x, 0.0, 0.0} * angstrom);
            atom->set_mass(1.0 * g_per_mol);
            box.add_atoms(atom);
            molecule.add_atoms(atom);
        }
        box.add_molecules(molecule);
    }
    HybridSettings hybridSettings;
    hybridSettings.set_innerRegionCenterByUser({GlobalAtomIndex{0}});
    configurator::HybridConfigurator configurator{hybridSettings};
    configurator.calculateInnerRegionCenter(box);
    configurator.shiftAtomsToInnerRegionCenter(box);
    configurator.assignHybridZones(box);
    configurator.shiftAtomsBackToInitialPositions(box);

    EXPECT_NEAR(
        box.get_molecules(MoleculeIndex{0})
            .get_centerOfMass()[0]
            .numerical_value_in(angstrom),
        4.9,
        1e-12
    );
    EXPECT_NEAR(
        box.get_molecules(MoleculeIndex{1})
            .get_centerOfMass()[0]
            .numerical_value_in(angstrom),
        0.0,
        1e-12
    );
    auto &molecule = box.get_molecules(MoleculeIndex{1});
    molecule.reconstructAtomsAroundCenterOfMass(*box.get_box());
    EXPECT_NEAR(
        (molecule.getAtomPosition(MolecularAtomIndex{1})[0].numerical_value_in(
             angstrom
         ) -
         molecule.getAtomPosition(MolecularAtomIndex{0})[0].numerical_value_in(
             angstrom
         )),
        0.4,
        1e-12
    );
}
