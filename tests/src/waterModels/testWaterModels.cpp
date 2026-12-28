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

#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <string>
#include <utility>

#include "SPCIntraWater.hpp"
#include "atom.hpp"
#include "celllist.hpp"
#include "coulombPotential.hpp"
#include "coulombShiftedPotential.hpp"
#include "enums/waterModels.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "guffNonCoulomb.hpp"
#include "hybridConfigurator.hpp"
#include "hybridSettings.hpp"
#include "interWater.hpp"
#include "interWaterKernels.tpp"   // IWYU pragma: keep -- for template specialization
#include "interWaterParameters.hpp"
#include "lennardJonesPair.hpp"
#include "mTRIntraWater.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "potential.hpp"
#include "potentialBruteForce.hpp"
#include "potentialCellList.hpp"
#include "potentialSettings.hpp"
#include "privateHelper/potentialSettingsUtils.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "waterModelSettings.hpp"

namespace
{
    constexpr MolType kWaterType{1};
    constexpr auto    kCutoff = 4.0 * angstrom;

    struct WaterGeometry
    {
        Distance oh1;
        Distance oh2;
        Angle    angle;
    };

    void addWater(
        molsys::SimulationBox &simulationBox,
        const Pos3D           &origin,
        const WaterGeometry   &geometry,
        molsys::HybridZone     zone,
        bool                   active,
        MolType                molType
    )
    {
        molsys::Atom oxygen;
        molsys::Atom hydrogen1;
        molsys::Atom hydrogen2;

        oxygen.set_atomicNumber(AtomNumber{8});
        oxygen.set_partialCharge(-0.82 * elementary_charge);
        oxygen.set_qmCharge(-0.9 * elementary_charge);
        oxygen.set_position(origin);
        oxygen.set_atomType(AtomType{0});
        oxygen.set_internalGlobalVDWType(VdwType{0});
        oxygen.set_force(Force::zero());

        hydrogen1.set_atomicNumber(AtomNumber{1});
        hydrogen1.set_partialCharge(0.41 * elementary_charge);
        hydrogen1.set_qmCharge(0.45 * elementary_charge);
        hydrogen1.set_position(
            origin + Pos3D{geometry.oh1, 0.0 * angstrom, 0.0 * angstrom}
        );
        hydrogen1.set_atomType(AtomType{1});
        hydrogen1.set_internalGlobalVDWType(VdwType{0});
        hydrogen1.set_force(Force::zero());

        hydrogen2.set_atomicNumber(AtomNumber{1});
        hydrogen2.set_partialCharge(0.41 * elementary_charge);
        hydrogen2.set_qmCharge(0.45 * elementary_charge);
        hydrogen2.set_position(
            origin +
            Pos3D{
                geometry.oh2 * mstd::cos(geometry.angle),
                geometry.oh2 * mstd::sin(geometry.angle),
                0.0 * angstrom
            }
        );
        hydrogen2.set_atomType(AtomType{1});
        hydrogen2.set_internalGlobalVDWType(VdwType{0});
        hydrogen2.set_force(Force::zero());

        molsys::Molecule water{MolType{0}};
        water.set_moltype(molType);
        water.set_hybridZone(zone);
        water.set_smoothingFactor(0.25);

        simulationBox.addMolecule(
            {.molecule = water, .atoms = {oxygen, hydrogen1, hydrogen2}}
        );

        if (!active)
        {
            simulationBox
                .getMolView(
                    MoleculeIndex{simulationBox.getNumberOfMolecules() - 1}
                )
                .deactivateMolecule();
        }
    }

    void addWater(
        molsys::SimulationBox &simulationBox,
        const Pos3D           &origin,
        const WaterGeometry   &geometry,
        molsys::HybridZone     zone
    )
    {
        addWater(simulationBox, origin, geometry, zone, true, kWaterType);
    }

    void addWater(
        molsys::SimulationBox &simulationBox,
        const Pos3D           &origin,
        const WaterGeometry   &geometry,
        molsys::HybridZone     zone,
        bool                   active
    )
    {
        addWater(simulationBox, origin, geometry, zone, active, kWaterType);
    }

    molsys::SimulationBox makeIntraWaterBox(const WaterGeometry &geometry)
    {
        molsys::SimulationBox simBox;

        molsys::OrthorhombicBox orthoBox{
            {20.0 * angstrom, 20.0 * angstrom, 20.0 * angstrom}
        };
        simBox.setBox(orthoBox, false);
        simBox.set_waterType(kWaterType);
        addWater(
            simBox,
            linalg::Vec3D{0.0, 0.0, 0.0} * angstrom,
            geometry,
            molsys::HybridZone::SMOOTHING
        );
        return simBox;
    }

    template <typename Model>
    void expectIntraModelConservesForce(
        Model               &model,
        const WaterGeometry &geometry
    )
    {
        auto                       simBox = makeIntraWaterBox(geometry);
        physicalData::PhysicalData data;

        model.calculate(simBox, data);

        const auto mol        = simBox.getMolView(MoleculeIndex{0});
        const auto totalForce = mol.getAtomForce(MolecularAtomIndex{0}) +
                                mol.getAtomForce(MolecularAtomIndex{1}) +
                                mol.getAtomForce(MolecularAtomIndex{2});

        EXPECT_NEAR(
            totalForce[0].numerical_value_in(kcal_per_mol / angstrom),
            0.0,
            1.0e-12
        );
        EXPECT_NEAR(
            totalForce[1].numerical_value_in(kcal_per_mol / angstrom),
            0.0,
            1.0e-12
        );
        EXPECT_NEAR(
            totalForce[2].numerical_value_in(kcal_per_mol / angstrom),
            0.0,
            1.0e-12
        );
        EXPECT_TRUE(isfinite(data.get_bondEnergy()));
        EXPECT_TRUE(isfinite(data.get_angleEnergy()));
        EXPECT_GT(data.get_bondEnergy(), 0.0 * kcal_per_mol);
    }

    /**
     * Near a singularity the forces are huge, so the net force is compared
     * with the largest single force, not with an absolute tolerance.
     */
    template <typename Model>
    void expectFiniteAndConservative(
        Model               &model,
        const WaterGeometry &geometry
    )
    {
        auto                       simBox = makeIntraWaterBox(geometry);
        physicalData::PhysicalData data;

        model.calculate(simBox, data);

        const auto mol     = simBox.getMolView(MoleculeIndex{0});
        Force3D    total   = Force3D::zero();
        Force      biggest = 1.0 * kcal_per_mol / angstrom;

        for (std::size_t atom = 0; atom < 3; ++atom)
        {
            const auto &force = mol.getAtomForce(MolecularAtomIndex{atom});
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                EXPECT_TRUE(isfinite(force[axis]))
                    << "atom " << atom << " axis " << axis;
                biggest = max(biggest, mstd::fabs(force[axis]));
            }
            total += force;
        }

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            EXPECT_NEAR(
                total[axis].numerical_value_in(kcal_per_mol / angstrom),
                0.0,
                1.0e-9 * biggest.numerical_value_in(kcal_per_mol / angstrom)
            );
        }

        EXPECT_TRUE(isfinite(data.get_bondEnergy()));
        EXPECT_TRUE(isfinite(data.get_angleEnergy()));
    }

    /**
     * The model must refuse a degenerate geometry with a descriptive
     * exception instead of silently producing NaN forces and energies.
     */
    template <typename Model>
    void expectDegenerateGeometryThrows(
        Model               &model,
        const WaterGeometry &geometry,
        const std::string   &expectedQuantity
    )
    {
        auto                       simBox = makeIntraWaterBox(geometry);
        physicalData::PhysicalData data;

        try
        {
            model.calculate(simBox, data);
            FAIL() << "no exception for a degenerate geometry ("
                   << expectedQuantity << ")";
        }
        catch (const exc::WaterModelException &error)
        {
            const std::string message = error.what();
            EXPECT_NE(
                message.find("Degenerate water geometry"),
                std::string::npos
            ) << message;
            EXPECT_NE(message.find(expectedQuantity), std::string::npos)
                << message;
        }
    }

    std::shared_ptr<pot::GuffNonCoulomb> makeNonCoulombPotential()
    {
        auto nonCoulomb = std::make_shared<pot::GuffNonCoulomb>();
        nonCoulomb->resizeGuff(2);

        for (size_t mol1 = 0; mol1 < 2; ++mol1)
        {
            nonCoulomb->resizeGuff(mol1, 2);
            for (size_t mol2 = 0; mol2 < 2; ++mol2)
            {
                nonCoulomb->resizeGuff(mol1, mol2, 2);
                for (size_t atom1 = 0; atom1 < 2; ++atom1)
                    nonCoulomb->resizeGuff(mol1, mol2, atom1, 2);
            }
        }

        const auto pair = std::make_shared<pot::LennardJonesPair>(
            kCutoff,
            LJParams{
                .c6  = -1.0 * kcal_per_mol * angstrom6,
                .c12 = 1.0 * kcal_per_mol * angstrom12
            }
        );

        for (MolType mol1{1}; mol1.get() <= 2; ++mol1)
        {
            for (MolType mol2{1}; mol2.get() <= 2; ++mol2)
            {
                for (AtomType atom1{0}; atom1.get() < 2; ++atom1)
                {
                    for (AtomType atom2{0}; atom2.get() < 2; ++atom2)
                    {
                        nonCoulomb->setGuffNonCoulPair(
                            {mol1, mol2, atom1, atom2},
                            pair
                        );
                    }
                }
            }
        }

        return nonCoulomb;
    }

    class ExposedInterWaterStrategy : public waterModel::InterWaterStrategy
    {
       public:
        using waterModel::InterWaterStrategy::InterWaterStrategy;
        void calculate(
            const waterModel::InterWaterState & /*state*/,
            molsys::SimulationBox & /*simBox*/,
            physicalData::PhysicalData & /*data*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateCoreToOuterForces(
            const waterModel::InterWaterState & /*state*/,
            molsys::SimulationBox & /*simBox*/,
            physicalData::PhysicalData & /*data*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateLayerToOuterForces(
            const waterModel::InterWaterState & /*state*/,
            molsys::SimulationBox & /*simBox*/,
            physicalData::PhysicalData & /*data*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateOuterToOuterForces(
            const waterModel::InterWaterState & /*state*/,
            molsys::SimulationBox & /*simBox*/,
            physicalData::PhysicalData & /*data*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;

        void calculateHotspotSmoothingMMForces(
            const waterModel::InterWaterState & /*state*/,
            molsys::SimulationBox & /*simBox*/,
            physicalData::PhysicalData & /*data*/,
            const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
            const molsys::CellList & /*cellList*/,
            const PotentialSettings & /*potentialSettings*/
        ) override;
    };

    void ExposedInterWaterStrategy::calculate(
        const waterModel::InterWaterState & /*state*/,
        molsys::SimulationBox & /*simBox*/,
        physicalData::PhysicalData & /*data*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    void ExposedInterWaterStrategy::calculateCoreToOuterForces(
        const waterModel::InterWaterState & /*state*/,
        molsys::SimulationBox & /*simBox*/,
        physicalData::PhysicalData & /*data*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    void ExposedInterWaterStrategy::calculateLayerToOuterForces(
        const waterModel::InterWaterState & /*state*/,
        molsys::SimulationBox & /*simBox*/,
        physicalData::PhysicalData & /*data*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    void ExposedInterWaterStrategy::calculateOuterToOuterForces(
        const waterModel::InterWaterState & /*state*/,
        molsys::SimulationBox & /*simBox*/,
        physicalData::PhysicalData & /*data*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    void ExposedInterWaterStrategy::calculateHotspotSmoothingMMForces(
        const waterModel::InterWaterState & /*state*/,
        molsys::SimulationBox & /*simBox*/,
        physicalData::PhysicalData & /*data*/,
        const std::shared_ptr<pot::CoulombPotential> & /*coulomb*/,
        const molsys::CellList & /*cellList*/,
        const PotentialSettings & /*potentialSettings*/
    )
    {
    }

    molsys::SimulationBox makeHybridWaterBox()
    {
        constexpr WaterGeometry geometry{
            .oh1   = 0.96 * angstrom,
            .oh2   = 0.98 * angstrom,
            .angle = 1.82 * rad
        };

        molsys::SimulationBox   simBox;
        molsys::OrthorhombicBox orthoBox{
            {15.0 * angstrom, 15.0 * angstrom, 15.0 * angstrom}
        };
        simBox.setBox(orthoBox, false);
        simBox.set_waterType(kWaterType);

        addWater(
            simBox,
            linalg::Vec3D{-5.8, -5.5, -5.5} * angstrom,
            geometry,
            molsys::HybridZone::CORE,
            false
        );
        addWater(
            simBox,
            linalg::Vec3D{-5.2, -3.5, -5.5} * angstrom,
            geometry,
            molsys::HybridZone::CORE,
            false,
            MolType{2}
        );
        addWater(
            simBox,
            linalg::Vec3D{-4.2, -5.2, -5.2} * angstrom,
            geometry,
            molsys::HybridZone::LAYER,
            false
        );
        addWater(
            simBox,
            linalg::Vec3D{-3.8, -3.2, -5.2} * angstrom,
            geometry,
            molsys::HybridZone::LAYER,
            false,
            MolType{2}
        );
        addWater(
            simBox,
            linalg::Vec3D{-1.8, -5.0, -5.0} * angstrom,
            geometry,
            molsys::HybridZone::SMOOTHING
        );
        addWater(
            simBox,
            linalg::Vec3D{-0.2, -4.8, -4.8} * angstrom,
            geometry,
            molsys::HybridZone::SMOOTHING
        );
        addWater(
            simBox,
            linalg::Vec3D{-1.0, -3.0, -5.0} * angstrom,
            geometry,
            molsys::HybridZone::SMOOTHING,
            true,
            MolType{2}
        );
        addWater(
            simBox,
            linalg::Vec3D{1.5, -4.6, -4.6} * angstrom,
            geometry,
            molsys::HybridZone::OUTER
        );
        addWater(
            simBox,
            linalg::Vec3D{-3.5, -3.5, -3.5} * angstrom,
            geometry,
            molsys::HybridZone::OUTER,
            true,
            MolType{2}
        );

        return simBox;
    }

    molsys::CellList makeCellList(
        molsys::SimulationBox &simulationBox,
        Settings              &settings
    )
    {
        settings.generalSettings.activateCellListByUser();

        molsys::CellList cellList;
        cellList.setNumberOfCells(3);
        cellList.resizeCells();
        cellList.setup(simulationBox, kCutoff);
        cellList
            .updateCellList(simulationBox, kCutoff, settings.generalSettings);
        cellList.assignMoleculeHybridZoneIndices();
        cellList.assignWaterMoleculeIndices(
            simulationBox,
            settings.waterModelSettings
        );
        return cellList;
    }

    void resetForces(molsys::SimulationBox &simulationBox)
    {
        for (auto molecule : simulationBox.getMolViews())
            molecule.setAtomForcesToZero();
    }

}   // namespace

TEST(IntraWater, FlexibleSpcModelsProduceFiniteConservativeForces)
{
    HybridSettings hybridSettings;
    hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);

    waterModel::SPCFwIntraWater spcFw{hybridSettings};
    expectIntraModelConservesForce(
        spcFw,
        {.oh1   = spcFw.getEqOHDistance() + 0.04 * angstrom,
         .oh2   = spcFw.getEqOHDistance() - 0.03 * angstrom,
         .angle = spcFw.getEqHOHAngle() + 0.05 * rad}
    );

    waterModel::qSPCFwIntraWater qSpcFw{hybridSettings};
    expectIntraModelConservesForce(
        qSpcFw,
        {.oh1   = qSpcFw.getEqOHDistance() + 0.03 * angstrom,
         .oh2   = qSpcFw.getEqOHDistance() - 0.02 * angstrom,
         .angle = qSpcFw.getEqHOHAngle() - 0.04 * rad}
    );
}

TEST(IntraWater, MtrModelsProduceFiniteConservativeForces)
{
    HybridSettings hybridSettings;
    hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);

    waterModel::SPCMTRIntraWater spcMtr{hybridSettings};
    expectIntraModelConservesForce(
        spcMtr,
        {.oh1 = 1.04 * angstrom, .oh2 = 0.97 * angstrom, .angle = 1.88 * rad}
    );
    EXPECT_DOUBLE_EQ(
        spcMtr.getEqOHDistance().numerical_value_in(angstrom),
        1.0
    );
    EXPECT_DOUBLE_EQ(
        spcMtr.getEqHHDistance().numerical_value_in(angstrom),
        1.632993162
    );

    waterModel::TIP3PMTRIntraWater tip3pMtr{hybridSettings};
    hybridSettings.set_smoothingByUser(SmoothingMethod::EXACT);
    expectIntraModelConservesForce(
        tip3pMtr,
        {.oh1 = 1.00 * angstrom, .oh2 = 0.93 * angstrom, .angle = 1.82 * rad}
    );
    EXPECT_DOUBLE_EQ(
        tip3pMtr.getEqOHDistance().numerical_value_in(angstrom),
        0.9572
    );
    EXPECT_DOUBLE_EQ(
        tip3pMtr.getEqHHDistance().numerical_value_in(angstrom),
        1.5139
    );
}

TEST(IntraWater, SpcModelsRejectDegenerateGeometry)
{
    HybridSettings hybridSettings;
    hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);

    waterModel::SPCFwIntraWater  spcFw{hybridSettings};
    waterModel::qSPCFwIntraWater qSpcFw{hybridSettings};

    // a hydrogen on top of the oxygen: the bond force divides by a zero
    // distance
    expectDegenerateGeometryThrows(
        spcFw,
        {.oh1 = 0.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 1.9 * rad},
        "O-H1 distance"
    );
    expectDegenerateGeometryThrows(
        spcFw,
        {.oh1 = 1.0 * angstrom, .oh2 = 0.0 * angstrom, .angle = 1.9 * rad},
        "O-H2 distance"
    );
    expectDegenerateGeometryThrows(
        qSpcFw,
        {.oh1 = 0.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 1.9 * rad},
        "O-H1 distance"
    );
    expectDegenerateGeometryThrows(
        qSpcFw,
        {.oh1 = 1.0 * angstrom, .oh2 = 0.0 * angstrom, .angle = 1.9 * rad},
        "O-H2 distance"
    );

    // both hydrogens on the same ray from the oxygen (angle 0, also with
    // different bond lengths): the angle force divides by sin(angle) = 0
    expectDegenerateGeometryThrows(
        spcFw,
        {.oh1 = 1.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 0.0 * rad},
        "H-O-H angle"
    );
    expectDegenerateGeometryThrows(
        spcFw,
        {.oh1 = 1.0 * angstrom, .oh2 = 0.5 * angstrom, .angle = 0.0 * rad},
        "H-O-H angle"
    );
    expectDegenerateGeometryThrows(
        qSpcFw,
        {.oh1 = 1.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 0.0 * rad},
        "H-O-H angle"
    );
}

TEST(IntraWater, SpcModelsStayFiniteNextToTheDegenerateGeometries)
{
    HybridSettings hybridSettings;
    hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);

    // a linear molecule is not degenerate: sin(pi) does not vanish in floating
    // point and the cross product is exactly zero
    waterModel::SPCFwIntraWater spcFw{hybridSettings};
    expectFiniteAndConservative(
        spcFw,
        {.oh1   = 1.04 * angstrom,
         .oh2   = 0.97 * angstrom,
         .angle = std::numbers::pi * rad}
    );

    // a tiny but non-zero angle and a very short bond are finite as well
    expectFiniteAndConservative(
        spcFw,
        {.oh1 = 1.04 * angstrom, .oh2 = 0.97 * angstrom, .angle = 1.0e-6 * rad}
    );
    expectFiniteAndConservative(
        spcFw,
        {.oh1 = 1.0e-6 * angstrom, .oh2 = 0.97 * angstrom, .angle = 1.9 * rad}
    );
}

TEST(IntraWater, MtrModelsRejectDegenerateGeometry)
{
    HybridSettings hybridSettings;
    hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);

    waterModel::SPCMTRIntraWater   spcMtr{hybridSettings};
    waterModel::TIP3PMTRIntraWater tip3pMtr{hybridSettings};

    expectDegenerateGeometryThrows(
        spcMtr,
        {.oh1 = 0.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 1.9 * rad},
        "O-H1 distance"
    );
    expectDegenerateGeometryThrows(
        spcMtr,
        {.oh1 = 1.0 * angstrom, .oh2 = 0.0 * angstrom, .angle = 1.9 * rad},
        "O-H2 distance"
    );
    expectDegenerateGeometryThrows(
        tip3pMtr,
        {.oh1 = 0.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 1.9 * rad},
        "O-H1 distance"
    );
    expectDegenerateGeometryThrows(
        tip3pMtr,
        {.oh1 = 1.0 * angstrom, .oh2 = 0.0 * angstrom, .angle = 1.9 * rad},
        "O-H2 distance"
    );

    // equal bond lengths and angle 0 put the two hydrogens on top of each other
    expectDegenerateGeometryThrows(
        spcMtr,
        {.oh1 = 1.0 * angstrom, .oh2 = 1.0 * angstrom, .angle = 0.0 * rad},
        "H-H distance"
    );
    expectDegenerateGeometryThrows(
        tip3pMtr,
        {.oh1 = 0.9 * angstrom, .oh2 = 0.9 * angstrom, .angle = 0.0 * rad},
        "H-H distance"
    );
}

TEST(IntraWater, MtrModelsStayFiniteNextToTheDegenerateGeometries)
{
    HybridSettings hybridSettings;
    hybridSettings.set_smoothingByUser(SmoothingMethod::HOTSPOT);

    waterModel::SPCMTRIntraWater spcMtr{hybridSettings};

    // angle 0 with different bond lengths: the hydrogens are apart (no divisor
    // vanishes)
    expectFiniteAndConservative(
        spcMtr,
        {.oh1 = 1.04 * angstrom, .oh2 = 0.97 * angstrom, .angle = 0.0 * rad}
    );
    // a linear molecule
    expectFiniteAndConservative(
        spcMtr,
        {.oh1   = 1.04 * angstrom,
         .oh2   = 0.97 * angstrom,
         .angle = std::numbers::pi * rad}
    );
}

TEST(InterWater, PairEvaluatorsApplySymmetricAndOneWayForces)
{
    PotentialSettings potentialSettings;
    potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
    PotentialSettingsUtils::setEnergyCutoff(potentialSettings, 0.0 / angstrom);
    PotentialSettingsUtils::setForceCutoff(potentialSettings, 0.0 / angstrom2);

    molsys::SimulationBox   simBox;
    molsys::OrthorhombicBox orthoBox{
        {15.0 * angstrom, 15.0 * angstrom, 15.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);

    molsys::Atom atom1;
    atom1.set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom1.set_partialCharge(-0.8 * elementary_charge);
    atom1.set_qmCharge(-0.9 * elementary_charge);
    atom1.set_force(Force::zero());

    molsys::Atom atom2;
    atom2.set_position(linalg::Vec3D{1.2, 0.1, 0.0} * angstrom);
    atom2.set_partialCharge(0.4 * elementary_charge);
    atom2.set_qmCharge(0.45 * elementary_charge);
    atom2.set_force(Force::zero());

    const auto coulomb =
        std::make_shared<pot::CoulombShiftedPotential>(potentialSettings);
    const pot::LennardJonesPair nonCoulomb(
        kCutoff,
        LJParams{
            .c6  = -1.0 * kcal_per_mol * angstrom6,
            .c12 = 1.0 * kcal_per_mol * angstrom12
        }
    );

    HybridSettings            hybridSettings;
    ExposedInterWaterStrategy strategy{hybridSettings};

    EXPECT_DOUBLE_EQ(
        nonCoulomb.get_radialCutoff().numerical_value_in(angstrom),
        kCutoff.numerical_value_in(angstrom)
    );

    EnergyPerMol coulombEnergy    = EnergyPerMol::zero();
    EnergyPerMol nonCoulombEnergy = EnergyPerMol::zero();
    strategy.calculateSingleInteraction<pot::MMChargeTag, pot::MMChargeTag>(
        atom1,
        atom2,
        coulomb,
        kCutoff * kCutoff,
        *simBox.get_box(),
        nonCoulomb,
        coulombEnergy,
        nonCoulombEnergy
    );

    EXPECT_NE(coulombEnergy, EnergyPerMol::zero());
    EXPECT_NE(nonCoulombEnergy, EnergyPerMol::zero());
    EXPECT_EQ(atom1.get_force(), -atom2.get_force());

    atom1.set_force(Force::zero());
    atom2.set_force(Force::zero());
    hybridSettings.set_useQMChargesByUser(true);
    coulombEnergy = EnergyPerMol::zero();
    strategy
        .calculateSingleCoulombInteraction<pot::QMChargeTag, pot::MMChargeTag>(
            atom1,
            atom2,
            coulomb,
            kCutoff * kCutoff,
            *simBox.get_box(),
            coulombEnergy
        );
    EXPECT_NE(coulombEnergy, EnergyPerMol::zero());
    EXPECT_EQ(atom1.get_force(), -atom2.get_force());
    EXPECT_DOUBLE_EQ(
        strategy.getPartialCharge<pot::QMChargeTag>(atom1).numerical_value_in(
            elementary_charge
        ),
        -0.9
    );

    atom1.set_force(Force::zero());
    atom2.set_force(Force::zero());
    coulombEnergy    = EnergyPerMol::zero();
    nonCoulombEnergy = EnergyPerMol::zero();
    strategy
        .calculateSingleInteractionOneWay<pot::MMChargeTag, pot::QMChargeTag>(
            atom1,
            atom2,
            coulomb,
            kCutoff * kCutoff,
            *simBox.get_box(),
            nonCoulomb,
            coulombEnergy,
            nonCoulombEnergy
        );
    EXPECT_NE(atom1.get_force(), Force3D::zero());
    EXPECT_EQ(atom2.get_force(), Force3D::zero());

    hybridSettings.set_useQMChargesByUser(false);
    EXPECT_DOUBLE_EQ(
        strategy.getPartialCharge<pot::QMChargeTag>(atom1).numerical_value_in(
            elementary_charge
        ),
        -0.8
    );
    EXPECT_DOUBLE_EQ(
        strategy.getPartialCharge<pot::MMChargeTag>(atom2).numerical_value_in(
            elementary_charge
        ),
        0.4
    );
}

TEST(InterWater, NonOxygenOnlyStateInitializesEveryPair)
{
    Settings settings;
    settings.potentialSettings.set_nonCoulombRadiusCutoffWaterByUser(kCutoff);
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);

    auto oxygenOxygen = std::make_unique<pot::LennardJonesPair>(
        kCutoff,
        LJParams{
            .c6  = -1.0 * kcal_per_mol * angstrom6,
            .c12 = 1.0 * kcal_per_mol * angstrom12
        }
    );
    auto oxygenHydrogen = std::make_unique<pot::LennardJonesPair>(
        kCutoff,
        LJParams{
            .c6  = -1.0 * kcal_per_mol * angstrom6,
            .c12 = 1.0 * kcal_per_mol * angstrom12
        }
    );
    auto hydrogenHydrogen = std::make_unique<pot::LennardJonesPair>(
        kCutoff,
        LJParams{
            .c6  = -1.0 * kcal_per_mol * angstrom6,
            .c12 = 1.0 * kcal_per_mol * angstrom12
        }
    );
    const auto *oxygenOxygenView     = oxygenOxygen.get();
    const auto *oxygenHydrogenView   = oxygenHydrogen.get();
    const auto *hydrogenHydrogenView = hydrogenHydrogen.get();

    waterModel::InterWaterState state;
    state.oxygenOnlyNonCoulomb = false;
    state.nonCoulombPairOO     = std::move(oxygenOxygen);
    state.nonCoulombPairOH     = std::move(oxygenHydrogen);
    state.nonCoulombPairHH     = std::move(hydrogenHydrogen);

    HybridSettings         hybridSettings;
    waterModel::InterWater interWater(
        std::move(state),
        std::make_unique<waterModel::InterWaterStrategyBruteForce>(
            hybridSettings
        ),
        settings.potentialSettings
    );
    waterModel::InterWater nullPairs(
        waterModel::InterWaterState{},
        std::make_unique<waterModel::InterWaterStrategyCellList>(hybridSettings
        ),
        settings.potentialSettings
    );
    molsys::SimulationBox      simBox;
    physicalData::PhysicalData physicalData;
    molsys::CellList           cellList;
    const auto coulomb = std::make_shared<pot::CoulombShiftedPotential>(
        settings.potentialSettings
    );

    interWater.calculate(
        simBox,
        physicalData,
        coulomb,
        cellList,
        settings.potentialSettings
    );
    nullPairs.calculate(
        simBox,
        physicalData,
        coulomb,
        cellList,
        settings.potentialSettings
    );

    EXPECT_DOUBLE_EQ(
        oxygenOxygenView->get_radialCutoff().numerical_value_in(angstrom),
        kCutoff.numerical_value_in(angstrom)
    );
    EXPECT_DOUBLE_EQ(
        oxygenHydrogenView->get_radialCutoff().numerical_value_in(angstrom),
        kCutoff.numerical_value_in(angstrom)
    );
    EXPECT_DOUBLE_EQ(
        hydrogenHydrogenView->get_radialCutoff().numerical_value_in(angstrom),
        kCutoff.numerical_value_in(angstrom)
    );
    EXPECT_TRUE(isfinite(oxygenOxygenView->get_energyCutoff()));
    EXPECT_TRUE(isfinite(oxygenHydrogenView->get_energyCutoff()));
    EXPECT_TRUE(isfinite(hydrogenHydrogenView->get_energyCutoff()));
    EXPECT_DOUBLE_EQ(
        physicalData.get_coulombEnergy().numerical_value_in(kcal_per_mol),
        0.0
    );
    EXPECT_DOUBLE_EQ(
        physicalData.get_nonCoulombEnergy().numerical_value_in(kcal_per_mol),
        0.0
    );
}

TEST(InterWater, UsesWaterSpecificNonCoulombCutoffRadius)
{
    const Distance generalCutoff = kCutoff;
    const Distance waterCutoff   = 0.5 * kCutoff;

    Settings settings;
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
    settings.potentialSettings.set_nonCoulombRadiusCutoffByUser(generalCutoff);
    settings.potentialSettings.set_nonCoulombRadiusCutoffWaterByUser(
        waterCutoff
    );

    const LJParams params{
        .c6  = -1.0 * kcal_per_mol * angstrom6,
        .c12 = 1.0 * kcal_per_mol * angstrom12
    };

    auto oxygenOxygen =
        std::make_unique<pot::LennardJonesPair>(generalCutoff, params);
    auto oxygenHydrogen =
        std::make_unique<pot::LennardJonesPair>(generalCutoff, params);
    const auto *oxygenOxygenView   = oxygenOxygen.get();
    const auto *oxygenHydrogenView = oxygenHydrogen.get();

    waterModel::InterWaterState state;
    state.oxygenOnlyNonCoulomb = true;
    state.nonCoulombPairOO     = std::move(oxygenOxygen);
    state.nonCoulombPairOH     = std::move(oxygenHydrogen);

    HybridSettings         hybridSettings;
    waterModel::InterWater interWater(
        std::move(state),
        std::make_unique<waterModel::InterWaterStrategyBruteForce>(
            hybridSettings
        ),
        settings.potentialSettings
    );
    molsys::SimulationBox      simBox;
    physicalData::PhysicalData physicalData;
    molsys::CellList           cellList;
    const auto coulomb = std::make_shared<pot::CoulombShiftedPotential>(
        settings.potentialSettings
    );

    interWater.calculate(
        simBox,
        physicalData,
        coulomb,
        cellList,
        settings.potentialSettings
    );

    // the oxygen-oxygen pair follows the water specific radius ...
    EXPECT_DOUBLE_EQ(
        oxygenOxygenView->get_radialCutoff().numerical_value_in(angstrom),
        waterCutoff.numerical_value_in(angstrom)
    );
    // ... and not the general non-Coulomb radius
    EXPECT_NE(
        oxygenOxygenView->get_radialCutoff().numerical_value_in(angstrom),
        generalCutoff.numerical_value_in(angstrom)
    );
    // pairs that are not updated in oxygen-only mode keep their cutoff
    EXPECT_DOUBLE_EQ(
        oxygenHydrogenView->get_radialCutoff().numerical_value_in(angstrom),
        generalCutoff.numerical_value_in(angstrom)
    );
}

TEST(InterWater, BruteForceAndCellListStrategiesExerciseHybridWaterRegions)
{
    Settings settings;
    settings.potentialSettings.set_nonCoulombRadiusCutoffByUser(kCutoff);
    settings.potentialSettings.set_nonCoulombRadiusCutoffWaterByUser(kCutoff);
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
    settings.generalSettings.set_jobTypeByUser(JobType::QMMM_MD);
    settings.hybridSettings.set_useQMChargesByUser(true);
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
    PotentialSettingsUtils::setEnergyCutoff(
        settings.potentialSettings,
        0.0 / angstrom
    );
    PotentialSettingsUtils::setForceCutoff(
        settings.potentialSettings,
        0.0 / angstrom2
    );
    settings.waterModelSettings.set_waterInterModelByUser(WaterInterModel::SPC);

    const auto coulomb = std::make_shared<pot::CoulombShiftedPotential>(
        settings.potentialSettings
    );

    auto                       simBoxBruteForce = makeHybridWaterBox();
    molsys::CellList           unusedCellList;
    physicalData::PhysicalData bruteForceData;
    waterModel::InterWater     bruteForce(
        waterModel::makeInterWaterState<waterModel::SPCInterParam>(),
        std::make_unique<waterModel::InterWaterStrategyBruteForce>(
            settings.hybridSettings
        ),
        settings.potentialSettings
    );

    bruteForce.calculate(
        simBoxBruteForce,
        bruteForceData,
        coulomb,
        unusedCellList,
        settings.potentialSettings
    );
    resetForces(simBoxBruteForce);
    bruteForce.calculateQMMMForces(
        simBoxBruteForce,
        bruteForceData,
        coulomb,
        unusedCellList,
        settings.potentialSettings
    );
    bruteForce.calculateHotspotSmoothingMMForces(
        simBoxBruteForce,
        bruteForceData,
        coulomb,
        unusedCellList,
        settings.potentialSettings
    );

    settings.waterModelSettings.set_waterInterModelByUser(
        WaterInterModel::SPC_E
    );
    auto simBoxCellList = makeHybridWaterBox();
    auto cellList       = makeCellList(simBoxCellList, settings);
    physicalData::PhysicalData cellListData;
    waterModel::InterWater     cellListWater(
        waterModel::makeInterWaterState<waterModel::SPCEInterParam>(),
        std::make_unique<waterModel::InterWaterStrategyCellList>(
            settings.hybridSettings
        ),
        settings.potentialSettings
    );

    cellListWater.calculate(
        simBoxCellList,
        cellListData,
        coulomb,
        cellList,
        settings.potentialSettings
    );
    resetForces(simBoxCellList);
    cellListWater.calculateQMMMForces(
        simBoxCellList,
        cellListData,
        coulomb,
        cellList,
        settings.potentialSettings
    );
    cellListWater.calculateHotspotSmoothingMMForces(
        simBoxCellList,
        cellListData,
        coulomb,
        cellList,
        settings.potentialSettings
    );

    EXPECT_TRUE(isfinite(bruteForceData.get_coulombEnergy()));
    EXPECT_TRUE(isfinite(bruteForceData.get_nonCoulombEnergy()));
    EXPECT_TRUE(isfinite(cellListData.get_coulombEnergy()));
    EXPECT_TRUE(isfinite(cellListData.get_nonCoulombEnergy()));
}

namespace
{
    /**
     * @brief 64 waters on a jittered 4x4x4 grid that fills the periodic box,
     * so that pairs sit in different cells and across the periodic boundary;
     * the hybrid zones cycle through all four types, the core and layer waters
     * are not active; with mixMolTypes every third molecule has moltype 2
     */
    molsys::SimulationBox makeSpreadWaterBox(bool mixMolTypes)
    {
        constexpr WaterGeometry geometry{
            .oh1   = 0.96 * angstrom,
            .oh2   = 0.98 * angstrom,
            .angle = 1.82 * rad
        };

        constexpr int  perAxis = 4;
        constexpr auto length  = 15.0 * angstrom;
        constexpr auto spacing = length / perAxis;

        molsys::SimulationBox   simBox;
        molsys::OrthorhombicBox orthoBox{{length, length, length}};
        simBox.setBox(orthoBox, false);
        simBox.set_waterType(kWaterType);

        const std::array zones = {
            molsys::HybridZone::CORE,
            molsys::HybridZone::LAYER,
            molsys::HybridZone::SMOOTHING,
            molsys::HybridZone::OUTER
        };

        int index = 0;
        for (int ix = 0; ix < perAxis; ++ix)
        {
            for (int iy = 0; iy < perAxis; ++iy)
            {
                for (int iz = 0; iz < perAxis; ++iz)
                {
                    const auto jitter = [index](double phase)
                    { return 0.4 * std::sin((7.0 * index) + phase); };

                    const Pos3D origin = {
                        (-0.5 * length) + (spacing * (ix + 0.5)) +
                            jitter(0.0) * angstrom,
                        (-0.5 * length) + (spacing * (iy + 0.5)) +
                            jitter(1.0) * angstrom,
                        (-0.5 * length) + (spacing * (iz + 0.5)) +
                            jitter(2.0) * angstrom
                    };

                    const auto zone = zones.at(static_cast<size_t>(index) % 4);
                    const auto active = zone == molsys::HybridZone::SMOOTHING ||
                                        zone == molsys::HybridZone::OUTER;

                    const auto molType = (mixMolTypes && index % 3 == 0)
                                             ? MolType{2}
                                             : kWaterType;

                    addWater(simBox, origin, geometry, zone, active, molType);
                    ++index;
                }
            }
        }

        return simBox;
    }
}   // namespace

namespace
{
    struct StrategyResult
    {
        EnergyPerMol         coulombEnergy{};
        EnergyPerMol         nonCoulombEnergy{};
        std::vector<Force3D> forces;
    };

    std::vector<Force3D> collectForces(molsys::SimulationBox &simulationBox)
    {
        auto forces = std::vector<Force3D>();

        for (const auto &molecule : simulationBox.getMolViews())
        {
            for (const auto &atom : molecule.get_atoms())
            {
                forces.push_back(atom.get_force());
            }
        }

        return forces;
    }

    std::vector<std::pair<Force3D, ShiftForce3D>> collectNonSmoothingForces(
        molsys::SimulationBox &simulationBox
    )
    {
        std::vector<std::pair<Force3D, ShiftForce3D>> forces;

        for (const auto &molecule : simulationBox.getMolViewsOutsideZone(
                 molsys::HybridZone::SMOOTHING
             ))
        {
            for (const auto &atom : molecule.get_atoms())
            {
                forces.emplace_back(atom.get_force(), atom.get_shiftForce());
            }
        }

        return forces;
    }

    /**
     * @brief runs one inter water strategy over the hybrid water box and
     * returns the energies and the forces after the given stage
     */
    template <typename Strategy>
    StrategyResult runInterWater(int stage, bool spread, Settings settings)
    {
        settings.generalSettings.set_jobTypeByUser(JobType::QMMM_MD);
        const HybridSettings hybridSettings;
        settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
        settings.potentialSettings.set_nonCoulombRadiusCutoffByUser(kCutoff);
        settings.potentialSettings.set_nonCoulombRadiusCutoffWaterByUser(
            kCutoff
        );
        PotentialSettingsUtils::setEnergyCutoff(
            settings.potentialSettings,
            0.0 / angstrom
        );
        PotentialSettingsUtils::setForceCutoff(
            settings.potentialSettings,
            0.0 / angstrom2
        );

        settings.waterModelSettings.set_waterInterModelByUser(
            WaterInterModel::SPC
        );

        const auto coulomb = std::make_shared<pot::CoulombShiftedPotential>(
            settings.potentialSettings
        );

        auto simulationBox =
            spread ? makeSpreadWaterBox(false) : makeHybridWaterBox();
        molsys::CellList           cellList;
        physicalData::PhysicalData physicalData;

        if constexpr (std::is_same_v<
                          Strategy,
                          waterModel::InterWaterStrategyCellList>)
        {
            cellList = makeCellList(simulationBox, settings);
        }

        waterModel::InterWater water(
            waterModel::makeInterWaterState<waterModel::SPCInterParam>(),
            std::make_unique<Strategy>(hybridSettings),
            settings.potentialSettings
        );

        water.calculate(
            simulationBox,
            physicalData,
            coulomb,
            cellList,
            settings.potentialSettings
        );

        if (stage >= 1)
        {
            resetForces(simulationBox);
            water.calculateQMMMForces(
                simulationBox,
                physicalData,
                coulomb,
                cellList,
                settings.potentialSettings
            );
        }

        if (stage >= 2)
        {
            const auto nonSmoothingForces =
                collectNonSmoothingForces(simulationBox);
            const auto forcesBeforeSmoothing = collectForces(simulationBox);

            water.calculateHotspotSmoothingMMForces(
                simulationBox,
                physicalData,
                coulomb,
                cellList,
                settings.potentialSettings
            );

            EXPECT_EQ(
                collectNonSmoothingForces(simulationBox),
                nonSmoothingForces
            );
            EXPECT_NE(collectForces(simulationBox), forcesBeforeSmoothing);
        }

        return {
            .coulombEnergy    = physicalData.get_coulombEnergy(),
            .nonCoulombEnergy = physicalData.get_nonCoulombEnergy(),
            .forces           = collectForces(simulationBox)
        };
    }

    void expectSameResult(
        const StrategyResult &bruteForce,
        const StrategyResult &cellList,
        const std::string    &stage
    )
    {
        EXPECT_NEAR(
            bruteForce.coulombEnergy.numerical_value_in(kcal_per_mol),
            cellList.coulombEnergy.numerical_value_in(kcal_per_mol),
            1e-9
        ) << stage;
        EXPECT_NEAR(
            bruteForce.nonCoulombEnergy.numerical_value_in(kcal_per_mol),
            cellList.nonCoulombEnergy.numerical_value_in(kcal_per_mol),
            1e-9
        ) << stage;

        ASSERT_EQ(bruteForce.forces.size(), cellList.forces.size()) << stage;

        for (size_t i = 0; i < bruteForce.forces.size(); ++i)
        {
            for (size_t axis = 0; axis < 3; ++axis)
            {
                EXPECT_NEAR(
                    bruteForce.forces[i][axis].numerical_value_in(
                        kcal_per_mol / angstrom
                    ),
                    cellList.forces[i][axis].numerical_value_in(
                        kcal_per_mol / angstrom
                    ),
                    1e-8
                ) << stage
                  << ", atom " << i << ", axis " << axis;
            }
        }
    }
}   // namespace

/**
 * @brief with the same water model the brute force and the cell list strategy
 * must give the same energies and forces, for the water-water interaction, the
 * QM/MM forces and the hotspot smoothing forces
 */
TEST(InterWater, BruteForceAndCellListGiveTheSameEnergiesAndForces)
{
    const std::array<std::pair<int, std::string>, 3> stages = {
        std::pair{0, std::string("water-water")},
        std::pair{1, std::string("QM/MM forces")},
        std::pair{2, std::string("hotspot smoothing")},
    };

    Settings settings;
    // the small box has all waters in one or two cells; the spread box has
    // pairs in neighbouring cells and across the periodic boundary
    for (const auto spread : {false, true})
    {
        for (const auto &[stage, stageName] : stages)
        {
            const auto name =
                std::string(spread ? "spread box, " : "small box, ") +
                stageName;

            const auto bruteForce =
                runInterWater<waterModel::InterWaterStrategyBruteForce>(
                    stage,
                    spread,
                    settings
                );
            const auto cellList =
                runInterWater<waterModel::InterWaterStrategyCellList>(
                    stage,
                    spread,
                    settings
                );

            // the comparison is only meaningful if the waters interact
            EXPECT_NE(bruteForce.coulombEnergy, EnergyPerMol::zero()) << name;
            EXPECT_NE(bruteForce.nonCoulombEnergy, EnergyPerMol::zero())
                << name;

            Force largestForce = Force::zero();
            for (const auto &force : bruteForce.forces)
            {
                largestForce = mstd::max(largestForce, mstd::abs(force[0]));
            }
            EXPECT_GT(
                largestForce.numerical_value_in(kcal_per_mol / angstrom),
                1e-3
            ) << name;

            expectSameResult(bruteForce, cellList, name);
        }
    }
}

TEST(PotentialTemplates, QmChargesAndOneWayInteractions)
{
    PotentialSettings potentialSettings;
    potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
    PotentialSettingsUtils::setEnergyCutoff(potentialSettings, 0.0 / angstrom);
    PotentialSettingsUtils::setForceCutoff(potentialSettings, 0.0 / angstrom2);

    HybridSettings           hybridSettings;
    pot::PotentialBruteForce potential{hybridSettings};
    potential.makeCoulombPotential(
        pot::CoulombShiftedPotential(potentialSettings)
    );
    potential.setNonCoulombPotential(makeNonCoulombPotential());

    molsys::OrthorhombicBox box(
        {15.0 * angstrom, 15.0 * angstrom, 15.0 * angstrom}
    );

    molsys::Molecule mol1{MolType{0}};
    mol1.set_moltype(MolType{1});
    molsys::Molecule mol2{MolType{0}};
    mol2.set_moltype(MolType{2});

    molsys::Atom atom1;
    atom1.set_position(linalg::Vec3D{0.0, 0.0, 0.0} * angstrom);
    atom1.set_partialCharge(-0.8 * elementary_charge);
    atom1.set_qmCharge(-0.9 * elementary_charge);
    atom1.set_atomType(AtomType{0});
    atom1.set_internalGlobalVDWType(VdwType{0});
    atom1.set_force(Force::zero());

    molsys::Atom atom2;
    atom2.set_position(linalg::Vec3D{1.2, 0.1, 0.0} * angstrom);
    atom2.set_partialCharge(0.4 * elementary_charge);
    atom2.set_atomType(AtomType{0});
    atom2.set_internalGlobalVDWType(VdwType{0});
    atom2.set_force(Force::zero());

    hybridSettings.set_useQMChargesByUser(true);
    const auto coulombEnergy = potential.calculateSingleCoulombInteraction<
        pot::QMChargeTag,
        pot::MMChargeTag>(
        box,
        atom1,
        atom2,
        potentialSettings.get_coulombConfig()
    );
    EXPECT_NE(coulombEnergy, EnergyPerMol::zero());
    EXPECT_EQ(atom1.get_force(), -atom2.get_force());

    atom1.set_force(Force::zero());
    atom2.set_force(Force::zero());
    const auto energies = potential.calculateSingleInteractionOneWay<
        pot::QMChargeTag,
        pot::MMChargeTag>(
        box,
        mol1,
        mol2,
        atom1,
        atom2,
        potentialSettings.get_coulombConfig()
    );
    EXPECT_NE(energies.first, EnergyPerMol::zero());
    EXPECT_NE(energies.second, EnergyPerMol::zero());
    EXPECT_NE(atom1.get_force(), Force3D::zero());
    EXPECT_EQ(atom2.get_force(), Force3D::zero());

    // Cross the periodic boundary to exercise shift forces as well. The
    // Coulomb-only one-way kernel must preserve existing forces on atom2.
    atom2.set_position(linalg::Vec3D{14.2, 0.1, 0.0} * angstrom);
    atom2.set_qmCharge(0.6 * elementary_charge);
    atom1.set_force(Force3D::zero());
    atom2.set_force(Force3D::zero());
    atom1.set_shiftForce(ShiftForce3D::zero());
    atom2.set_shiftForce(ShiftForce3D::zero());

    const auto referenceCoulombEnergy =
        potential.calculateSingleCoulombInteraction<
            pot::MMChargeTag,
            pot::QMChargeTag>(
            box,
            atom1,
            atom2,
            potentialSettings.get_coulombConfig()
        );
    const auto referenceForce      = atom1.get_force();
    const auto referenceShiftForce = atom1.get_shiftForce();
    const auto secondAtomForce     = atom2.get_force();
    atom1.set_force(Force3D::zero());
    atom1.set_shiftForce(ShiftForce3D::zero());
    atom2.set_shiftForce(referenceShiftForce);

    const auto oneWayCoulombEnergy =
        potential.calculateSingleCoulombInteractionOneWay<
            pot::MMChargeTag,
            pot::QMChargeTag>(
            box,
            atom1,
            atom2,
            potentialSettings.get_coulombConfig()
        );
    EXPECT_NE(referenceCoulombEnergy, EnergyPerMol::zero());
    EXPECT_NE(referenceForce, Force3D::zero());
    EXPECT_NE(referenceShiftForce, ShiftForce3D::zero());
    EXPECT_EQ(oneWayCoulombEnergy, referenceCoulombEnergy);
    EXPECT_EQ(atom1.get_force(), referenceForce);
    EXPECT_EQ(atom1.get_shiftForce(), referenceShiftForce);
    EXPECT_EQ(atom2.get_force(), secondAtomForce);
    EXPECT_EQ(atom2.get_shiftForce(), referenceShiftForce);

    hybridSettings.set_useQMChargesByUser(false);
    EXPECT_DOUBLE_EQ(
        potential.getPartialCharge<pot::QMChargeTag>(atom1).numerical_value_in(
            elementary_charge
        ),
        -0.8
    );
    EXPECT_DOUBLE_EQ(
        potential.getPartialCharge<pot::MMChargeTag>(atom2).numerical_value_in(
            elementary_charge
        ),
        0.4
    );
}

namespace
{
    /**
     * @brief runs the brute force or the cell list potential over the spread
     * box in the order of the QM/MM engine and returns the energies and forces
     * after the given stage
     *
     * @details the MM forces are calculated with every molecule active; for
     * the QM/MM stages the outer molecules are deactivated and the activation
     * is toggled (inner molecules inactive, outer ones active), and the cell
     * list indices are assigned again, as in QMMMMDEngine
     */
    template <typename Strategy>
    StrategyResult runPotential(int stage, Settings settings)
    {
        settings.generalSettings.set_jobTypeByUser(JobType::QMMM_MD);
        const HybridSettings hybridSettings;
        settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
        settings.potentialSettings.set_nonCoulombRadiusCutoffByUser(kCutoff);
        settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
        PotentialSettingsUtils::setEnergyCutoff(
            settings.potentialSettings,
            0.0 / angstrom
        );
        PotentialSettingsUtils::setForceCutoff(
            settings.potentialSettings,
            0.0 / angstrom2
        );

        auto simulationBox = makeSpreadWaterBox(true);
        configurator::HybridConfigurator::activateMolecules(simulationBox);

        molsys::CellList           cellList;
        physicalData::PhysicalData physicalData;

        if constexpr (std::is_same_v<Strategy, pot::PotentialCellList>)
        {
            cellList = makeCellList(simulationBox, settings);
        }

        Strategy potential(hybridSettings);
        potential.makeCoulombPotential(
            pot::CoulombShiftedPotential(settings.potentialSettings)
        );
        potential.setNonCoulombPotential(makeNonCoulombPotential());

        potential.calculateForces(
            simulationBox,
            physicalData,
            cellList,
            settings.waterModelSettings,
            settings.potentialSettings
        );

        if (stage >= 1)
        {
            configurator::HybridConfigurator::deactivateOuterMolecules(
                simulationBox
            );
            configurator::HybridConfigurator::toggleMoleculeActivation(
                simulationBox
            );

            if constexpr (std::is_same_v<Strategy, pot::PotentialCellList>)
            {
                cellList.assignMoleculeHybridZoneIndices();
                cellList.assignWaterMoleculeIndices(
                    simulationBox,
                    settings.waterModelSettings
                );
            }

            resetForces(simulationBox);
            potential.calculateQMMMForces(
                simulationBox,
                physicalData,
                cellList,
                settings.waterModelSettings,
                settings.potentialSettings
            );
        }

        if (stage >= 2)
        {
            const auto nonSmoothingForces =
                collectNonSmoothingForces(simulationBox);
            const auto forcesBeforeSmoothing = collectForces(simulationBox);

            potential.calculateHotspotSmoothingMMForces(
                simulationBox,
                physicalData,
                cellList,
                settings.waterModelSettings,
                settings.potentialSettings
            );

            EXPECT_EQ(
                collectNonSmoothingForces(simulationBox),
                nonSmoothingForces
            );
            EXPECT_NE(collectForces(simulationBox), forcesBeforeSmoothing);
        }

        return {
            .coulombEnergy    = physicalData.get_coulombEnergy(),
            .nonCoulombEnergy = physicalData.get_nonCoulombEnergy(),
            .forces           = collectForces(simulationBox)
        };
    }
}   // namespace

/**
 * @brief the brute force and the cell list potential must give the same
 * energies and forces on a box that fills the periodic cell, with and without
 * an intermolecular water model (which skips the water-water pairs), for the
 * MM forces, the QM/MM forces and the hotspot smoothing forces
 */
TEST(PotentialStrategies, BruteForceAndCellListGiveTheSameEnergiesAndForces)
{
    const std::array<std::pair<int, std::string>, 3> stages = {
        std::pair{0, std::string("MM forces")},
        std::pair{1, std::string("QM/MM forces")},
        std::pair{2, std::string("hotspot smoothing")},
    };

    Settings settings;
    for (const auto withWaterModel : {false, true})
    {
        if (withWaterModel)
        {
            settings.waterModelSettings.set_waterInterModelByUser(
                WaterInterModel::SPC
            );
        }

        for (const auto &[stage, stageName] : stages)
        {
            const auto name =
                std::string(
                    withWaterModel ? "water model, " : "no water model, "
                ) +
                stageName;

            const auto bruteForce =
                runPotential<pot::PotentialBruteForce>(stage, settings);
            const auto cellList =
                runPotential<pot::PotentialCellList>(stage, settings);

            EXPECT_NE(bruteForce.coulombEnergy, EnergyPerMol::zero()) << name;
            EXPECT_NE(bruteForce.nonCoulombEnergy, EnergyPerMol::zero())
                << name;

            Force largestForce = Force::zero();
            for (const auto &force : bruteForce.forces)
            {
                largestForce = mstd::max(largestForce, mstd::abs(force[0]));
            }
            EXPECT_GT(
                largestForce.numerical_value_in(kcal_per_mol / angstrom),
                1e-3
            ) << name;

            expectSameResult(bruteForce, cellList, name);
        }
    }
}

TEST(PotentialStrategies, HybridRegionsExerciseBruteForceAndCellList)
{
    Settings settings;
    settings.potentialSettings.set_nonCoulombRadiusCutoffByUser(kCutoff);
    settings.generalSettings.set_jobTypeByUser(JobType::QMMM_MD);
    HybridSettings hybridSettings;
    hybridSettings.set_useQMChargesByUser(true);
    settings.potentialSettings.setCoulombRadiusCutoffByUser(kCutoff);
    PotentialSettingsUtils::setEnergyCutoff(
        settings.potentialSettings,
        0.0 / angstrom
    );
    PotentialSettingsUtils::setForceCutoff(
        settings.potentialSettings,
        0.0 / angstrom2
    );

    auto                       simBoxBruteForce = makeHybridWaterBox();
    molsys::CellList           unusedCellList;
    physicalData::PhysicalData bruteForceData;
    pot::PotentialBruteForce   bruteForce{hybridSettings};
    bruteForce.makeCoulombPotential(
        pot::CoulombShiftedPotential(settings.potentialSettings)
    );
    bruteForce.setNonCoulombPotential(makeNonCoulombPotential());

    bruteForce.calculateForces(
        simBoxBruteForce,
        bruteForceData,
        unusedCellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );
    resetForces(simBoxBruteForce);
    bruteForce.calculateQMMMForces(
        simBoxBruteForce,
        bruteForceData,
        unusedCellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );
    bruteForce.calculateHotspotSmoothingMMForces(
        simBoxBruteForce,
        bruteForceData,
        unusedCellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );

    auto simBoxCellList = makeHybridWaterBox();
    auto cellList       = makeCellList(simBoxCellList, settings);
    physicalData::PhysicalData cellListData;
    pot::PotentialCellList     cellListPotential{hybridSettings};
    cellListPotential.makeCoulombPotential(
        pot::CoulombShiftedPotential(settings.potentialSettings)
    );
    cellListPotential.setNonCoulombPotential(makeNonCoulombPotential());

    cellListPotential.calculateForces(
        simBoxCellList,
        cellListData,
        cellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );
    resetForces(simBoxCellList);
    cellListPotential.calculateQMMMForces(
        simBoxCellList,
        cellListData,
        cellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );
    cellListPotential.calculateHotspotSmoothingMMForces(
        simBoxCellList,
        cellListData,
        cellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );

    EXPECT_TRUE(isfinite(bruteForceData.get_coulombEnergy()));
    EXPECT_TRUE(isfinite(bruteForceData.get_nonCoulombEnergy()));
    EXPECT_TRUE(isfinite(cellListData.get_coulombEnergy()));
    EXPECT_TRUE(isfinite(cellListData.get_nonCoulombEnergy()));
    EXPECT_NE(bruteForce.clone(), nullptr);
    EXPECT_NE(cellListPotential.clone(), nullptr);

    settings.waterModelSettings.set_waterInterModelByUser(
        WaterInterModel::SPC_E
    );
    auto filteredBox      = makeHybridWaterBox();
    auto filteredCellList = makeCellList(filteredBox, settings);
    physicalData::PhysicalData filteredData;
    cellListPotential.calculateQMMMForces(
        filteredBox,
        filteredData,
        filteredCellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );
    cellListPotential.calculateHotspotSmoothingMMForces(
        filteredBox,
        filteredData,
        filteredCellList,
        settings.waterModelSettings,
        settings.potentialSettings
    );

    EXPECT_TRUE(isfinite(filteredData.get_coulombEnergy()));
    EXPECT_TRUE(isfinite(filteredData.get_nonCoulombEnergy()));
}

TEST(SimulationBoxViews, ConstAndMutableWaterViewsFilterCorrectly)
{
    constexpr WaterGeometry geometry{
        .oh1   = 0.96 * angstrom,
        .oh2   = 0.96 * angstrom,
        .angle = 1.82 * rad
    };
    molsys::SimulationBox   simBox;
    molsys::OrthorhombicBox orthoBox{
        {15.0 * angstrom, 15.0 * angstrom, 15.0 * angstrom}
    };
    simBox.setBox(orthoBox, false);
    simBox.set_waterType(kWaterType);
    addWater(
        simBox,
        linalg::Vec3D{-2.0, 0.0, 0.0} * angstrom,
        geometry,
        molsys::HybridZone::OUTER
    );
    addWater(
        simBox,
        linalg::Vec3D{0.0, 0.0, 0.0} * angstrom,
        geometry,
        molsys::HybridZone::CORE,
        false
    );
    addWater(
        simBox,
        linalg::Vec3D{2.0, 0.0, 0.0} * angstrom,
        geometry,
        molsys::HybridZone::OUTER,
        true,
        MolType{2}
    );

    auto mutableOutsideView =
        simBox.getMolViewsOutsideZone(molsys::HybridZone::CORE);
    auto       mutableOutsideIt  = mutableOutsideView.begin();
    const auto mutableOutsideEnd = mutableOutsideView.end();

    EXPECT_TRUE(mutableOutsideIt != mutableOutsideEnd);
    EXPECT_EQ(mutableOutsideEnd - mutableOutsideIt, 2);

    size_t mutableOutside = 0;
    while (mutableOutsideIt != mutableOutsideEnd)
    {
        ++mutableOutside;
        ++mutableOutsideIt;
    }
    EXPECT_FALSE(mutableOutsideIt != mutableOutsideEnd);
    EXPECT_EQ(mutableOutside, 2);

    size_t mutableInactive = 0;
    for ([[maybe_unused]] auto molecule : simBox.getInactiveMolViews())
        ++mutableInactive;
    EXPECT_EQ(mutableInactive, 1);

    size_t mutableWater = 0;
    for ([[maybe_unused]] auto molecule : simBox.getWaterTypeMolViews())
        ++mutableWater;
    EXPECT_EQ(mutableWater, 1);

    const molsys::SimulationBox &constBox   = simBox;
    const auto                   activeView = constBox.getActiveMolViews();
    size_t                       active     = 0;
    for ([[maybe_unused]] const auto &molecule : activeView) ++active;
    EXPECT_EQ(active, 2);

    const auto waterView = constBox.getWaterTypeMolViews();
    size_t     water     = 0;
    for ([[maybe_unused]] const auto &molecule : waterView) ++water;
    EXPECT_EQ(water, 1);
    EXPECT_EQ(
        simBox.getMolView(MoleculeIndex{0})
            .get_atoms(MolecularAtomIndex{0})
            .get_atomicNumber(),
        AtomNumber{8}
    );
}
