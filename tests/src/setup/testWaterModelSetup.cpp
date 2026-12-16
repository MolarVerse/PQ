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
#include <memory>
#include <string>
#include <vector>

#include "angleForceField.hpp"
#include "atom.hpp"
#include "bondForceField.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "interWater.hpp"
#include "interWaterParameters.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "strongTypes.hpp"
#include "testSetup.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "waterModelSettings.hpp"
#include "waterModelSetup.hpp"

namespace
{
    constexpr MolType kWaterType{1};

    void addWaterSystem(
        molsys::SimulationBox          &simulationBox,
        const std::vector<std::string> &atomNames
    )
    {
        simulationBox.setWaterType(kWaterType);

        molsys::MoleculeType waterType{kWaterType};
        waterType.setNumberOfAtoms(3);
        for (const auto &name : atomNames) waterType.addAtomName(name);
        simulationBox.addMoleculeType(waterType);

        molsys::Molecule water;
        water.setMoltype(kWaterType);

        for (size_t i = 0; i < 3; ++i)
        {
            auto atom = std::make_shared<molsys::Atom>();
            atom->setPartialCharge(Charge::zero());
            atom->setPosition(Pos3D::zero());
            water.addAtom(atom);
            simulationBox.addAtom(atom);
        }

        simulationBox.addMolecule(water);
    }

    void addWaterSystem(molsys::SimulationBox &simulationBox)
    {
        addWaterSystem(simulationBox, {"O", "H", "H"});
    }

    template <typename Parameter>
    void setupInterModel(
        engine::MDEngine      &engine,
        molsys::SimulationBox &simulationBox,
        Settings              &settings,
        WaterInterModel        model
    )
    {
        const auto state = waterModel::makeInterWaterState<Parameter>();
        simulationBox.getMolecule(0).setPartialCharges(
            {state.oxygenCharge, state.hydrogenCharge, state.hydrogenCharge}
        );
        settings.waterModelSettings.set_waterInterModelByUser(model);
        setup::WaterModelSetup(settings, engine, simulationBox).setup();
    }

    void configureNoInterModel(Settings &settings)
    {
        settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
        settings.waterModelSettings.set_waterInterModelByUser(
            WaterInterModel::NONE
        );
    }

}   // namespace

TEST_F(TestSetup, waterModelSetupCoversAllIntermolecularModels)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    addWaterSystem(_simulationBox);

    setupInterModel<waterModel::SPCInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::SPC
    );
    setupInterModel<waterModel::SPCEInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::SPC_E
    );
    setupInterModel<waterModel::SPCFwInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::SPC_FW
    );
    setupInterModel<waterModel::qSPCFwInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::QSPC_FW
    );
    setupInterModel<waterModel::SPCDCInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::SPC_DC
    );
    setupInterModel<waterModel::H2ODCInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::H2O_DC
    );
    setupInterModel<waterModel::TIP3PInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::TIP3P
    );
    setupInterModel<waterModel::OPC3InterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::OPC3
    );
    setupInterModel<waterModel::SPCmTRInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::SPC_MTR
    );

    _settings->generalSettings.activateCellListByUser();
    setupInterModel<waterModel::TIP3PmTRInterParam>(
        *_mdEngine,
        _simulationBox,
        *_settings,
        WaterInterModel::TIP3P_MTR
    );
}

TEST_F(TestSetup, waterModelSetupCoversAllIntramolecularModels)
{
    configureNoInterModel(*_settings);
    addWaterSystem(_simulationBox);

    constexpr std::array models{
        WaterIntraModel::SPC,
        WaterIntraModel::SPC_E,
        WaterIntraModel::SPC_FW,
        WaterIntraModel::QSPC_FW,
        WaterIntraModel::SPC_DC,
        WaterIntraModel::H2O_DC,
        WaterIntraModel::TIP3P,
        WaterIntraModel::OPC3,
        WaterIntraModel::SPC_MTR,
        WaterIntraModel::TIP3P_MTR,
        WaterIntraModel::NONE,
    };

    _settings->waterModelSettings.set_waterIntraModelByUser(models.front());
    setup::setupWaterModel(*_settings, *_mdEngine, _simulationBox);

    for (size_t i = 1; i < models.size(); ++i)
    {
        _settings->waterModelSettings.set_waterIntraModelByUser(models.at(i));
        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup();
    }

    const auto &constraints = _mdEngine->get_constraints();
    EXPECT_EQ(constraints.getNumberOfBondConstraints(), 18);
}

TEST_F(TestSetup, waterModelSetupRejectsMissingWaterType)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup(),

        exc::UserInputException,
        "Use of water model has been requested in the input file, but no water "
        "type is specified in the moldescriptor file."
    );
}

TEST_F(TestSetup, waterModelSetupRejectsInvalidAtomOrder)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    addWaterSystem(_simulationBox, {"H", "O", "H"});
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup(),

        exc::MolDescriptorException,
        "Water molecule type must have exactly 3 atoms in the following order: "
        "O (oxygen), H (hydrogen), H (hydrogen)."
    );
}

TEST_F(TestSetup, waterModelSetupRejectsQmOnlyJobs)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    addWaterSystem(_simulationBox);
    _settings->generalSettings.set_jobTypeByUser(JobType::QM_MD);
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup(),

        exc::UserInputException,
        "Water models are not supported for QM-only job types."

    );
}

TEST_F(TestSetup, waterModelSetupRejectsMismatchedCharges)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    _settings->waterModelSettings.set_waterInterModelByUser(
        WaterInterModel::SPC
    );
    addWaterSystem(_simulationBox);
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup(),

        exc::UserInputException,
        "Water molecule partial charge mismatch for atom O: expected -0.82 e "
        "(according to SPC water model), got 0 e."
    );
}

TEST_F(TestSetup, waterModelSetupRejectsWaterBondsInTopology)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::SPC_FW
    );
    addWaterSystem(_simulationBox);
    _settings->fileSettings.set_topologyFileByUser("topology.top");
    auto *water = &_simulationBox.getMolecule(0);
    _mdEngine->getForceField()->addBond(
        ff::BondForceField(water, water, AtomIndex{0}, AtomIndex{1}, BondId{0})
    );

    EXPECT_THROW_MSG(

        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup(),

        exc::UserInputException,
        "A water type molecule is included in the bond list of the topology "
        "file \"topology.top\" at entry number 1. Requesting the use of the "
        "\"SPC_FW\" "
        "intramolecular water type model expects the molecules of this moltype "
        "not to appear in the topology file."
    );
}

TEST_F(TestSetup, waterModelSetupRejectsWaterAnglesInTopology)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::SPC_FW
    );
    addWaterSystem(_simulationBox);
    _settings->fileSettings.set_topologyFileByUser("topology.top");
    auto *water = &_simulationBox.getMolecule(0);
    _mdEngine->getForceField()->addAngle(
        ff::AngleForceField(
            {water, water, water},
            {AtomIndex{0}, AtomIndex{1}, AtomIndex{2}},
            AngleId{0}
        )
    );

    EXPECT_THROW_MSG(

        setup::WaterModelSetup(*_settings, *_mdEngine, _simulationBox).setup(),

        exc::UserInputException,
        "A water type molecule is included in the angle list of the topology "
        "file \"topology.top\" at entry number 1. Requesting the use of the "
        "\"SPC_FW\" "
        "intramolecular water type model expects the molecules of this moltype "
        "not to appear in the topology file."
    );
}
