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
#include "intraWater.hpp"
#include "molecule.hpp"
#include "moleculeType.hpp"
#include "settings.hpp"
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
        auto &simBox = simulationBox;
        simBox.set_waterType(kWaterType);

        molsys::MoleculeType waterType{kWaterType};
        waterType.setNumberOfAtoms(3);
        for (const auto &name : atomNames) waterType.add_atomNames(name);
        simBox.add_moleculeTypes(waterType);

        molsys::Molecule water{MolType{0}};
        water.set_moltype(kWaterType);

        std::vector<molsys::Atom> atoms;
        for (size_t i = 0; i < 3; ++i)
        {
            molsys::Atom atom;
            atom.set_partialCharge(Charge::zero());
            atom.set_position(Pos3D::zero());
            atoms.push_back(atom);
        }

        simBox.addMolecule({.molecule = water, .atoms = atoms});
    }

    void addWaterSystem(molsys::SimulationBox &simulationBox)
    {
        addWaterSystem(simulationBox, {"O", "H", "H"});
    }

    void configureNoInterModel(Settings &settings)
    {
        settings.generalSettings.set_jobTypeByUser(JobType::MM_MD);
        settings.waterModelSettings.set_waterInterModelByUser(
            WaterInterModel::NONE
        );
    }

    class TestWaterModelSetup : public TestSetup
    {
       protected:
        std::unique_ptr<waterModel::InterWater> _interWater;
        std::unique_ptr<waterModel::IntraWater> _intraWater;

        template <typename Parameter>
        void _setupInterModel(WaterInterModel model);
    };

    template <typename Parameter>
    void TestWaterModelSetup::_setupInterModel(WaterInterModel model)
    {
        const auto state = waterModel::makeInterWaterState<Parameter>();
        _simulationBox.getMolView(MoleculeIndex{0})
            .setPartialCharges(
                {state.oxygenCharge, state.hydrogenCharge, state.hydrogenCharge}
            );
        _settings->waterModelSettings.set_waterInterModelByUser(model);
        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater);
    }

}   // namespace

TEST_F(TestWaterModelSetup, waterModelSetupCoversAllIntermolecularModels)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    addWaterSystem(_simulationBox);

    _setupInterModel<waterModel::SPCInterParam>(WaterInterModel::SPC);
    _setupInterModel<waterModel::SPCEInterParam>(WaterInterModel::SPC_E);
    _setupInterModel<waterModel::SPCFwInterParam>(WaterInterModel::SPC_FW);
    _setupInterModel<waterModel::qSPCFwInterParam>(WaterInterModel::QSPC_FW);
    _setupInterModel<waterModel::SPCDCInterParam>(WaterInterModel::SPC_DC);
    _setupInterModel<waterModel::H2ODCInterParam>(WaterInterModel::H2O_DC);
    _setupInterModel<waterModel::TIP3PInterParam>(WaterInterModel::TIP3P);
    _setupInterModel<waterModel::OPC3InterParam>(WaterInterModel::OPC3);
    _setupInterModel<waterModel::SPCmTRInterParam>(WaterInterModel::SPC_MTR);

    _settings->generalSettings.activateCellListByUser();
    _setupInterModel<waterModel::TIP3PmTRInterParam>(WaterInterModel::TIP3P_MTR
    );
}

TEST_F(TestWaterModelSetup, waterModelSetupCoversAllIntramolecularModels)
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
    setup::setupWaterModel(
        *_settings,
        _simulationBox,
        *_forceField,
        *_constraints,
        _intraWater,
        _interWater
    );

    for (size_t i = 1; i < models.size(); ++i)
    {
        _settings->waterModelSettings.set_waterIntraModelByUser(models.at(i));
        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater);
    }

    EXPECT_EQ(_constraints->getNumberOfBondConstraints(), 18);
}

TEST_F(TestWaterModelSetup, waterModelSetupRejectsMissingWaterType)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater),

        exc::UserInputException,
        "Use of water model has been requested in the input file, but no water "
        "type is specified in the moldescriptor file."
    );
}

TEST_F(TestWaterModelSetup, waterModelSetupRejectsInvalidAtomOrder)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    addWaterSystem(_simulationBox, {"H", "O", "H"});
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater),

        exc::MolDescriptorException,
        "Water molecule type must have exactly 3 atoms in the following order: "
        "O (oxygen), H (hydrogen), H (hydrogen)."
    );
}

TEST_F(TestWaterModelSetup, waterModelSetupRejectsQmOnlyJobs)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::NONE
    );
    addWaterSystem(_simulationBox);
    _settings->generalSettings.set_jobTypeByUser(JobType::QM_MD);
    EXPECT_THROW_MSG(

        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater),

        exc::UserInputException,
        "Water models are not supported for QM-only job types."

    );
}

TEST_F(TestWaterModelSetup, waterModelSetupRejectsMismatchedCharges)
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

        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater),

        exc::UserInputException,
        "Water molecule partial charge mismatch for atom O: expected -0.82 e "
        "(according to SPC water model), got 0 e."
    );
}

TEST_F(TestWaterModelSetup, waterModelSetupRejectsWaterBondsInTopology)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::SPC_FW
    );
    addWaterSystem(_simulationBox);
    _settings->fileSettings.set_topologyFileByUser("topology.top");
    auto water = _simulationBox.getMolView(MoleculeIndex{0});
    _forceField->addBond(
        ff::BondForceField(
            water,
            water,
            MolecularAtomIndex{0},
            MolecularAtomIndex{1},
            BondId{0}
        )
    );

    EXPECT_THROW_MSG(

        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(_intraWater, _interWater),

        exc::UserInputException,
        "A water type molecule is included in the bond list of the topology "
        "file \"topology.top\" at entry number 1. Requesting the use of the "
        "\"SPC_FW\" "
        "intramolecular water type model expects the molecules of this moltype "
        "not to appear in the topology file."
    );
}

TEST_F(TestWaterModelSetup, waterModelSetupRejectsWaterAnglesInTopology)
{
    configureNoInterModel(*_settings);
    _settings->waterModelSettings.set_waterIntraModelByUser(
        WaterIntraModel::SPC_FW
    );
    addWaterSystem(_simulationBox);
    _settings->fileSettings.set_topologyFileByUser("topology.top");
    auto water = _simulationBox.getMolView(MoleculeIndex{0});
    _forceField->addAngle(
        ff::AngleForceField(
            {water, water, water},
            {MolecularAtomIndex{0},
             MolecularAtomIndex{1},
             MolecularAtomIndex{2}},
            AngleId{0}
        )
    );

    std::unique_ptr<waterModel::InterWater> interWaterModel;
    std::unique_ptr<waterModel::IntraWater> intraWaterModel;

    EXPECT_THROW_MSG(
        setup::WaterModelSetup(
            *_settings,
            _simulationBox,
            *_forceField,
            *_constraints
        )
            .setup(intraWaterModel, interWaterModel),
        exc::UserInputException,
        "A water type molecule is included in the angle list of the topology "
        "file \"topology.top\" at entry number 1. Requesting the use of the "
        "\"SPC_FW\" "
        "intramolecular water type model expects the molecules of this moltype "
        "not to appear in the topology file."
    );
}
