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

#include "constraintsSetup.hpp"

#include <format>

#include "constraintSettings.hpp"
#include "constraints.hpp"
#include "logOutput.hpp"
#include "mShakeReader.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"

namespace setup
{

    /**
     * @brief constructs a new Constraints Setup:: Constraints Setup object and
     * calls setup
     *
     * @param engine
     */
    void setupConstraints(
        const Settings           &settings,
        constraints::Constraints &constraints,
        molsys::SimulationBox    &simulationBox
    )
    {
        if (!settings.constraintSettings.isActive())
            return;

        out::LogOutput::get().writeSetup("Constraints", true);

        ConstraintsSetup constraintsSetup(settings, constraints, simulationBox);
        constraintsSetup.setup();
    }

    /**
     * @brief constructor
     *
     * @param engine
     */
    ConstraintsSetup::ConstraintsSetup(
        const Settings           &settings,
        constraints::Constraints &constraints,
        molsys::SimulationBox    &simulationBox
    )
        : _settings(settings),
          _constraints(constraints),
          _simulationBox(simulationBox)
    {
    }

    /**
     * @brief sets constraints data in constraints object
     *
     * @details sets tolerances, max iterations, reference bond lengths and
     * timestep
     */
    void ConstraintsSetup::setup()
    {
        setupRefBondLengths();
        setupMShake();
        setupDegreesOfFreedom();

        writeSetupInfo();
    }

    /**
     * @brief setup M-SHAKE
     *
     */
    void ConstraintsSetup::setupMShake()
    {
        if (!_settings->constraintSettings.isMShakeActivated())
            return;

        // TODO(97gamjak): https://github.com/MolarVerse/PQ/issues/1598 move
        // this to file reading section
        input::mShake::readMShake(
            _settings,
            _constraints.get(),
            _simulationBox.get()
        );

        _constraints->initMShake();
    }

    /**
     * @brief sets constraints reference bond lengths
     *
     */
    void ConstraintsSetup::setupRefBondLengths()
    {
        _constraints->calculateConstraintBondRefs(_simulationBox.get());
    }

    /**
     * @brief corrects the number of degrees of freedom for the constraints
     *
     */
    void ConstraintsSetup::setupDegreesOfFreedom()
    {
        _shakeConstraints = _constraints->getNumberOfBondConstraints();
        _mShakeConstraints =
            _constraints->getNumberOfMShakeConstraints(_simulationBox.get());

        auto dof  = _simulationBox->get_degreesOfFreedom();
        dof      -= _shakeConstraints;
        dof      -= _mShakeConstraints;

        _simulationBox->set_degreesOfFreedom(dof);
    }

    /**
     * @brief write setup information to log output
     *
     */
    void ConstraintsSetup::writeSetupInfo()
    {
        writeEnabled();

        const auto settings = _settings->constraintSettings;

        if (settings.isShakeLikeActive())
        {
            writeNConstraintBonds();
            writeTolerance();
        }

        if (settings.isShakeActivated())
            writeMaxIter();

        writeDof();
    }

    /**
     * @brief write enabled message to log output
     *
     */
    void ConstraintsSetup::writeEnabled()
    {
        const auto &settings = _settings->constraintSettings;

        std::string shakeMsg =
            settings.isShakeActivated() ? "enabled" : "disabled";
        std::string mShakeMsg =
            settings.isMShakeActivated() ? "enabled" : "disabled";

        shakeMsg  = std::format("SHAKE:   {}", shakeMsg);
        mShakeMsg = std::format("M-SHAKE: {}", mShakeMsg);

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(shakeMsg);
        logOutput.writeSetupInfo(mShakeMsg);
        logOutput.writeEmptyLine();
    }

    /**
     * @brief write degrees of freedom message to log output
     *
     */
    void ConstraintsSetup::writeDof()
    {
        const auto totalDof = _simulationBox->get_degreesOfFreedom();

        const auto shakeDofMsg =
            std::format("SHAKE DOF:   {}", _shakeConstraints);
        const auto mShakeDofMsg =
            std::format("M-SHAKE DOF: {}", _mShakeConstraints);
        const auto totalDofMsg = std::format("Total DOF:   {}", totalDof);

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(shakeDofMsg);
        logOutput.writeSetupInfo(mShakeDofMsg);
        logOutput.writeSetupInfo(totalDofMsg);
        logOutput.writeEmptyLine();
    }

    /**
     * @brief write tolerances message to log output
     *
     */
    void ConstraintsSetup::writeTolerance()
    {
        const auto &settings = _settings->constraintSettings;

        const auto shakeTolMsg =
            std::format("SHAKE Tolerance:  {}", settings.get_shakeTolerance());
        const auto rattleTolMsg =
            std::format("RATTLE Tolerance: {}", settings.get_rattleTolerance());

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(shakeTolMsg);
        logOutput.writeSetupInfo(rattleTolMsg);
        logOutput.writeEmptyLine();
    }

    /**
     * @brief write max iterations message to log output
     *
     */
    void ConstraintsSetup::writeMaxIter()
    {
        const auto &settings = _settings->constraintSettings;

        const auto shakeMaxIterMsg =
            std::format("SHAKE Max Iter:  {}", settings.get_shakeMaxIter());
        const auto rattleMaxIterMsg =
            std::format("RATTLE Max Iter: {}", settings.get_rattleMaxIter());

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(shakeMaxIterMsg);
        logOutput.writeSetupInfo(rattleMaxIterMsg);
        logOutput.writeEmptyLine();
    }

    /**
     * @brief write number of constraint bonds to log output
     *
     */
    void ConstraintsSetup::writeNConstraintBonds()
    {
        const auto nShakeBonds  = _constraints->getNumberOfBondConstraints();
        const auto nMShakeTypes = _constraints->getMShakeReferences().size();
        const auto nMShakeMols =
            _constraints->getNumberOfMShakeMolecules(_simulationBox.get());
        const auto nMShakeBonds =
            _constraints->getNumberOfMShakeConstraints(_simulationBox.get());

        const auto nShakeBondsMsg =
            std::format("Number of SHAKE bonds:       {}", nShakeBonds);
        const auto nMShakeTypesMsg =
            std::format("Number of M-SHAKE types:     {}", nMShakeTypes);
        const auto nMShakeMolsMsg =
            std::format("Number of M-SHAKE molecules: {}", nMShakeMols);
        const auto nMShakeBondsMsg =
            std::format("Number of M-SHAKE bonds:     {}", nMShakeBonds);

        auto &logOutput = out::LogOutput::get();

        logOutput.writeSetupInfo(nShakeBondsMsg);
        logOutput.writeSetupInfo(nMShakeTypesMsg);
        logOutput.writeSetupInfo(nMShakeMolsMsg);
        logOutput.writeSetupInfo(nMShakeBondsMsg);
        logOutput.writeEmptyLine();
    }

}   // namespace setup
