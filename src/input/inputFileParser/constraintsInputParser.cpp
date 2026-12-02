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

#include "constraintsInputParser.hpp"

#include <cstddef>
#include <optional>

#include "constraintSettings.hpp"
#include "enums/shake.hpp"
#include "inputKeyAdapter.hpp"
#include "keyMetaData.hpp"
#include "keyRegistry.hpp"
#include "rangeValidator.hpp"
#include "units/units.hpp"

namespace input
{

    /**
     * @brief Construct a new Input File Parser Constraints:: Input File Parser
     * Constraints object
     *
     * @details following keywords are added to the _keywordFuncMap,
     * _keywordRequiredMap and _keywordCountMap: 1) shake "<on/off>" 2)
     * shake-tolerance "<double>" 3) shake-iter "<size_t>" 4) rattle-iter
     * "<size_t>" 5) rattle-tolerance "<double>"
     *
     * @param constraintSettings Reference to the ConstraintSettings object
     * which will be used to configure the constraints based on the parsed
     * input keywords.
     *
     */
    ConstraintsInputParser::ConstraintsInputParser(
        ConstraintSettings &constraintSettings
    )
        : _constraintSettings{constraintSettings}
    {
        addShakeActivatedKeyword();
        addShakeToleranceKeyword();
        addShakeIterationKeyword();
        addRattleIterationKeyword();
        addRattleToleranceKeyword();
        addMShakeToleranceKeyword();
        addMShakeIterationKeyword();
        addOptRattleTimeStepKeyword();
        addDistanceConstraintActivatedKeyword();
    }

    /**
     * @brief add the shake activated keyword to the parser
     *
     * @details default value is "off"
     */
    void ConstraintsInputParser::addShakeActivatedKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "shake",
            .title       = "Shake activation",
            .description = "Keyword to activate or deactivate shake constraints"
        };

        const auto defaultValue = ShakeType::OFF;

        const auto setValue = [this](auto value)
        {
            switch (value)
            {
                case ShakeType::ON:
                case ShakeType::SHAKE:
                {
                    _constraintSettings->activateShakeByUser();
                    break;
                }
                case ShakeType::OFF:
                {
                    _constraintSettings->deactivateShakeByUser();
                    _constraintSettings->deactivateMShakeByUser();
                    break;
                }
                case ShakeType::MSHAKE:
                {
                    _constraintSettings->activateMShakeByUser();
                    _constraintSettings->activateShakeByUser();
                    break;
                }
            }
        };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<ShakeType>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue
            }
        );

        addKeyword("shake", adapt(key), false);
    }

    /**
     * @brief add the shake tolerance keyword to the parser
     *
     * @details default value is 1e-8
     */
    void ConstraintsInputParser::addShakeToleranceKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "shake-tolerance",
            .title       = "Shake tolerance",
            .description = "Keyword to set the shake tolerance"
        };

        const auto defaultValue = 1e-8;

        const RangeValidator<double, Greater::GT> rangeValidator{
            0.0,
            std::nullopt
        };

        const auto setValue = [this](auto value)
        { _constraintSettings->set_shakeToleranceByUser(value); };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<double>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("shake-tolerance", adapt(key), false);
    }

    /**
     * @brief add the shake iteration keyword to the parser
     *
     * @details default value is 20
     */
    void ConstraintsInputParser::addShakeIterationKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "shake-iter",
            .title = "Shake iteration",
            .description =
                "Keyword to set the maximum number of shake iterations"
        };

        const auto defaultValue = 20;

        const RangeValidator<size_t> rangeValidator{1, std::nullopt};

        const auto setValue = [this](auto value)
        { _constraintSettings->set_shakeMaxIterByUser(value); };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<size_t>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("shake-iter", adapt(key), false);
    }

    /**
     * @brief add the rattle tolerance keyword to the parser
     *
     * @details default value is 1e-8
     */
    void ConstraintsInputParser::addRattleToleranceKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "rattle-tolerance",
            .title       = "Rattle tolerance",
            .description = "Keyword to set the rattle tolerance",
            .unit        = "g_per_mol / s"
        };

        const auto defaultValue = 1e-8;

        const RangeValidator<double, Greater::GT> rangeValidator{
            0.0,
            std::nullopt
        };

        const auto setValue = [this](auto value)
        {
            _constraintSettings->set_rattleToleranceByUser(
                value * g_per_mol / s
            );
        };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<double>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("rattle-tolerance", adapt(key), false);
    }

    /**
     * @brief adding Rattle iteration keyword
     *
     * @details default value is 20
     */
    void ConstraintsInputParser::addRattleIterationKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "rattle-iter",
            .title = "Rattle iteration",
            .description =
                "Keyword to set the maximum number of rattle iterations"
        };

        const auto defaultValue = 20;

        const RangeValidator<size_t> rangeValidator{1, std::nullopt};

        const auto setValue = [this](auto value)
        { _constraintSettings->set_rattleMaxIterByUser(value); };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<size_t>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("rattle-iter", adapt(key), false);
    }

    /**
     * @brief adding MShake tolerance keyword
     *
     * @details default value is 1e-8
     */
    void ConstraintsInputParser::addMShakeToleranceKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "mshake-tolerance",
            .title       = "MShake tolerance",
            .description = "Keyword to set the MShake tolerance"
        };

        const auto defaultValue = 1e-8;

        const RangeValidator<double, Greater::GT> rangeValidator{
            0.0,
            std::nullopt
        };

        const auto setValue = [this](auto value)
        { _constraintSettings->set_mshakeToleranceByUser(value); };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<double>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("mshake-tolerance", adapt(key), false);
    }

    /**
     * @brief adding the geometry optimization RATTLE time step keyword
     *
     * @details default value is 1.0 fs
     */
    void ConstraintsInputParser::addOptRattleTimeStepKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "opt-rattle-timestep",
            .title = "Optimization RATTLE time step",
            .description =
                "Keyword to set the time step that turns the forces into the "
                "velocities RATTLE projects in a geometry optimization",
            .unit = "fs"
        };

        const auto defaultValue = 1.0;

        const RangeValidator<double, Greater::GT> rangeValidator{
            0.0,
            std::nullopt
        };

        const auto setValue = [this](auto value)
        { _constraintSettings->set_optRattleTimeStepByUser(value * fs); };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<double>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("opt-rattle-timestep", adapt(key), false);
    }

    /**
     * @brief adding MShake iteration keyword
     *
     * @details default value is 20
     */
    void ConstraintsInputParser::addMShakeIterationKeyword()
    {
        const auto metaData = KeyMetadata{
            .name  = "mshake-iter",
            .title = "MShake iteration",
            .description =
                "Keyword to set the maximum number of MShake iterations"
        };

        const auto defaultValue = 20;

        const RangeValidator<size_t> rangeValidator{1, std::nullopt};

        const auto setValue = [this](auto value)
        { _constraintSettings->set_mshakeMaxIterByUser(value); };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<size_t>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue,
                .validators   = {makeShared(rangeValidator)}
            }
        );

        addKeyword("mshake-iter", adapt(key), false);
    }

    /**
     * @brief adding distance constraint activated keyword
     *
     * @details default value is false
     */
    void ConstraintsInputParser::addDistanceConstraintActivatedKeyword()
    {
        const auto metaData = KeyMetadata{
            .name        = "distance-constraints",
            .title       = "Distance constraint activated",
            .description = "Keyword to activate the distance constraint"
        };

        const auto defaultValue = false;

        const auto setValue = [this](auto value)
        {
            if (value)
                _constraintSettings->activateDistanceConstraintsByUser();
            else
                _constraintSettings->deactivateDistanceConstraintsByUser();
        };

        auto &key = _getRegistry().registerKey(
            KeyRegistry<bool>{
                .metadata     = metaData,
                .defaultValue = defaultValue,
                .onSet        = setValue
            }
        );

        addKeyword("distance-constraints", adapt(key), false);
    }

}   // namespace input
