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

#include "qmmdEngine.hpp"

#include "qmRunner.hpp"
#include "settings.hpp"

namespace engine
{

    QMMDEngine::~QMMDEngine() = default;

    /**
     * @brief Construct a new QM MD Engine object
     *
     * @param settings Reference to the simulation settings
     * @param engineData Reference to the engine data
     * @param mdEngineData Reference to the MD engine data
     * @param qmCapableEngineData Reference to the QM capable engine data
     */
    QMMDEngine::QMMDEngine(
        const Settings      &settings,
        EngineData          &engineData,
        MDEngineData        &mdEngineData,
        QMCapableEngineData &qmCapableEngineData
    )
        : MDEngine(settings, engineData, mdEngineData),
          QMCapableEngine(qmCapableEngineData)
    {
    }

    /**
     * @brief calculate QM forces
     *
     */
    void QMMDEngine::calculateForces()
    {
        _get_qmRunner()->run(
            *_get_simulationBox(),
            *_get_physicalData(),
            _get_settings()->fileSettings,
            _get_settings()->hybridSettings
        );
    }
}   // namespace engine
