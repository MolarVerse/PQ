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

#include "qmCapableEngine.hpp"

#include "qmRunner.hpp"

namespace engine
{

    QMCapableEngine::QMCapableEngine() = default;

    QMCapableEngine::~QMCapableEngine() = default;

    /**
     * @brief Set the QM runner
     *
     * @details This function sets the QM runner for the engine by taking
     * ownership of the provided unique pointer. The QM runner is responsible
     * for executing quantum mechanical calculations as required by the engine.
     *
     * @param qmRunner Unique pointer to the QM runner to be set for the engine.
     */
    void QMCapableEngine::setQMRunner(std::unique_ptr<QM::QMRunner> qmRunner)
    {
        _qmRunner = std::move(qmRunner);
    }

}   // namespace engine
