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

#include <type_traits>

#include "qmRunner.hpp"

namespace engine
{
    // the destructors below destroy a unique_ptr<QM::QMRunner>, which
    // requires the complete type
    // need otherwise clang-tidy complains of unused includes
    static_assert(std::is_destructible_v<QM::QMRunner>);

    QMCapableEngineData::QMCapableEngineData()  = default;
    QMCapableEngineData::~QMCapableEngineData() = default;

    /**
     * @brief Construct a new QM Capable Engine object
     *
     * @param qmCapableEngineData Pointer to the QMCapableEngineData containing
     * the QM runner.
     */
    QMCapableEngine::QMCapableEngine(QMCapableEngineData& qmCapableEngineData)
        : _qmRunner(std::move(qmCapableEngineData.qmRunner))
    {
    }

    QMCapableEngine::~QMCapableEngine() = default;

}   // namespace engine
