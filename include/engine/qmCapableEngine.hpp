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

#ifndef ENGINE__QM_CAPABLE_ENGINE_HPP
#define ENGINE__QM_CAPABLE_ENGINE_HPP

#include <memory>
#include <mstd/utils.hpp>

namespace QM
{
    class QMRunner;
}   // namespace QM

namespace engine
{
    /**
     * @brief Data structure holding QM runner for QM capable engines
     *
     * @details This struct encapsulates the QM runner used by QM capable
     * engines, allowing for proper management and initialization of QM
     * functionality within the engine.
     */
    struct QMCapableEngineData
    {
        std::unique_ptr<QM::QMRunner> qmRunner;

        QMCapableEngineData();
        ~QMCapableEngineData();
    };

    /**
     * @class QMCapableEngine
     *
     * @brief Mixin class providing QM functionality to engines
     *
     * @details This class provides QM runner management functionality that can
     * be inherited by any engine that needs QM capabilities. It uses
     * composition to avoid inheritance dependencies between different engines.
     */
    class QMCapableEngine
    {
       private:
        std::unique_ptr<QM::QMRunner> _qmRunner;

       public:
        explicit QMCapableEngine(QMCapableEngineData& qmCapableEngineData);
        virtual ~QMCapableEngine();

       protected:
        INTERNAL_GETTER(_qmRunner);
    };

}   // namespace engine

#endif   // ENGINE__QM_CAPABLE_ENGINE_HPP
