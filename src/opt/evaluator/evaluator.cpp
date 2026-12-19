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

#include "evaluator.hpp"

#include "exceptions.hpp"
#include "potential.hpp"

namespace opt
{
    /**
     * @brief Construct a new Evaluator object with the given settings
     *
     * @param settings - Reference to the Settings object
     */
    Evaluator::Evaluator(const Settings& settings) : _settings(settings) {}

    Evaluator::~Evaluator() = default;

    /**
     * @brief Check if the evaluator supports analytic Hessian calculation
     *
     * @return true
     * @return false
     */
    bool Evaluator::supportsAnalyticHessian() const { return false; }

    /**
     * @brief Calculate the analytic Hessian matrix
     *
     * @throws exc::UserInputException if the evaluator does not support
     * analytic Hessian calculation
     *
     * @return Hessian
     */
    Hessian Evaluator::calculateAnalyticHessian()
    {
        throw exc::UserInputException(
            "The selected evaluator does not support analytic Hessian "
            "generation."
        );
    }

    const Settings& Evaluator::_getSettings() const { return _settings.get(); }
}   // namespace opt
