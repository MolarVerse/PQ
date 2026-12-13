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

#include "output/cvOutput.hpp"

#include <format>
#include <iterator>
#include <string>
#include <type_traits>
#include <variant>

#include "cvs/bias/biasManager.hpp"
#include "units/units.hpp"

namespace out
{
    namespace
    {
        /**
         * @brief numerical value of a CV in the output unit (Angstrom for
         * distances, degrees for angles)
         */
        double cvValueInOutputUnit(const cv::AnyCVValueType &value)
        {
            return std::visit(
                [](const auto &quantity)
                {
                    using T = std::decay_t<decltype(quantity)>;
                    if constexpr (std::is_same_v<T, Angle>)
                    {
                        return quantity.numerical_value_in(deg);
                    }
                    else
                    {
                        return quantity.numerical_value_in(angstrom);
                    }
                },
                value
            );
        }
    }   // namespace

    /**
     * @brief writes the header of the file
     *
     * @details one comment line per bias with its parameters, followed by the
     * tab separated names of the columns: step, time, one column per CV, one
     * column per bias energy and the total bias energy
     *
     * @param biasManager The bias manager containing the bias information.
     */
    void CvOutput::_writeHeader(const cv::BiasManager &biasManager)
    {
        auto out = std::ostreambuf_iterator<char>(_getFilePointerAndOpen());

        for (const auto &biasEntry : biasManager.get_biasEntries())
        {
            std::format_to(out, "# {}\n", biasEntry.bias->describe());
        }

        std::format_to(out, "# step\ttime");

        for (const auto &cvEntry : biasManager.get_cvEntries())
        {
            std::format_to(out, "\t{}", cvEntry.label.get());
        }

        for (const auto &biasEntry : biasManager.get_biasEntries())
        {
            std::format_to(
                out,
                "\tbias_{}",
                biasEntry.bias->getCVLabel().get()
            );
        }

        std::format_to(out, "\tbias_total\n");
    }

    /**
     * @brief Writes the current state of the bias manager to the output.
     *
     * @details on the first call the header is written. Each line contains the
     * step, the time in ps, the value of every CV (Angstrom or degrees), the
     * energy of every bias and the total bias energy (kcal/mol).
     *
     * @param step The current simulation step.
     * @param simulationTime The current simulation time.
     * @param biasManager The bias manager containing the bias information.
     */
    void CvOutput::write(
        size_t                 step,
        const Time            &simulationTime,
        const cv::BiasManager &biasManager
    )
    {
        if (!_headerWritten)
        {
            _writeHeader(biasManager);
            _headerWritten = true;
        }

        auto out = std::ostreambuf_iterator<char>(_getFilePointerAndOpen());

        std::format_to(out, "{:10d}", step);
        std::format_to(out, "{:12.5f}", simulationTime.numerical_value_in(ps));

        for (const auto &cvEntry : biasManager.get_cvEntries())
        {
            std::format_to(
                out,
                "{:20.12f}",
                cvValueInOutputUnit(cvEntry.value)
            );
        }

        double totalEnergy = 0.0;
        for (const auto &biasEntry : biasManager.get_biasEntries())
        {
            const auto energy =
                biasEntry.energy.numerical_value_in(kcal_per_mol);
            totalEnergy += energy;
            std::format_to(out, "{:20.12f}", energy);
        }

        std::format_to(out, "{:20.12f}\n", totalEnergy);
    }
}   // namespace out
