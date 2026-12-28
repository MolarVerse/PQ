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
#include <mstd/error.hpp>
#include <string>
#include <type_traits>
#include <variant>

#include "cvs/bias/bias.hpp"
#include "cvs/bias/biasManager.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"

namespace out
{
    namespace
    {
        /**
         * @brief numerical value of a CV in the output unit (Angstrom for
         * distances, degrees for angles)
         *
         * @note there is no flexible output unit handling for CV values yet
         */
        double cvValueInOutputUnit(const cv::AnyCVValueType &value)
        {
            return std::visit(
                [](const auto &quantity)
                {
                    if constexpr (std::is_same_v<
                                      std::decay_t<decltype(quantity)>,
                                      Angle>)
                    {
                        return quantity.numerical_value_in(deg);
                    }
                    else if constexpr (std::is_same_v<
                                           std::decay_t<decltype(quantity)>,
                                           Distance>)
                    {
                        return quantity.numerical_value_in(angstrom);
                    }
                    else
                    {
                        static_assert(
                            mstd::always_false<decltype(quantity)>{},
                            "Unsupported CV value type"
                        );
                    }
                },
                value
            );
        }

        /**
         * @brief label of the output unit of a CV
         */
        std::string cvUnitLabel(const cv::AnyCVValueType &value)
        {
            return std::holds_alternative<Angle>(value) ? "deg" : "Angstrom";
        }
    }   // namespace

    /**
     * @brief writes the header of the file
     *
     * @details one comment line per bias with its number and parameters,
     * followed by the names of the columns with their units: step, time, one
     * column per CV, one column per bias energy and the total bias energy. The
     * names of the bias columns start with the number of the bias, as several
     * biases can act on the same CV.
     *
     * @param biasManager The bias manager containing the bias information.
     */
    void CvOutput::_writeHeader(const cv::BiasManager &biasManager)
    {
        auto out = std::ostreambuf_iterator<char>(_getFilePointerAndOpen());

        const auto &biasEntries = biasManager.get_biasEntries();
        const auto  energyUnit  = unitLabel(
            _get_unitSettings().getPQOutputUnits().energy,
            UnitLabelStyle::Symbol
        );

        for (size_t index = 0; index < biasEntries.size(); ++index)
        {
            std::format_to(
                out,
                "# bias {}: {}\n",
                index + 1,
                biasEntries[index].bias->getDescription()
            );
        }

        std::format_to(out, "# step time[ps]");

        for (const auto &cvEntry : biasManager.get_cvEntries())
        {
            std::format_to(
                out,
                " {}[{}]",
                cvEntry.label.get(),
                cvUnitLabel(cvEntry.value)
            );
        }

        for (size_t index = 0; index < biasEntries.size(); ++index)
        {
            std::format_to(
                out,
                " bias_{}_{}[{}]",
                index + 1,
                biasEntries[index].bias->getCVLabel().get(),
                energyUnit
            );
        }

        std::format_to(out, " bias_total[{}]\n", energyUnit);
    }

    /**
     * @brief Writes the current state of the bias manager to the output.
     *
     * @details on the first call the header is written. Each line contains the
     * step, the time in ps, the value of every CV (Angstrom or degrees), the
     * energy of every bias and the total bias energy (in the energy unit of the
     * output, kcal/mol by default).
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

        const auto &units = _get_unitSettings().getPQOutputUnits();

        double totalEnergy = 0.0;
        for (const auto &biasEntry : biasManager.get_biasEntries())
        {
            const auto energy  = toUnit(biasEntry.energy, units.energy);
            totalEnergy       += energy;
            std::format_to(out, "{:20.12f}", energy);
        }

        std::format_to(out, "{:20.12f}\n", totalEnergy);
    }
}   // namespace out
