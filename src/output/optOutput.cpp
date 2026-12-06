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

#include "optOutput.hpp"

#include <format>

#include "optimizer.hpp"
#include "units/units.hpp"

namespace out
{

    /**
     * @brief write the output file
     *
     * @param step
     * @param optimizer
     */
    void OptOutput::write(size_t step, const opt::Optimizer& optimizer)
    {
        const auto& conv = optimizer.getConvergence();

        const auto stepStr  = std::format("{:8d}\t", step);
        const auto absEnStr = std::format(
            "{:.8e}\t",
            conv.getAbsEnergy().numerical_value_in(kcal_per_mol)
        );
        const auto relEnStr = std::format(
            "{:.8e}\t",
            conv.getRelEnergy().numerical_value_in(one)
        );
        const auto maxForceStr = std::format(
            "{:.8e}\t",
            conv.getAbsMaxForce().numerical_value_in(kcal_per_mol / angstrom)
        );
        const auto rmsForceStr = std::format(
            "{:.8e}\t",
            conv.getAbsRMSForce().numerical_value_in(kcal_per_mol / angstrom)
        );

        _getFilePointerAndOpen() << stepStr;
        _getFilePointerAndOpen() << absEnStr;
        _getFilePointerAndOpen() << relEnStr;
        _getFilePointerAndOpen() << maxForceStr;
        _getFilePointerAndOpen() << rmsForceStr;

        const auto convStrategy = conv.getEnConvStrategy();

        const auto isEnergyConvEnabled   = conv.isEnergyConvEnabled();
        const auto isMaxForceConvEnabled = conv.isMaxForceConvEnabled();
        const auto isRMSForceConvEnabled = conv.isRMSForceConvEnabled();

        auto isRelEnergyEnabled = false;
        auto isAbsEnergyEnabled = false;

        if (isEnergyConvEnabled)
        {
            using enum ConvStrategy;

            if (convStrategy == RIGOROUS || convStrategy == LOOSE)
            {
                isRelEnergyEnabled = true;
                isAbsEnergyEnabled = true;
            }
            else if (convStrategy == ABSOLUTE)
            {
                isAbsEnergyEnabled = true;
            }
            else if (convStrategy == RELATIVE)
            {
                isRelEnergyEnabled = true;
            }
        }

        const auto isRelEnConv    = conv.isRelEnergyConv();
        const auto isAbsEnConv    = conv.isAbsEnergyConv();
        const auto isMaxForceConv = conv.isAbsMaxForceConv();
        const auto isRMSForceConv = conv.isAbsRMSForceConv();

        auto isRelEnConvInt    = isRelEnConv ? 1 : -1;
        auto isAbsEnConvInt    = isAbsEnConv ? 1 : -1;
        auto isMaxForceConvInt = isMaxForceConv ? 1 : -1;
        auto isRMSForceConvInt = isRMSForceConv ? 1 : -1;

        isRelEnConvInt    = isRelEnergyEnabled ? isRelEnConvInt : 0;
        isAbsEnConvInt    = isAbsEnergyEnabled ? isAbsEnConvInt : 0;
        isMaxForceConvInt = isMaxForceConvEnabled ? isMaxForceConvInt : 0;
        isRMSForceConvInt = isRMSForceConvEnabled ? isRMSForceConvInt : 0;

        _getFilePointerAndOpen() << std::format("{:3d}\t", isRelEnConvInt);
        _getFilePointerAndOpen() << std::format("{:3d}\t", isAbsEnConvInt);
        _getFilePointerAndOpen() << std::format("{:3d}\t", isMaxForceConvInt);
        _getFilePointerAndOpen() << std::format("{:3d}\t", isRMSForceConvInt);

        _getFilePointerAndOpen() << std::format(
            "{:.8e}\t",
            conv.getRelEnergyConvThreshold().numerical_value_in(one)
        );
        _getFilePointerAndOpen() << std::format(
            "{:.8e}\t",
            conv.getAbsEnergyConvThreshold().numerical_value_in(kcal_per_mol)
        );
        _getFilePointerAndOpen() << std::format(
            "{:.8e}\t",
            conv.getAbsMaxForceConvThreshold().numerical_value_in(
                kcal_per_mol / angstrom
            )
        );
        _getFilePointerAndOpen() << std::format(
            "{:.8e}\n",
            conv.getAbsRMSForceConvThreshold().numerical_value_in(
                kcal_per_mol / angstrom
            )
        );

        _getFilePointerAndOpen().flush();
    }

}   // namespace out
