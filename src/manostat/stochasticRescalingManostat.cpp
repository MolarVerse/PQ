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

#include "stochasticRescalingManostat.hpp"

#include <algorithm>
#include <cmath>
#include <mstd/units.hpp>

#include "enums/manostat.hpp"
#include "globalTimer.hpp"
#include "manostatSettings.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace manostat
{
    /**
     * @brief Construct a new Stochastic Rescaling Manostat object
     *
     * @param settings The settings for the manostat
     * @param generalSettings The general settings for the simulation
     */
    StochasticRescalingManostat::StochasticRescalingManostat(
        const ManostatSettings &settings,
        const GeneralSettings  &generalSettings
    )
        : Manostat(settings),
          _rng(rng::RandomNumberGenerator::create(generalSettings))
    {
    }

    /**
     * @brief apply Stochastic Rescaling manostat for NPT ensemble
     *
     * @param simulationBox
     * @param physicalData
     * @param targetTemperature The target temperature for the system
     * @param timeStep the integration time step used for velocity updates
     * @param coulombRadiusCutoff The Coulomb radius cut-off distance used to
     * check for interactions beyond the specified cut-off
     */
    void StochasticRescalingManostat::applyManostat(
        molsys::SimulationBox      &simulationBox,
        physicalData::PhysicalData &physicalData,
        const Temperature          &targetTemperature,
        const Time                 &timeStep,
        const Distance             &coulombRadiusCutoff
    )
    {
        auto _ = scopedTimer(TimerId::Manostat, "Stochastic Rescaling");

        calculatePressure(simulationBox, physicalData);

        const auto mu =
            calculateMu(simulationBox.getVolume(), targetTemperature, timeStep);

        _validateScaling(simulationBox, mu, coulombRadiusCutoff);

        // Reconstruction temporarily unwraps atoms. Molecule::scale() below
        // wraps every position into the resized box.
        auto reconstructMolecule = [&simulationBox](auto molecule)
        {
            molecule.get_molInfo()->reconstructAtomsAroundCenterOfMass(
                *simulationBox.get_box()
            );
        };

        std::ranges::for_each(simulationBox.getMolViews(), reconstructMolecule);

        const auto &box        = *simulationBox.get_box();
        const auto  muSimSpace = _toSimSpaceScaling(mu, box);
        const auto  invMuSim   = inverse(muSimSpace);

        simulationBox.scaleBox(mu);
        simulationBox.checkCoulRadiusCutoff(
            ExceptionType::ManostatError,
            coulombRadiusCutoff
        );

        physicalData.set_volume(simulationBox.getVolume());
        physicalData.set_density(simulationBox.get_density());

        auto scalePositions = [&muSimSpace, &box](auto molecule)
        { molecule.get_molInfo()->scale(muSimSpace, box); };

        auto scaleVelocities = [&invMuSim](auto molecule)
        { molecule.get_molInfo()->scaleVelocity(invMuSim); };

        std::ranges::for_each(simulationBox.getMolViews(), scalePositions);
        std::ranges::for_each(simulationBox.getMolViews(), scaleVelocities);

        physicalData.calculateKinetics(simulationBox);
        physicalData.calculateTemperature(simulationBox);
    }

    /**
     * @brief calculate mu as scaling factor for Stochastic Rescaling manostat
     * (isotropic)
     *
     * @details If a fixed axis is specified, that axis is not scaled (mu = 1.0)
     * and the remaining axes are scaled isotropically with stochastic coupling
     *
     * @param volume
     * @param targetTemperature The target temperature for the system
     * @param timeStep the integration time step used for velocity updates
     * @return linalg::Vec3D
     */
    QuantityTensor3D StochasticRescalingManostat::calculateMu(
        const Volume      &volume,
        const Temperature &targetTemperature,
        const Time        &timeStep
    )
    {
        const auto &settings  = _getSettings();
        const auto  fixedAxis = settings.get_fixedAxis();

        if (fixedAxis == FixedAxis::ALL)
            return diagonalMatrix(linalg::Vec3D{1.0, 1.0, 1.0});

        const auto compressibility  = settings.get_compressibility();
        const auto tau              = settings.get_tau();
        const auto tauTimeStepRatio = timeStep / tau;

        const auto thermalEnergy = targetTemperature.quantity_from_zero() * kb;

        const auto random = _rng.getNormalDistribution(0.0, 1.0);

        auto stochasticFactor = mstd::sqrt(
                                    2.0 * thermalEnergy * compressibility *
                                    tauTimeStepRatio / volume
                                ) *
                                random;

        if (fixedAxis == FixedAxis::NONE)
        {
            const auto deltaP = settings.get_targetPressure() - _getPressure();
            constexpr auto dimension = 3.0;

            return linalg::diagonalMatrix(
                mstd::exp(
                    ((-compressibility * tauTimeStepRatio * deltaP) +
                     stochasticFactor) /
                    dimension
                )
            );
        }

        const auto p_xyz = diagonal(_getPressureTensor());

        double   numFree = 0;
        Pressure p_avg{0.0 * Pa};

        for (size_t axis = 0; axis < 3; ++axis)
        {
            if (!_hasFixedAxis(axis))   // use the fixedAxis from settings
            {
                p_avg += p_xyz[axis];
                ++numFree;
            }
        }

        p_avg /= numFree;

        const auto deltaP = _getSettings().get_targetPressure() - p_avg;

        const auto mu_scaled = mstd::exp(
            ((-compressibility * tauTimeStepRatio * deltaP) + stochasticFactor
            ) /
            numFree
        );

        linalg::Vec3D mu = {1.0, 1.0, 1.0};
        for (size_t i = 0; i < 3; ++i)
        {
            if (!_hasFixedAxis(i))
                mu[i] = mu_scaled;
        }

        return diagonalMatrix(mu);
    }

    /**
     * @brief Check if a specific axis is fixed
     *
     * @param index Axis index (0 for x, 1 for y, 2 for z)
     * @return true if the axis is fixed, false otherwise
     */
    bool StochasticRescalingManostat::_hasFixedAxis(size_t index) const
    {
        return isAxisFixed(_getSettings().get_fixedAxis(), index);
    }

    /**
     * @brief Get the random number generator
     *
     * @return rng::RandomNumberGenerator&
     */
    rng::RandomNumberGenerator &StochasticRescalingManostat::_getRNG()
    {
        return _rng;
    }

    /**
     * @brief calculate mu as scaling factor for Stochastic Rescaling manostat
     * (semi-isotropic)
     *
     * @param volume The current volume of the simulation box
     * @param targetTemperature The target temperature for the system
     * @param timeStep the integration time step used for velocity updates
     * @return QuantityTensor3D
     */
    QuantityTensor3D SemiIsotropicStochasticRescalingManostat::calculateMu(
        const Volume      &volume,
        const Temperature &targetTemperature,
        const Time        &timeStep
    )
    {
        const auto &settings         = _getSettings();
        const auto  tau              = settings.get_tau();
        const auto  tauTimeStepRatio = timeStep / tau;
        const auto  compress         = settings.get_compressibility();

        const auto thermalEnergy = targetTemperature.quantity_from_zero() * kb;

        const double stochasticFactor =
            (1.0 / linalg::tensor3D::size * thermalEnergy * compress *
             tauTimeStepRatio / volume)
                .numerical_value_in(one);

        // Independent area and height noise (Bernetti and Bussi, Eq. 9).
        const auto stochasticFactor_xy =
            ::sqrt(4.0 * stochasticFactor) *
            _getRNG().getNormalDistribution(0.0, 1.0);
        const auto stochasticFactor_z =
            ::sqrt(2.0 * stochasticFactor) *
            _getRNG().getNormalDistribution(0.0, 1.0);

        const auto isotropy        = settings.get_isotropy();
        const auto p_xyz           = diagonal(_getPressureTensor());
        const auto isotropicAxes   = get2DIsotropicAxes(isotropy);
        const auto anisotropicAxis = get2DAnisotropicAxis(isotropy);
        const auto p_x             = p_xyz[isotropicAxes[0]];
        const auto p_y             = p_xyz[isotropicAxes[1]];
        const auto p_xy            = (p_x + p_y) / 2.0;
        const auto p_z             = p_xyz[anisotropicAxis];

        const auto targetPressure = settings.get_targetPressure();
        const auto deltaPxy       = targetPressure - p_xy;
        const auto deltaPz        = targetPressure - p_z;

        const auto mu_xy = mstd::exp(
            (-compress * tauTimeStepRatio * deltaPxy / 3.0) +
            (stochasticFactor_xy / 2.0)
        );
        const auto mu_z =
            _hasFixedAxis(anisotropicAxis)
                ? 1.0
                : mstd::exp(
                      (-compress * tauTimeStepRatio * deltaPz / 3.0) +
                      stochasticFactor_z
                  );

        linalg::Vec3D mu;

        mu[isotropicAxes[0]] = mu_xy;
        mu[isotropicAxes[1]] = mu_xy;
        mu[anisotropicAxis]  = mu_z;

        return diagonalMatrix(mu);
    }

    /**
     * @brief calculate mu as scaling factor for Stochastic Rescaling manostat
     * (anisotropic)
     *
     * @details If a fixed axis is specified, that axis is not scaled (mu = 1.0)
     * and the other axes are scaled independently with stochastic coupling
     *
     * @param volume
     * @param targetTemperature The target temperature for the system
     * @param timeStep the integration time step used for velocity updates
     *
     * @return QuantityTensor3D
     */
    QuantityTensor3D AnisotropicStochasticRescalingManostat::calculateMu(
        const Volume      &volume,
        const Temperature &targetTemperature,
        const Time        &timeStep
    )
    {
        const auto tau              = _getSettings().get_tau();
        const auto tauTimeStepRatio = timeStep / tau;
        const auto compress         = _getSettings().get_compressibility();

        const auto thermalEnergy = targetTemperature.quantity_from_zero() * kb;

        auto stochasticFactor = mstd::sqrt(
            2.0 / linalg::tensor3D::size * thermalEnergy * compress *
            tauTimeStepRatio / volume
        );

        const auto deltaP = Pressure3D{_getSettings().get_targetPressure()} -
                            diagonal(_getPressureTensor());

        auto mu = linalg::Vec3D{1.0, 1.0, 1.0};
        for (size_t i = 0; i < 3; ++i)
        {
            if (!_hasFixedAxis(i))
            {
                mu[i] = mstd::exp(
                    (-compress * tauTimeStepRatio * deltaP[i] /
                     linalg::tensor3D::size) +
                    (stochasticFactor *
                     _getRNG().getNormalDistribution(0.0, 1.0))
                );
            }
        }

        return diagonalMatrix(mu);
    }

    /**
     * @brief calculate mu as scaling factor for Stochastic Rescaling manostat
     * (full anisotropic including angles)
     *
     * @details If fixed axes are specified, the corresponding rows and columns
     * are zeroed (no coupling with other axes) and the diagonals are set to 1.0
     *
     * @param volume
     * @param targetTemperature The target temperature for the system
     * @param timeStep the integration time step used for velocity updates
     *
     * @return QuantityTensor3D
     */
    QuantityTensor3D FullAnisotropicStochasticRescalingManostat::calculateMu(
        const Volume      &volume,
        const Temperature &targetTemperature,
        const Time        &timeStep
    )
    {
        const auto &settings         = _getSettings();
        const auto  tau              = settings.get_tau();
        const auto  tauTimeStepRatio = timeStep / tau;
        const auto  compress         = settings.get_compressibility();

        const auto thermalEnergy = targetTemperature.quantity_from_zero() * kb;

        auto stochasticFactor = mstd::sqrt(
            2.0 / linalg::tensor3D::size * thermalEnergy * compress *
            tauTimeStepRatio / volume
        );

        const auto deltaP =
            linalg::diagonalMatrix(settings.get_targetPressure()) -
            _getPressureTensor();

        // dimensionless strain: -beta * (dt / tau) * dP / 3
        auto strain = deltaP * (-compress * tauTimeStepRatio) /
                      static_cast<double>(linalg::tensor3D::size);
        for (size_t i = 0; i < 3; ++i)
        {
            for (size_t j = 0; j < 3; ++j)
            {
                if (_hasFixedAxis(i) || _hasFixedAxis(j))
                    strain[i][j] = 0.0;
                else
                {
                    strain[i][j] =
                        strain[i][j] +
                        stochasticFactor *
                            _getRNG().getNormalDistribution(0.0, 1.0);
                }
            }
        }

        QuantityTensor3D mu = expPade(strain);

        rotateMu(mu);

        return mu;
    }

}   // namespace manostat
