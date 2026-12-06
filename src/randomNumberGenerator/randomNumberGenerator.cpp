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

#include "randomNumberGenerator.hpp"

#include "generalSettings.hpp"

namespace rng
{

    /**
     * @brief constructor
     *
     * @details if random seed is set in settings, use it to seed the generator,
     * otherwise use random device to seed the generator
     *
     * @details NOLINTNEXTLINE(cert-msc51-cpp, cert-msc32-c) because the random
     * device is not a security issue, as we specifically check if we have a
     * random seed set in the settings, and if not, we use the random device to
     * seed the generator. This is not a security issue, as we are not using the
     * random device for cryptographic purposes, but rather for generating
     * random numbers for simulations.
     *
     */
    // NOLINTNEXTLINE(cert-msc51-cpp, cert-msc32-c)
    RandomNumberGenerator::RandomNumberGenerator(
        const GeneralSettings& generalSettings
    )
    {
        if (generalSettings.is_randomSeedSetByUser())
            _generator.seed(generalSettings.get_randomSeed());
        else
            _generator.seed(_randomDevice());
    }

    /**
     * @brief create a RandomNumberGenerator instance
     *
     * @param generalSettings
     * @return RandomNumberGenerator
     */
    RandomNumberGenerator RandomNumberGenerator::create(
        const GeneralSettings& generalSettings
    )
    {
        return RandomNumberGenerator(generalSettings);
    }

    /**
     * @brief get a random double from a normal distribution
     *
     * @param mean
     * @param stddev
     */
    template <typename T>
    T RandomNumberGenerator::getNormalDistribution(
        const T& mean,
        const T& stddev
    )
    {
        if constexpr (mstd::is_quantity_like_v<T>)
        {
            std::normal_distribution<double> distribution{
                mean.numerical_value_in(T::unit),
                stddev.numerical_value_in(T::unit)
            };
            return distribution(_generator) * T::unit;
        }
        else
        {
            std::normal_distribution<T> distribution{mean, stddev};
            return distribution(_generator);
        }
    }

    // explicit instantiations (note: no `<>` after `template`)
    template Vel RandomNumberGenerator::getNormalDistribution<Vel>(
        const Vel& mean,
        const Vel& stddev
    );

    template double RandomNumberGenerator::getNormalDistribution<double>(
        const double& mean,
        const double& stddev
    );

    /**
     * @brief get a random double from a uniform real distribution
     *
     * @param min
     * @param max
     */
    double RandomNumberGenerator::getUniformRealDistribution(
        double min,
        double max
    )
    {
        std::uniform_real_distribution<double> distribution{min, max};
        return distribution(_generator);
    }

}   // namespace rng
