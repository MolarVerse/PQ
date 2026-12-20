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

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "atom.hpp"
#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cachedCollectiveVariable.hpp"
#include "cvs/cv/cvCacheTypes.hpp"
#include "cvs/cv/cvRegistry.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "cvs/cv/gyrationRadiusCV.hpp"
#include "enums/cv.hpp"
#include "simulationBox.hpp"
#include "strongTypes.hpp"
#include "testCV.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    /**
     * @class CountingCV
     *
     * @brief the distance along x between two atoms with a cache that counts
     * how often it is recomputed
     */
    class CountingCV
        : public cv::CachedCollectiveVariable<Pos, cv::GyrationRadiusResult>
    {
       public:
        using cv::CachedCollectiveVariable<Pos, cv::GyrationRadiusResult>::
            CachedCollectiveVariable;

        mutable int computeCount = 0;

        [[nodiscard]]
        Pos calculate(
            const molsys::SimulationBox &simulationBox
        ) const override;

        void applyBiasForce(
            const molsys::SimulationBox &simulationBox,
            const Force                 &dEdCV
        ) const override;

        [[nodiscard]]
        Pos difference(const Pos &valueA, const Pos &valueB) const override;

        [[nodiscard]] std::string describe() const override;

       private:
        [[nodiscard]]
        cv::GyrationRadiusResult _computeCache(
            const molsys::SimulationBox &simulationBox
        ) const override;
    };

    Pos CountingCV::calculate(const molsys::SimulationBox &simulationBox) const
    {
        return _getCache(simulationBox).radius;
    }

    void CountingCV::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const Force                 &dEdCV
    ) const
    {
        static_cast<void>(_getCache(simulationBox));

        get_atoms()[0]->add_force(Force3D{-dEdCV, 0.0 * dEdCV, 0.0 * dEdCV});
        get_atoms()[1]->add_force(Force3D{dEdCV, 0.0 * dEdCV, 0.0 * dEdCV});
    }

    Pos CountingCV::difference(const Pos &valueA, const Pos &valueB) const
    {
        return valueA - valueB;
    }

    std::string CountingCV::describe() const { return "counting"; }

    cv::GyrationRadiusResult CountingCV::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        static_cast<void>(simulationBox);
        ++computeCount;

        const auto separation = get_atoms()[1]->get_position()[0] -
                                get_atoms()[0]->get_position()[0];

        return {.displacements = {}, .weights = {}, .radius = separation};
    }
}   // namespace

class TestCVCache : public TestCV
{
   protected:
    molsys::Atom *_first  = nullptr;
    molsys::Atom *_second = nullptr;

    void SetUp() override;

    [[nodiscard]] CountingCV _makeCV() const;
};

void TestCVCache::SetUp()
{
    TestCV::SetUp();
    _first  = _addAtom({1.0, 2.0, 3.0});
    _second = _addAtom({4.0, 2.0, 3.0});
}

CountingCV TestCVCache::_makeCV() const
{
    return CountingCV({_first, _second}, CVLabel("counting"), std::monostate{});
}

TEST_F(TestCVCache, calculateTwiceComputesOnce)
{
    auto countingCV = _makeCV();

    const auto first  = countingCV.calculate(_simulationBox);
    const auto second = countingCV.calculate(_simulationBox);

    EXPECT_EQ(countingCV.computeCount, 1);
    EXPECT_EQ(first, second);
}

TEST_F(TestCVCache, theCacheIsServedAfterTheAtomsMoved)
{
    auto countingCV = _makeCV();

    EXPECT_NEAR(
        countingCV.calculate(_simulationBox).numerical_value_in(angstrom),
        3.0,
        1e-12
    );

    _setPosition(_second, {6.0, 2.0, 3.0});

    EXPECT_NEAR(
        countingCV.calculate(_simulationBox).numerical_value_in(angstrom),
        3.0,
        1e-12
    );
    EXPECT_EQ(countingCV.computeCount, 1);
}

TEST_F(TestCVCache, clearCacheForcesARecompute)
{
    auto countingCV = _makeCV();

    static_cast<void>(countingCV.calculate(_simulationBox));
    _setPosition(_second, {6.0, 2.0, 3.0});
    countingCV.clearCache();

    EXPECT_NEAR(
        countingCV.calculate(_simulationBox).numerical_value_in(angstrom),
        5.0,
        1e-12
    );
    EXPECT_EQ(countingCV.computeCount, 2);
}

TEST_F(TestCVCache, calculateAndApplyBiasForceShareTheCache)
{
    auto countingCV = _makeCV();

    static_cast<void>(countingCV.calculate(_simulationBox));
    countingCV.applyBiasForce(_simulationBox, 1.0 * kcal_per_mol / angstrom);

    EXPECT_EQ(countingCV.computeCount, 1);
}

/**
 * @class TestCVCacheInBiasManager
 *
 * @brief the bias manager owns a counting CV and a harmonic bias on it
 */
class TestCVCacheInBiasManager : public TestCVCache
{
   protected:
    std::unique_ptr<cv::BiasManager> _manager;
    CountingCV                      *_counting = nullptr;

    void SetUp() override;

    [[nodiscard]] double _biasEnergy() const;
};

void TestCVCacheInBiasManager::SetUp()
{
    TestCVCache::SetUp();

    auto counting = std::make_unique<CountingCV>(
        std::vector<molsys::Atom *>{_first, _second},
        CVLabel("counting"),
        std::monostate{}
    );
    _counting = counting.get();

    cv::CVRegistry registry;
    registry.emplace(
        CVLabel("counting"),
        cv::CVPtr<Distance>(std::move(counting))
    );

    const std::vector<cv::CVSpec> cvSpecs = {
        {.label       = CVLabel{"counting"},
         .type        = CVType::Distance,
         .atomIndices = {GlobalAtomIndex{0}, GlobalAtomIndex{1}}}
    };

    _manager = std::make_unique<cv::BiasManager>(std::move(registry), cvSpecs);
    _manager->addBiasEntry(
        cv::makeBias(
            cv::HarmonicSpec<Distance>{
                .cv     = CVLabel{"counting"},
                .target = 2.0 * angstrom,
                .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
            },
            _manager->get_cvRegistry()
        )
    );
}

double TestCVCacheInBiasManager::_biasEnergy() const
{
    return _physicalData.get_biasEnergy().numerical_value_in(kcal_per_mol);
}

TEST_F(TestCVCacheInBiasManager, oneApplyComputesTheCVOnce)
{
    _manager->apply(_simulationBox, _physicalData);

    EXPECT_EQ(_counting->computeCount, 1);
    EXPECT_NEAR(_biasEnergy(), 0.5 * 10.0 * 1.0 * 1.0, 1e-12);
}

TEST_F(TestCVCacheInBiasManager, theCacheIsClearedWhenApplyReturns)
{
    _manager->apply(_simulationBox, _physicalData);
    EXPECT_NEAR(_biasEnergy(), 5.0, 1e-12);

    _setPosition(_second, {6.0, 2.0, 3.0});

    _manager->apply(_simulationBox, _physicalData);

    EXPECT_EQ(_counting->computeCount, 2);
    // separation 5, target 2 -> 0.5 * 10 * 3^2
    EXPECT_NEAR(_biasEnergy(), 45.0, 1e-12);
}
