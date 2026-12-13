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

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "cvOutput.hpp"
#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "cvs/bias/biasSpec.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "cvs/testCV.hpp"
#include "enums/cv.hpp"
#include "strongTypes.hpp"
#include "unitSettings.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

class TestCvOutput : public TestCV
{
   protected:
    static constexpr auto _fileName = "default.cv";

    void TearDown() override;

    [[nodiscard]]
    static std::vector<std::string> _readLines();
};

void TestCvOutput::TearDown()
{
    static_cast<void>(std::filesystem::remove(_fileName));
}

std::vector<std::string> TestCvOutput::_readLines()
{
    std::ifstream            file(_fileName);
    std::vector<std::string> lines;
    std::string              line;
    while (std::getline(file, line))
    {
        lines.push_back(line);
    }
    return lines;
}

/**
 * @brief header with one comment line per bias, a column line with the CVs of
 * the biases, the bias columns and the total, followed by one line per call
 */
TEST_F(TestCvOutput, writeHeaderAndLines)
{
    _addAtom({0.0, 0.0, 0.0});
    _addAtom({3.0, 0.0, 0.0});
    _addAtom({3.0, 4.0, 0.0});

    const std::vector<cv::CVSpec> cvSpecs = {
        {.label       = CVLabel{"d1"},
         .type        = CVType::Distance,
         .atomIndices = {AtomIndex{0}, AtomIndex{1}}},
        {.label       = CVLabel{"a1"},
         .type        = CVType::Angle,
         .atomIndices = {AtomIndex{1}, AtomIndex{0}, AtomIndex{2}}},
    };
    const std::vector<cv::BiasSpec> biasSpecs = {
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"d1"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        },
    };

    auto            registry = cv::makeCVs(cvSpecs, _simulationBox);
    cv::BiasManager manager{std::move(registry)};
    for (const auto &biasSpec : biasSpecs)
    {
        manager.addBiasEntry(makeBias(biasSpec, manager.get_cvRegistry()));
    }
    manager.apply(_simulationBox, _physicalData);

    UnitSettings  unitSettings;
    out::CvOutput output(_fileName, unitSettings);
    output.write(0, 0.0 * ps, manager);
    output.write(10, 10.0 * ps, manager);
    output.close();

    const auto lines = _readLines();
    ASSERT_EQ(lines.size(), 4);

    EXPECT_EQ(lines[0], "# bias harmonic cv=d1 target=2.000000 k=10.000000");
    EXPECT_EQ(lines[1], "# step\ttime\td1\tbias_d1\tbias_total");

    // a1 carries no bias and is therefore not written
    EXPECT_EQ(
        lines[2],
        "         0     0.00000      3.000000000000"
        "      5.000000000000      5.000000000000"
    );
    EXPECT_EQ(
        lines[3],
        "        10    10.00000      3.000000000000"
        "      5.000000000000      5.000000000000"
    );
}

/**
 * @brief without biases only the step, the time and the total are written
 */
TEST_F(TestCvOutput, writeWithoutBiases)
{
    cv::CVRegistry  registry;
    cv::BiasManager manager{std::move(registry)};

    UnitSettings  unitSettings;
    out::CvOutput output(_fileName, unitSettings);
    output.write(5, 1.5 * ps, manager);
    output.close();

    const auto lines = _readLines();
    ASSERT_EQ(lines.size(), 2);
    EXPECT_EQ(lines[0], "# step\ttime\tbias_total");
    EXPECT_EQ(lines[1], "         5     1.50000      0.000000000000");
}

/**
 * @brief the bias energies follow the energy unit of the output units, the CV
 * values keep their fixed units
 */
TEST_F(TestCvOutput, writeInTheEnergyUnitOfTheOutputUnits)
{
    _addAtom({0.0, 0.0, 0.0});
    _addAtom({3.0, 0.0, 0.0});

    const std::vector<cv::CVSpec> cvSpecs = {
        {.label       = CVLabel{"d1"},
         .type        = CVType::Distance,
         .atomIndices = {AtomIndex{0}, AtomIndex{1}}},
    };

    cv::BiasManager manager{cv::makeCVs(cvSpecs, _simulationBox)};
    manager.addBiasEntry(makeBias(
        cv::HarmonicSpec<Distance>{
            .cv     = CVLabel{"d1"},
            .target = 2.0 * angstrom,
            .k      = 10.0 * kcal_per_mol / (angstrom * angstrom)
        },
        manager.get_cvRegistry()
    ));
    manager.apply(_simulationBox, _physicalData);

    auto outputUnits   = PQUnitDefaults;
    outputUnits.energy = ASEEnergyUnit{};

    UnitSettings unitSettings;
    unitSettings.set_outputUnitsByUser(outputUnits);

    out::CvOutput output(_fileName, unitSettings);
    output.write(0, 0.0 * ps, manager);
    output.close();

    const auto lines = _readLines();
    ASSERT_EQ(lines.size(), 3);

    std::istringstream stream(lines[2]);
    double             step        = 0.0;
    double             time        = 0.0;
    double             value       = 0.0;
    double             biasEnergy  = 0.0;
    double             totalEnergy = 0.0;
    stream >> step >> time >> value >> biasEnergy >> totalEnergy;

    // 5 kcal/mol in eV
    const auto expected = 5.0 * 0.0433641;   // 1 kcal/mol = 0.0433641 eV

    EXPECT_NEAR(value, 3.0, 1.0e-10);
    EXPECT_NEAR(biasEnergy, expected, 1.0e-6);
    EXPECT_NEAR(totalEnergy, expected, 1.0e-6);
    EXPECT_NE(biasEnergy, 5.0);
}
