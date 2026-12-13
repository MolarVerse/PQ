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

#include <cstdio>
#include <string>

#include "physicalData.hpp"
#include "stressOutput.hpp"
#include "testOutputBase.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

TEST(TestStressOutput, writeEmitsStepAndAllNineTensorComponents)
{
    const std::string path = "default.stress.test";

    UnitSettings      unitSettings;
    out::StressOutput out(path, unitSettings);

    physicalData::PhysicalData data;
    // Distinct values per row so we can locate them in the output.
    data.set_stressTensor(
        linalg::tensor3D{
            linalg::Vec3D{1.1, 2.2, 3.3},
            linalg::Vec3D{4.4, 5.5, 6.6},
            linalg::Vec3D{7.7, 8.8, 9.9}
        } *
        kcal_per_mol / angstrom3
    );

    out.write(11, data);
    out.close();

    const auto content = slurp(path);
    EXPECT_NE(content.find("11"), std::string::npos);
    EXPECT_NE(content.find("1.10000e+00"), std::string::npos);
    EXPECT_NE(content.find("5.50000e+00"), std::string::npos);
    EXPECT_NE(content.find("9.90000e+00"), std::string::npos);

    const auto errorCode = std::remove(path.c_str());
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: " << path;
}

TEST(TestStressOutput, writeEmitsOneLinePerCall)
{
    const std::string path = "default.stress.test";

    UnitSettings      unitSettings;
    out::StressOutput out(path, unitSettings);

    physicalData::PhysicalData data;

    out.write(1, data);
    out.write(2, data);
    out.close();

    const auto content  = slurp(path);
    size_t     newlines = 0;
    for (auto character : content)
        if (character == '\n')
            ++newlines;
    EXPECT_EQ(newlines, 2U);

    const auto errorCode = std::remove(path.c_str());
    EXPECT_EQ(errorCode, 0) << "Failed to remove file: " << path;
}
