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

#include <cmath>
#include <string>
#include <variant>

#include "cvs/bias/biasSpec.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testCVFile.hpp"
#include "throwWithMessage.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"

namespace
{
    const std::string CVS =
        "cvs\n"
        "bond distance atoms=1,2\n"
        "bend angle atoms=1,2,3\n"
        "torsion dihedral atoms=1,2,3,4\n"
        "end\n";
}   // namespace

class TestBiasSection : public TestCVFile
{
};

/**
 * @brief a harmonic bias on a distance has the target in Angstrom and the
 * force constant in kcal/mol/Angstrom^2
 */
TEST_F(TestBiasSection, harmonicOnADistance)
{
    _readFresh(CVS + "bias\nharmonic cv=bond target=1.5 k=100\nend\n");

    ASSERT_EQ(_biasSpecManager.get_specs().size(), 1);

    const auto *spec = std::get_if<::cv::HarmonicSpec<Distance>>(
        _biasSpecManager.get_specs().data()
    );

    ASSERT_NE(spec, nullptr);
    EXPECT_EQ(spec->cv, CVLabel("bond"));
    EXPECT_DOUBLE_EQ(spec->target.numerical_value_in(angstrom), 1.5);
    EXPECT_DOUBLE_EQ(
        spec->k.numerical_value_in(kcal_per_mol / (angstrom * angstrom)),
        100.0
    );
}

/**
 * @brief a harmonic bias on an angle has the target in degrees and the force
 * constant in kcal/mol/rad^2, a dihedral is treated the same way
 */
TEST_F(TestBiasSection, harmonicOnAnAngleAndADihedral)
{
    _readFresh(
        CVS +
        "bias\n"
        "harmonic cv=bend target=109.5 k=50\n"
        "harmonic cv=torsion target=-60 k=2.5\n"
        "end\n"
    );

    ASSERT_EQ(_biasSpecManager.get_specs().size(), 2);

    const auto *bend = std::get_if<::cv::HarmonicSpec<Angle>>(
        _biasSpecManager.get_specs().data()
    );
    const auto *torsion =
        std::get_if<::cv::HarmonicSpec<Angle>>(&_biasSpecManager.get_specs()[1]
        );

    ASSERT_NE(bend, nullptr);
    ASSERT_NE(torsion, nullptr);
    EXPECT_EQ(bend->cv, CVLabel("bend"));
    EXPECT_NEAR(bend->target.numerical_value_in(deg), 109.5, 1e-12);
    EXPECT_NEAR(
        bend->target.numerical_value_in(rad),
        109.5 * M_PI / 180.0,
        1e-12
    );
    EXPECT_NEAR(
        bend->k.numerical_value_in(kcal_per_mol / (rad * rad)),
        50.0,
        1e-12
    );
    EXPECT_EQ(torsion->cv, CVLabel("torsion"));
    EXPECT_NEAR(torsion->target.numerical_value_in(deg), -60.0, 1e-12);
    EXPECT_NEAR(
        torsion->k.numerical_value_in(kcal_per_mol / (rad * rad)),
        2.5,
        1e-12
    );
}

/**
 * @brief the bias type and the keys are not case sensitive, the keys can be
 * in any order, and the numbers can be written in scientific notation
 */
TEST_F(TestBiasSection, caseOrderAndNotation)
{
    _readFresh(CVS + "bias\nHARMONIC K=1.5e2 TARGET=2E-1 CV=bond\nend\n");

    ASSERT_EQ(_biasSpecManager.get_specs().size(), 1);

    const auto *spec = std::get_if<::cv::HarmonicSpec<Distance>>(
        _biasSpecManager.get_specs().data()
    );

    ASSERT_NE(spec, nullptr);
    EXPECT_DOUBLE_EQ(spec->target.numerical_value_in(angstrom), 0.2);
    EXPECT_DOUBLE_EQ(
        spec->k.numerical_value_in(kcal_per_mol / (angstrom * angstrom)),
        150.0
    );
}

/**
 * @brief several biases, also on the same CV, are kept in the order of the
 * file
 */
TEST_F(TestBiasSection, severalBiases)
{
    _readFresh(
        CVS +
        "bias\n"
        "harmonic cv=bond target=1 k=1\n"
        "harmonic cv=bond target=2 k=2\n"
        "harmonic cv=bend target=90 k=3\n"
        "end\n"
    );

    ASSERT_EQ(_biasSpecManager.get_specs().size(), 3);
    EXPECT_DOUBLE_EQ(
        std::get<::cv::HarmonicSpec<Distance>>(_biasSpecManager.get_specs()[0])
            .target.numerical_value_in(angstrom),
        1.0
    );
    EXPECT_DOUBLE_EQ(
        std::get<::cv::HarmonicSpec<Distance>>(_biasSpecManager.get_specs()[1])
            .target.numerical_value_in(angstrom),
        2.0
    );
    EXPECT_EQ(
        std::get<::cv::HarmonicSpec<Angle>>(_biasSpecManager.get_specs()[2]).cv,
        CVLabel("bend")
    );
}

/**
 * @brief the bias section can stand before the section of the CVs
 */
TEST_F(TestBiasSection, biasBeforeTheCVs)
{
    _readFresh("bias\nharmonic cv=bond target=1 k=1\nend\n" + CVS);

    EXPECT_EQ(_biasSpecManager.get_specs().size(), 1);
}

/**
 * @brief an empty bias section gives no bias
 */
TEST_F(TestBiasSection, emptySection)
{
    _readFresh(CVS + "bias\nend\n");

    EXPECT_TRUE(_biasSpecManager.get_specs().empty());
}

/**
 * @brief an unknown bias type is refused
 */
TEST_F(TestBiasSection, invalidBiasType)
{
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nquadratic cv=bond target=1 k=1\nend\n"),
        exc::CVFileException,
        "Invalid bias type 'quadratic' encountered in bias section at line 7"
    );
}

/**
 * @brief every key of the harmonic bias is required
 */
TEST_F(TestBiasSection, missingKeys)
{
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic target=1 k=1\nend\n"),
        exc::CVFileException,
        "Line 7: missing required key 'cv' for harmonic bias"
    );
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=bond k=1\nend\n"),
        exc::CVFileException,
        "Line 7: missing required key 'target' for harmonic bias"
    );
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=bond target=1\nend\n"),
        exc::CVFileException,
        "Line 7: missing required key 'k' for harmonic bias"
    );
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic\nend\n"),
        exc::CVFileException,
        "Line 7: missing required key 'cv' for harmonic bias"
    );
}

/**
 * @brief the target and the force constant have to be numbers
 */
TEST_F(TestBiasSection, invalidNumbers)
{
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=bond target=abc k=1\nend\n"),
        exc::CVFileException,
        "Line 7: invalid value 'abc' for harmonic bias"
    );
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=bond target=1 k=\nend\n"),
        exc::CVFileException,
        "Line 7: invalid value '' for harmonic bias"
    );
}

/**
 * @brief numbers with trailing characters and values that are not finite are
 * refused, as they would silently give a wrong or an undefined bias
 */
TEST_F(TestBiasSection, numbersAreParsedStrictly)
{
    for (const auto *value :
         {"1.5abc", "1.5.2", "1,5", "nan", "inf", "-inf", "1e999"})
    {
        EXPECT_THROW_MSG(
            _readFresh(
                CVS + "bias\nharmonic cv=bond target=" + std::string(value) +
                " k=1\nend\n"
            ),
            exc::CVFileException,
            "Line 7: invalid value '" + std::string(value) +
                "' for harmonic bias"
        );
    }
}

/**
 * @brief keys that the harmonic bias does not know are refused and listed
 */
TEST_F(TestBiasSection, unexpectedKey)
{
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=bond target=1 k=1 width=2\nend\n"),
        exc::CVFileException,
        "Line 7: unexpected keys found in harmonic bias specification: "
        "width: 2"
    );
}

/**
 * @brief a bias on a CV that is not defined names the CV and the line of the
 * bias
 */
TEST_F(TestBiasSection, unknownCV)
{
    EXPECT_THROW_MSG(
        _readFresh(
            CVS + "bias\nharmonic cv=bond target=1 k=1\n\nharmonic cv=missing "
                  "target=1 k=1\nend\n"
        ),
        exc::CVFileException,
        "Line 9: the bias uses the CV 'missing', which is not defined in the "
        "section "
        "CVS"
    );
}

/**
 * @brief the labels of the CVs are case sensitive
 */
TEST_F(TestBiasSection, labelsAreCaseSensitive)
{
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=Bond target=1 k=1\nend\n"),
        exc::CVFileException,
        "Line 7: the bias uses the CV 'Bond', which is not defined in the "
        "section "
        "CVS"
    );
}

/**
 * @brief a negative force constant, which would push the CV away from the
 * target without a limit, is refused, zero is allowed
 */
TEST_F(TestBiasSection, negativeForceConstant)
{
    EXPECT_THROW_MSG(
        _readFresh(CVS + "bias\nharmonic cv=bond target=1 k=-2.5\nend\n"),
        exc::CVFileException,
        "Line 7: the force constant k of a harmonic bias must not be "
        "negative, got -2.5"
    );
    EXPECT_NO_THROW(
        _readFresh(CVS + "bias\nharmonic cv=bond target=1 k=0\nend\n")
    );
}

/**
 * @brief a CV has to be able to reach the target of its bias
 */
TEST_F(TestBiasSection, targetOutOfRange)
{
    const auto file = [](const std::string &label, const std::string &target)
    {
        return CVS + "bias\nharmonic cv=" + label + " target=" + target +
               " k=1\nend\n";
    };

    EXPECT_THROW_MSG(
        _readFresh(file("bond", "-0.1")),
        exc::CVFileException,
        "Line 7: the target of a bias on a distance must not be negative, "
        "got -0.1"
    );

    for (const auto *target : {"-1", "180.5"})
    {
        EXPECT_THROW_MSG(
            _readFresh(file("bend", target)),
            exc::CVFileException,
            "Line 7: the target of a bias on a non-periodic angle has to be "
            "between 0 and 180 degrees, got " +
                std::string(target)
        );
    }

    for (const auto *target : {"-180.5", "361"})
    {
        EXPECT_THROW_MSG(
            _readFresh(file("torsion", target)),
            exc::CVFileException,
            "Line 7: the target of a bias on a periodic angle has to be "
            "between "
            "-180 and 360 degrees, got " +
                std::string(target)
        );
    }
}

/**
 * @brief the limits of the targets belong to the allowed range
 */
TEST_F(TestBiasSection, targetAtTheLimits)
{
    _readFresh(
        CVS +
        "bias\n"
        "harmonic cv=bond target=0 k=1\n"
        "harmonic cv=bend target=0 k=1\n"
        "harmonic cv=bend target=180 k=1\n"
        "harmonic cv=torsion target=-180 k=1\n"
        "harmonic cv=torsion target=360 k=1\n"
        "end\n"
    );

    EXPECT_EQ(_biasSpecManager.get_specs().size(), 5);
}

/**
 * @brief the target is also checked if the biases precede the CVs
 */
TEST_F(TestBiasSection, targetOutOfRangeBeforeTheCVs)
{
    EXPECT_THROW_MSG(
        _readFresh("bias\nharmonic cv=bend target=200 k=1\nend\n" + CVS),
        exc::CVFileException,
        "Line 2: the target of a bias on a non-periodic angle has to be "
        "between 0 "
        "and 180 degrees, got 200"
    );
}
