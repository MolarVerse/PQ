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

#include <string>
#include <variant>
#include <vector>

#include "cvs/cvInfo/cvSettings.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testCVFile.hpp"
#include "throwWithMessage.hpp"

namespace
{
    std::vector<GlobalAtomIndex> indices(
        const std::vector<GlobalAtomIndex> &values
    )
    {
        std::vector<GlobalAtomIndex> result;
        result.reserve(values.size());
        for (const auto value : values)
        {
            result.emplace_back(value);
        }

        return result;
    }

    /**
     * @brief the atoms of a spec, the gyration radius settings are atomic
     * settings as well
     */
    const cv::AtomicCVSettings &atomsOf(const cv::CVSettings &settings)
    {
        if (const auto *gyration =
                std::get_if<cv::GyrationRadiusSettings>(&settings))
        {
            return *gyration;
        }

        return std::get<cv::AtomicCVSettings>(settings);
    }
}   // namespace

class TestCVSection : public TestCVFile
{
};

/**
 * @brief a CV is stored with its label, its type and the 0-based indices of
 * its atoms (the file counts from 1)
 */
TEST_F(TestCVSection, distance)
{
    _read("cvs\nbond distance atoms=1,2\nend\n");

    const auto spec = _cvSpecManager.getCVSpec(CVLabel("bond"));

    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(spec->label, CVLabel("bond"));
    EXPECT_EQ(spec->type, CVType::Distance);
    EXPECT_EQ(
        std::get<cv::AtomicCVSettings>(spec->settings).atomIndices,
        indices({GlobalAtomIndex{0}, GlobalAtomIndex{1}})
    );
}

/**
 * @brief angles and dihedrals take three and four atoms, in the given order
 */
TEST_F(TestCVSection, angleAndDihedral)
{
    _read(
        "cvs\n"
        "bend angle atoms=5,2,9\n"
        "torsion dihedral atoms=4,3,2,1\n"
        "end\n"
    );

    const auto bend    = _cvSpecManager.getCVSpec(CVLabel("bend"));
    const auto torsion = _cvSpecManager.getCVSpec(CVLabel("torsion"));

    ASSERT_TRUE(bend.has_value());
    ASSERT_TRUE(torsion.has_value());
    EXPECT_EQ(bend->type, CVType::Angle);
    EXPECT_EQ(
        std::get<cv::AtomicCVSettings>(bend->settings).atomIndices,
        indices({GlobalAtomIndex{4}, GlobalAtomIndex{1}, GlobalAtomIndex{8}})
    );
    EXPECT_EQ(torsion->type, CVType::Dihedral);
    EXPECT_EQ(
        std::get<cv::AtomicCVSettings>(torsion->settings).atomIndices,
        indices(
            {GlobalAtomIndex{3},
             GlobalAtomIndex{2},
             GlobalAtomIndex{1},
             GlobalAtomIndex{0}}
        )
    );
}

/**
 * @brief the type and the key are not case sensitive, the label is
 */
TEST_F(TestCVSection, caseOfTheTypeKeyAndLabel)
{
    _read(
        "cvs\n"
        "Bond DISTANCE ATOMS=1,2\n"
        "bond Angle Atoms=1,2,3\n"
        "end\n"
    );

    ASSERT_TRUE(_cvSpecManager.getCVSpec(CVLabel("Bond")).has_value());
    ASSERT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
    EXPECT_EQ(
        _cvSpecManager.getCVSpec(CVLabel("Bond"))->type,
        CVType::Distance
    );
    EXPECT_EQ(_cvSpecManager.getCVSpec(CVLabel("bond"))->type, CVType::Angle);
}

/**
 * @brief the atoms can be given as ranges
 */
TEST_F(TestCVSection, atomRanges)
{
    _read(
        "cvs\n"
        "bend angle atoms=3-5\n"
        "torsion dihedral atoms=1,7-9\n"
        "end\n"
    );

    EXPECT_EQ(
        std::get<cv::AtomicCVSettings>(
            _cvSpecManager.getCVSpec(CVLabel("bend"))->settings
        )
            .atomIndices,
        indices({GlobalAtomIndex{2}, GlobalAtomIndex{3}, GlobalAtomIndex{4}})
    );
    EXPECT_EQ(
        std::get<cv::AtomicCVSettings>(
            _cvSpecManager.getCVSpec(CVLabel("torsion"))->settings
        )
            .atomIndices,
        indices(
            {GlobalAtomIndex{0},
             GlobalAtomIndex{6},
             GlobalAtomIndex{7},
             GlobalAtomIndex{8}}
        )
    );
}

/**
 * @brief blank lines, comments and trailing comments are ignored
 */
TEST_F(TestCVSection, commentsAndBlankLines)
{
    _read(
        "# a file of CVs\n"
        "\n"
        "cvs   # the section\n"
        "\n"
        "  bond distance atoms=1,2   # first\n"
        "  # a comment in between\n"
        "  bend angle atoms=1,2,3\n"
        "end\n"
    );

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bend")).has_value());
}

/**
 * @brief the section keyword and its end are not case sensitive
 */
TEST_F(TestCVSection, caseOfTheSectionKeywords)
{
    _read("CVS\nbond distance atoms=1,2\nEND\n");

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
}

/**
 * @brief an empty section is fine
 */
TEST_F(TestCVSection, emptySection)
{
    EXPECT_NO_THROW(_read("cvs\nend\n"));
    EXPECT_FALSE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
}

/**
 * @brief a CV line needs a label and a type
 */
TEST_F(TestCVSection, tooFewElements)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond\nend\n"),
        exc::CVFileException,
        "Line 2 has fewer than 2 elements"
    );
}

/**
 * @brief an unknown type is refused
 */
TEST_F(TestCVSection, invalidType)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond torsion atoms=1,2\nend\n"),
        exc::CVFileException,
        "Line 2 has an invalid CV type: torsion"
    );
}

/**
 * @brief the atoms key is required
 */
TEST_F(TestCVSection, missingAtomsKey)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance\nend\n"),
        exc::CVFileException,
        "Line 2: missing required key 'atoms' for CV type Distance"
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbend angle selection=1,2,3\nend\n"),
        exc::CVFileException,
        "Line 2: missing required key 'atoms' for CV type Angle"
    );
}

/**
 * @brief the number of atoms has to match the type
 */
TEST_F(TestCVSection, wrongNumberOfAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2,3\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'bond': expected 2 atoms, got 3"
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbend angle atoms=1,2\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'bend': expected 3 atoms, got 2"
    );
    EXPECT_THROW_MSG(
        _read("cvs\ntorsion dihedral atoms=1,2,3\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'torsion': expected 4 atoms, got 3"
    );
}

/**
 * @brief an atom may appear only once in a CV; the message counts from 1
 */
TEST_F(TestCVSection, repeatedAtom)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=3,3\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'bond': atom 3 appears more than once"
    );
    EXPECT_THROW_MSG(
        _read("cvs\ntorsion dihedral atoms=1,2,3,1\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'torsion': atom 1 appears more than once"
    );
}

/**
 * @brief keys that the CV type does not know are refused and listed
 */
TEST_F(TestCVSection, unexpectedKey)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2 unit=nm\nend\n"),
        exc::CVFileException,
        "Line 2: unexpected keys found in CV specification: unit: nm"
    );
}

/**
 * @brief atom indices are counted from 1
 */
TEST_F(TestCVSection, atomIndexZero)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=0,2\nend\n"),
        exc::CVFileException,
        "Line 2: atom index 0 is invalid, indices are 1-based"
    );
}

/**
 * @brief a selection that cannot be parsed is refused with the reason
 */
TEST_F(TestCVSection, invalidAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,,2\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '1,,2' for CV type Distance: An atom "
        "index in the selection is invalid. Must be a valid integer."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=-1,2\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '-1,2' for CV type Distance: The start "
        "index of the selection is invalid. Must be a valid integer."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '' for CV type Distance: The selection "
        "is empty."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbend angle atoms=1-2-3\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '1-2-3' for CV type Angle: The end "
        "index of the selection is invalid. Must be a valid integer."
    );
}

/**
 * @brief two CVs with the same label are refused, the second line is named
 */
TEST_F(TestCVSection, duplicateLabel)
{
    EXPECT_THROW_MSG(
        _read(
            "cvs\n"
            "bond distance atoms=1,2\n"
            "\n"
            "bond distance atoms=3,4\n"
            "end\n"
        ),
        exc::CVFileException,
        "Line 4: CV with label 'bond' already exists in registry"
    );
}

/**
 * @brief a malformed key-value pair is refused with its line
 */
TEST_F(TestCVSection, malformedKeyValue)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms\nend\n"),
        exc::CVFileException,
        "Invalid key-value pair 'atoms' at line 2"
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2 atoms=3,4\nend\n"),
        exc::CVFileException,
        "Duplicate key 'atoms' in key-value pair 'atoms=3,4' at line 2"
    );
}

/**
 * @brief a section that is not closed is refused
 */
TEST_F(TestCVSection, missingEnd)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2\n"),
        exc::CVFileException,
        "Section cvs section ended abnormally in file " + _fileName + "!"
    );
}

/**
 * @brief labels that would clash with the other columns of the output file are
 * refused, similar ones are allowed
 */
TEST_F(TestCVSection, reservedLabels)
{
    for (const std::string label : {"step", "time", "bias_total", "bias_1_d"})
    {
        EXPECT_THROW_MSG(
            _read("cvs\n" + label + " distance atoms=1,2\nend\n"),
            exc::CVFileException,
            "CVInputFile line 2: the CV label '" + label +
                "' is reserved for the output file - \"step\", \"time\" and "
                "labels starting with \"bias_\" are not allowed"
        );
    }

    EXPECT_NO_THROW(_read(
        "cvs\n"
        "bias distance atoms=1,2\n"
        "timestep distance atoms=1,2\n"
        "my_bias_1 distance atoms=1,2\n"
        "end\n"
    ));
}

/**
 * @brief the CVs are kept in the order of the file
 */
TEST_F(TestCVSection, orderOfTheFile)
{
    _read(
        "cvs\n"
        "zeta distance atoms=1,2\n"
        "alpha angle atoms=1,2,3\n"
        "mid distance atoms=2,3\n"
        "end\n"
    );

    const auto &specs = _cvSpecManager.get_specs();
    ASSERT_EQ(specs.size(), 3);
    EXPECT_EQ(specs[0].label, CVLabel("zeta"));
    EXPECT_EQ(specs[1].label, CVLabel("alpha"));
    EXPECT_EQ(specs[2].label, CVLabel("mid"));
}

/**
 * @brief a gyration radius takes any number of atoms, given as lists and
 * ranges, counted from 1 in the file
 */
TEST_F(TestCVSection, gyrationRadiusAtoms)
{
    _read(
        "cvs\n"
        "rgAll gyrationradius atoms=1-120\n"
        "rgMixed GyrationRadius atoms=1,5,9-12\n"
        "rgPair gyrationradius atoms=7,3\n"
        "end\n"
    );

    const auto all = _cvSpecManager.getCVSpec(CVLabel("rgAll"));
    ASSERT_TRUE(all.has_value());
    EXPECT_EQ(all->type, CVType::GyrationRadius);
    ASSERT_EQ(atomsOf(all->settings).atomIndices.size(), 120);
    EXPECT_EQ(atomsOf(all->settings).atomIndices.front(), GlobalAtomIndex{0});
    EXPECT_EQ(atomsOf(all->settings).atomIndices.back(), GlobalAtomIndex{119});

    EXPECT_EQ(
        atomsOf(_cvSpecManager.getCVSpec(CVLabel("rgMixed"))->settings)
            .atomIndices,
        indices(
            {GlobalAtomIndex{0},
             GlobalAtomIndex{4},
             GlobalAtomIndex{8},
             GlobalAtomIndex{9},
             GlobalAtomIndex{10},
             GlobalAtomIndex{11}}
        )
    );

    // the order of the atoms is kept, the first one is the reference
    EXPECT_EQ(
        atomsOf(_cvSpecManager.getCVSpec(CVLabel("rgPair"))->settings)
            .atomIndices,
        indices({GlobalAtomIndex{6}, GlobalAtomIndex{2}})
    );
}

/**
 * @brief mass_weighted reaches the settings of the CV, without the key the
 * default of the settings is used
 */
TEST_F(TestCVSection, gyrationRadiusMassWeighting)
{
    _read(
        "cvs\n"
        "rgDefault gyrationradius atoms=1-4\n"
        "rgMass gyrationradius atoms=1-4 mass_weighted=true\n"
        "rgGeo gyrationradius atoms=1-4 mass_weighted=false\n"
        "rgKey gyrationradius mass_weighted=true atoms=1-4\n"
        "end\n"
    );

    const auto massWeighted = [this](const std::string &label)
    {
        const auto spec = _cvSpecManager.getCVSpec(CVLabel(label));
        EXPECT_TRUE(spec.has_value());
        const auto *settings =
            std::get_if<cv::GyrationRadiusSettings>(&spec->settings);
        EXPECT_NE(settings, nullptr) << label;

        return settings != nullptr && settings->massWeighted;
    };

    EXPECT_EQ(
        massWeighted("rgDefault"),
        cv::GyrationRadiusSettings::defaultMassWeighted
    );
    EXPECT_TRUE(massWeighted("rgMass"));
    EXPECT_FALSE(massWeighted("rgGeo"));
    EXPECT_TRUE(massWeighted("rgKey"));
}

/**
 * @brief the CVs with a fixed number of atoms only know their atoms
 */
TEST_F(TestCVSection, fixedSizeCVsHaveNoSettings)
{
    _read("cvs\nbond distance atoms=1,2\nbend angle atoms=1,2,3\nend\n");

    EXPECT_TRUE(
        std::holds_alternative<cv::AtomicCVSettings>(
            _cvSpecManager.getCVSpec(CVLabel("bond"))->settings
        )
    );
    EXPECT_TRUE(
        std::holds_alternative<cv::AtomicCVSettings>(
            _cvSpecManager.getCVSpec(CVLabel("bend"))->settings
        )
    );
}

/**
 * @brief a gyration radius needs at least two atoms
 */
TEST_F(TestCVSection, gyrationRadiusTooFewAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius atoms=4\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'rg': expected at least 2 atoms, got 1"
    );
}

/**
 * @brief an atom appears only once in the gyration radius
 */
TEST_F(TestCVSection, gyrationRadiusDuplicatedAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius atoms=1-4,3\nend\n"),
        exc::CVFileException,
        "CVInputFile line 2: CV 'rg': atom 3 appears more than once"
    );
}

/**
 * @brief the same checks as for the other CVs hold for the atoms of a
 * gyration radius, the line is named
 */
TEST_F(TestCVSection, gyrationRadiusInvalidAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius atoms=0-3\nend\n"),
        exc::CVFileException,
        "Line 2: atom index 0 is invalid, indices are 1-based"
    );
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius atoms=10-5\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '10-5' for CV type GyrationRadius: The "
        "end index of the selection is before the start index."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius\nend\n"),
        exc::CVFileException,
        "Line 2: missing required key 'atoms' for CV type GyrationRadius"
    );
}

/**
 * @brief only true and false are accepted for mass_weighted
 */
TEST_F(TestCVSection, gyrationRadiusInvalidMassWeighting)
{
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius atoms=1-3 mass_weighted=maybe\nend\n"),
        exc::CVFileException,
        "Line 2: invalid value 'maybe' for key 'mass_weighted' for CV type "
        "GyrationRadius"
    );
}

/**
 * @brief mass_weighted only exists for the gyration radius
 */
TEST_F(TestCVSection, massWeightedOfAFixedSizeCV)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2 mass_weighted=true\nend\n"),
        exc::CVFileException,
        "Line 2: unexpected keys found in CV specification: mass_weighted: "
        "true"
    );
}

/**
 * @brief a key the gyration radius does not know is refused
 */
TEST_F(TestCVSection, gyrationRadiusUnexpectedKey)
{
    EXPECT_THROW_MSG(
        _read("cvs\nrg gyrationradius atoms=1-3 unit=nm\nend\n"),
        exc::CVFileException,
        "Line 2: unexpected keys found in CV specification: unit: nm"
    );
}

/**
 * @brief a gyration radius can be biased like a distance
 */
TEST_F(TestCVSection, gyrationRadiusWithABias)
{
    _read(
        "cvs\nrg gyrationradius atoms=1-6 mass_weighted=true\nend\n"
        "bias\nharmonic cv=rg target=4.5 k=10.0\nend\n"
    );

    ASSERT_EQ(_biasSpecManager.get_specs().size(), 1);
}
