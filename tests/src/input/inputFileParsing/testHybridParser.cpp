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

#include <optional>
#include <string>
#include <vector>

#include "exceptions.hpp"
#include "hybridInputParser.hpp"
#include "hybridSettings.hpp"
#include "inputConverter.hpp"
#include "strongTypes.hpp"
#include "testInputFileReader.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"

TEST_F(TestInputFileReader, parseInnerRegionCenter)
{
    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("inner_region_center"));
    const auto& parseFunc = funcMap.at("inner_region_center");

    parseFunc({"inner_region_center", "=", "4,2,2"}, 0);
    EXPECT_EQ(
        hybridSettings.get_innerRegionCenter(),
        std::vector<GlobalAtomIndex>(
            {GlobalAtomIndex{4}, GlobalAtomIndex{2}, GlobalAtomIndex{2}}
        )
    );
}

TEST_F(TestInputFileReader, parseForcedRegionLists)
{
    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("forced_core_list"));
    ASSERT_TRUE(funcMap.contains("forced_layer_list"));
    ASSERT_TRUE(funcMap.contains("forced_outer_list"));
    const auto& parseForcedCoreListFunc  = funcMap.at("forced_core_list");
    const auto& parseForcedLayerListFunc = funcMap.at("forced_layer_list");
    const auto& parseForcedOuterListFunc = funcMap.at("forced_outer_list");

    parseForcedCoreListFunc({"forced_core_list", "=", "3,1,3"}, 0);
    EXPECT_EQ(hybridSettings.get_forcedCoreList(), std::vector<int>({3, 1, 3}));

    _clearParser(parser);

    parseForcedLayerListFunc({"forced_layer_list", "=", "5,7-9,8"}, 0);
    EXPECT_EQ(
        hybridSettings.get_forcedLayerList(),
        std::vector<int>({5, 7, 8, 9, 8})
    );

    _clearParser(parser);

    parseForcedOuterListFunc({"forced_outer_list", "=", "8-10,9"}, 0);
    EXPECT_EQ(
        hybridSettings.get_forcedOuterList(),
        std::vector<int>({8, 9, 10, 9})
    );

    _clearParser(parser);

    // the selection grammar returns atom indices, not molecule indices
    ASSERT_THROW_MSG(
        parseForcedCoreListFunc({"forced_core_list", "=", "res(LIG)"}, 3),
        exc::InputFileException,
        "Invalid value \"res(LIG)\" for key \"forced_core_list\" at line 3 in "
        "input file: forced_core_list takes molecule indices, e.g. 0,2-4 (the "
        "selection grammar is not supported)"
    )
}

TEST_F(TestInputFileReader, parseUseQMCharges)
{
    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("qm_charges"));
    const auto& parseUseQMChargesFunc = funcMap.at("qm_charges");

    parseUseQMChargesFunc({"qm_charges", "=", "qm"}, 0);
    EXPECT_TRUE(hybridSettings.get_useQMCharges());

    _clearParser(parser);

    parseUseQMChargesFunc({"qm_charges", "=", "mm"}, 0);
    EXPECT_FALSE(hybridSettings.get_useQMCharges());

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseUseQMChargesFunc({"qm_charges", "=", "invalid"}, 0),
        exc::InputFileException,
        "Invalid value \"invalid\" for key \"qm_charges\" at line 0 in "
        "input file. Allowed values: qm, mm"
    )
}

TEST_F(TestInputFileReader, parseRegionRadii)
{
    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("core_radius"));
    ASSERT_TRUE(funcMap.contains("layer_radius"));
    const auto& parseCoreRadiusFunc  = funcMap.at("core_radius");
    const auto& parseLayerRadiusFunc = funcMap.at("layer_radius");

    parseCoreRadiusFunc({"core_radius", "=", "3.5"}, 0);
    EXPECT_DOUBLE_EQ(
        hybridSettings.get_coreRadius().numerical_value_in(angstrom),
        3.5
    );

    _clearParser(parser);

    parseLayerRadiusFunc({"layer_radius", "=", "8.25"}, 0);
    EXPECT_DOUBLE_EQ(
        hybridSettings.get_layerRadius().numerical_value_in(angstrom),
        8.25
    );

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseCoreRadiusFunc({"core_radius", "=", "-1.0"}, 0),
        exc::InputFileException,
        "Invalid value \"-1.0\" for key \"core_radius\" at line 0 in input "
        "file: failed validation with message Value must be greater than or "
        "equal to 0"
    )

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseLayerRadiusFunc({"layer_radius", "=", "-2.0"}, 0),
        exc::InputFileException,
        "Invalid value \"-2.0\" for key \"layer_radius\" at line 0 in input "
        "file: failed validation with message Value must be greater than or "
        "equal to 0"
    )
}

TEST_F(TestInputFileReader, parseThicknesses)
{
    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("smoothing_region_thickness"));
    ASSERT_TRUE(funcMap.contains("point_charge_thickness"));
    const auto& parseSmoothingRegionThicknessFunc =
        funcMap.at("smoothing_region_thickness");
    const auto& parsePointChargeThicknessFunc =
        funcMap.at("point_charge_thickness");

    parseSmoothingRegionThicknessFunc(
        {"smoothing_region_thickness", "=", "1.25"},
        0
    );
    EXPECT_DOUBLE_EQ(
        hybridSettings.get_smoothingRegionThickness().numerical_value_in(
            angstrom
        ),
        1.25
    );

    _clearParser(parser);

    parsePointChargeThicknessFunc({"point_charge_thickness", "=", "4.75"}, 0);
    EXPECT_DOUBLE_EQ(
        hybridSettings.get_pointChargeThickness().numerical_value_in(angstrom),
        4.75
    );

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseSmoothingRegionThicknessFunc(
            {"smoothing_region_thickness", "=", "-0.1"},
            0
        ),
        exc::InputFileException,
        "Invalid value \"-0.1\" for key \"smoothing_region_thickness\" at line "
        "0 in input file: failed validation with message Value must be greater "
        "than or equal to 0"
    )

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parsePointChargeThicknessFunc(
            {"point_charge_thickness", "=", "-0.5"},
            0
        ),
        exc::InputFileException,
        "Invalid value \"-0.5\" for key \"point_charge_thickness\" at line 0 "
        "in input file: failed validation with message Value must be greater "
        "than or equal to 0"
    )
}

TEST_F(TestInputFileReader, parseSmoothingMethod)
{
    using enum SmoothingMethod;

    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);
    ASSERT_TRUE(funcMap.contains("smoothing_method"));
    const auto& parseSmoothingMethodFunc = funcMap.at("smoothing_method");

    parseSmoothingMethodFunc({"smoothing_method", "=", "hotspot"}, 0);
    EXPECT_EQ(hybridSettings.get_smoothing(), HOTSPOT);

    _clearParser(parser);

    parseSmoothingMethodFunc({"smoothing_method", "=", "exact"}, 0);
    EXPECT_EQ(hybridSettings.get_smoothing(), EXACT);

    _clearParser(parser);

    ASSERT_THROW_MSG(
        parseSmoothingMethodFunc({"smoothing_method", "=", "invalid"}, 0),
        exc::InputFileException,
        "Invalid value \"invalid\" for key \"smoothing_method\" at line 0 in "
        "input file. Allowed values: hotspot, exact"
    )
}

TEST_F(TestInputFileReader, parseSelection)
{
    auto converter = input::Converter<SelectionTag>(
        "5, 3-4, 4, 1",   // gets ignored here
        "forced_inner_list"
    );

    EXPECT_EQ(
        converter.tryParse("5,3-4,4,1").value().indices,
        std::vector<int>({5, 3, 4, 4, 1})
    );

    EXPECT_EQ(converter.tryParse("").value().indices, std::vector<int>({0}));
}

TEST_F(TestInputFileReader, parseSelectionNoPython)
{
    auto converter = input::Converter<SelectionTag>(
        "7-8, 10, 12",   // gets ignored here
        "inner_region_center"
    );

    EXPECT_EQ(
        _parseSelectionNoPython(converter, " 7 - 8 , 10, 12 ").value(),
        std::vector<int>({7, 8, 10, 12})
    );

    ASSERT_EQ(_parseSelectionNoPython(converter, ","), std::nullopt);
    ASSERT_EQ(
        converter.describeDomain({}),
        "An atom index in the selection is invalid. Must be a valid integer."
    );

    ASSERT_EQ(_parseSelectionNoPython(converter, "1-a"), std::nullopt);
    ASSERT_EQ(
        converter.describeDomain({}),
        "The end index of the selection is invalid. Must be a valid integer."
    );
}

/**
 * @brief every reason why the selection of the no-Python parser is rejected
 * has its own message
 */
TEST_F(TestInputFileReader, selectionErrorsHaveTheirOwnMessage)
{
    auto converter = input::Converter<SelectionTag>("", "forced_core_list");

    EXPECT_EQ(converter.describeDomain({}), "Unknown selection error.");

    const std::vector<std::pair<std::string, std::string>> cases = {
        {"a-3",
         "The start index of the selection is invalid. Must be a valid "
         "integer."},
        {"99999999999-3", "The start index of the selection is out of range."},
        {"1-a",
         "The end index of the selection is invalid. Must be a valid "
         "integer."},
        {"1-99999999999", "The end index of the selection is out of range."},
        {"x",
         "An atom index in the selection is invalid. Must be a valid "
         "integer."},
        {"99999999999", "An atom index in the selection is out of range."},
        {"", "The selection is empty."},
    };

    for (const auto& [selection, message] : cases)
    {
        EXPECT_EQ(_parseSelectionNoPython(converter, selection), std::nullopt)
            << selection;
        EXPECT_EQ(converter.describeDomain({}), message) << selection;
    }
}

/**
 * @brief a selection that needs the selection grammar is either kept as an
 * expression (build with Python bindings) or rejected with a message that
 * names the missing Python bindings
 */
TEST_F(TestInputFileReader, selectionWithExpressionNeedsPythonBindings)
{
    auto converter =
        input::Converter<SelectionTag>("inner_region_center", "res(LIG)");

    const auto parsed = converter.tryParse("res(LIG)");

    if (parsed.has_value())
    {
        ASSERT_TRUE(parsed->expression.has_value());
        EXPECT_EQ(*parsed->expression, "res(LIG)");
        EXPECT_TRUE(parsed->indices.empty());
    }
    else
    {
        const auto message = converter.describeDomain({});
        EXPECT_NE(message.find("res(LIG)"), std::string::npos);
        EXPECT_NE(
            message.find("compiled without Python bindings"),
            std::string::npos
        );
    }
}

TEST_F(TestInputFileReader, innerRegionCenterAcceptsFirstAtom)
{
    HybridSettings hybridSettings;
    auto           parser  = input::HybridInputParser{hybridSettings};
    const auto     funcMap = keywordFuncs(parser);

    EXPECT_NO_THROW(
        funcMap.at("inner_region_center")({"inner_region_center", "=", "0"}, 0)
    );
    EXPECT_EQ(
        hybridSettings.get_innerRegionCenter(),
        std::vector<GlobalAtomIndex>({GlobalAtomIndex{0}})
    );
}
