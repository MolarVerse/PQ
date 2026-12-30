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

#include "input/cvFileReader/cvFileMassWeightedSection.hpp"

#include "cvs/cvInfo/cvSettings.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/utils.hpp"
#include "input/inputFileParser/inputConverter.hpp"

namespace input::cv
{
    /**
     * @brief Parses the mass weighting option for a CV from the provided value
     * string.
     *
     * This function interprets the "massWeighted" key's value, validates it,
     * and updates the rawCV object accordingly.
     *
     * @param rawCV The raw CV specification to update with the mass weighting
     * option.
     * @param value The string containing the mass weighting value ("true" or
     * "false").
     *
     * @throws exc::CVFileException if the value is invalid.
     */
    void CVFileMassWeightedSection::parseMassWeighting(
        RawCVSpec         &rawCV,
        const std::string &value
    )
    {
        const auto parsedValue = input::Converter<bool>::tryParse(value);

        if (!parsedValue.has_value())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid value '{}' for key '{}' for CV type {}",
                    rawCV.lineNumber,
                    value,
                    "mass_weighted",
                    CVTypeMeta::toString(rawCV.type)
                )
            );
        }

        rawCV.massWeighted.setByUser(parsedValue.value());
    }

    /**
     * @brief Checks and sets the mass weighting for a CV based on its type.
     *
     * @details Ensures that mass weighting is only specified for applicable CV
     * types. If mass weighting is not set by the user for a GyrationRadius CV,
     * it is set to the default value.
     *
     * @param rawCV The raw CV specification to check and update.
     *
     * @throws exc::CVFileException if mass weighting is specified for an
     * inapplicable CV type.
     */
    void CVFileMassWeightedSection::checkMassWeighting(RawCVSpec &rawCV)
    {
        switch (rawCV.type)
        {
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::DifferenceCV:
            case CVType::VectorAngle:
            case CVType::PlaneAngle:
                if (rawCV.massWeighted.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: mass weighting specified for CV {} of "
                            "type {} where it is not applicable",
                            rawCV.lineNumber,
                            rawCV.label.get(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                break;
            case CVType::GyrationRadius:
                if (!rawCV.massWeighted.isSetBySomeone())
                {
                    rawCV.massWeighted.setBySystem(
                        ::cv::MassWeightedSettings::defaultMassWeighted
                    );
                }
                break;
        }
    }
}   // namespace input::cv
