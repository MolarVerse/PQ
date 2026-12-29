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

#ifndef INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP
#define INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP

#include "enums/cv.hpp"
#include "strongTypes.hpp"

namespace cv
{
    class CVSpecManager;
    class BiasSpecManager;
    struct CVSpec;
    struct CVValueInfo;
}   // namespace cv

namespace input::cv
{
    class RawCVSpecManager;
    class RawBiasSpecManager;
    struct RawCVSpec;
    struct RawHarmonicSpec;

    template <typename Q>
    struct SteerProtocol;

    /**
     * @brief Finalizes the CV input file by performing necessary checks and
     * registrations using the provided CV and bias registries.
     *
     * This class is responsible for ensuring that all CVs and biases defined
     * in the input file are correctly registered and validated.
     */
    class CVFileFinalizer
    {
       private:
        static constexpr double _maxAngleTarget         = 180.0;
        static constexpr double _minPeriodicAngleTarget = -180.0;
        static constexpr double _maxPeriodicAngleTarget = 360.0;

       public:
        static void finalize(
            const RawCVSpecManager   &registry,
            const RawBiasSpecManager &biasRegistry,
            ::cv::CVSpecManager      &cvSpecManager,
            ::cv::BiasSpecManager    &biasSpecManager
        );

       private:
        static void _finalizeBiases(
            const RawBiasSpecManager                             &biasRegistry,
            const std::unordered_map<CVLabel, ::cv::CVValueInfo> &valueTypes,
            ::cv::BiasSpecManager &biasSpecManager
        );

        static void _checkTarget(
            double                   target,
            size_t                   lineNumber,
            const ::cv::CVValueInfo &cvValueInfo
        );

        static void _addHarmonic(
            ::cv::BiasSpecManager &biasSpecManager,
            const RawHarmonicSpec &rawBiasSpec,
            CVValueType            cvType
        );

        template <typename Q>
        static cv::SteerProtocol<Q> _createSteerProtocol(
            const RawHarmonicSpec &rawBiasSpec
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP
