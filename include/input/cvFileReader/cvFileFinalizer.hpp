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

    /**
     * @brief Finalizes the CV input file by performing necessary checks and
     * registrations using the provided CV and bias registries.
     *
     * This class is responsible for ensuring that all CVs and biases defined
     * in the input file are correctly registered and validated.
     */
    class CVFileFinalizer
    {
       public:
        static void finalize(
            const RawCVSpecManager   &registry,
            const RawBiasSpecManager &biasRegistry,
            ::cv::CVSpecManager      &cvSpecManager,
            ::cv::BiasSpecManager    &biasSpecManager
        );

       private:
        static void _finalizeBiases(
            const RawCVSpecManager                               &registry,
            const RawBiasSpecManager                             &biasRegistry,
            const std::unordered_map<CVLabel, ::cv::CVValueInfo> &valueTypes,
            const ::cv::CVSpecManager                            &cvSpecManager,
            ::cv::BiasSpecManager &biasSpecManager
        );

        static std::optional<::cv::CVValueInfo> _findValueInfo(
            const CVLabel                                        &label,
            const RawCVSpecManager                               &registry,
            const std::unordered_map<CVLabel, ::cv::CVValueInfo> &valueTypes,
            const ::cv::CVSpecManager                            &cvSpecManager
        );

        static void _checkTarget(
            const RawHarmonicSpec   &bias,
            const ::cv::CVValueInfo &cvValueInfo
        );

        static void _addHarmonic(
            ::cv::BiasSpecManager &biasSpecManager,
            const RawHarmonicSpec &rawBiasSpec,
            CVType                 cvType
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP
