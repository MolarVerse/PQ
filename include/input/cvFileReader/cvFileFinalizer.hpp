#ifndef INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP
#define INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP

#include "cvs/cv/cvSettings.hpp"

namespace cv
{
    class CVSpecManager;
    class BiasSpecManager;
    struct CVSpec;
}   // namespace cv

namespace input::cv
{
    class RawCVSpecManager;
    class RawBiasSpecManager;
    struct RawCVSpec;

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
        static ::cv::CVSettings _makeCVSettings(const RawCVSpec &rawCVSpec);
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_FINALIZER_HPP
