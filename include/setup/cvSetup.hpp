#ifndef SETUP__CV_SETUP_HPP
#define SETUP__CV_SETUP_HPP

namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

namespace cv
{
    class CVSpecManager;     // forward declaration
    class BiasSpecManager;   // forward declaration
}   // namespace cv

namespace setup
{
    void setupCVs(
        engine::Engine&            engine,
        const cv::CVSpecManager&   cvSpecManager,
        const cv::BiasSpecManager& biasSpecManager
    );

    /**
     * @brief Class responsible for setting up collective variables (CVs) in the
     * engine.
     *
     * This class provides a static method to configure the CVs using the
     * specified CV specification manager and bias specification manager.
     */
    class CVSetup
    {
       public:
        static void setup(
            engine::Engine&            engine,
            const cv::CVSpecManager&   cvSpecManager,
            const cv::BiasSpecManager& biasSpecManager
        );
    };
}   // namespace setup

#endif   // SETUP__CV_SETUP_HPP
