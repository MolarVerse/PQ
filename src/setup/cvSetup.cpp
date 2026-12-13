#include "cvSetup.hpp"

#include <memory>

#include "cvs/bias/biasFactory.hpp"
#include "cvs/bias/biasManager.hpp"
#include "engine.hpp"

namespace setup
{
    /**
     * @brief Sets up the collective variables (CVs) in the engine.
     *
     * This function writes setup information to the standard output and the
     * engine's log, and then delegates the actual setup to the CVSetup class.
     *
     * @param engine The engine instance where the CVs will be set up.
     * @param cvSpecManager The CV specification manager containing CV
     * definitions.
     * @param biasSpecManager The bias specification manager containing bias
     * definitions.
     */
    void setupCVs(
        engine::Engine&            engine,
        const cv::CVSpecManager&   cvSpecManager,
        const cv::BiasSpecManager& biasSpecManager
    )
    {
        out::StdoutOutput::writeSetup("Collective Variables");
        engine.getLogOutput().writeSetup("Collective Variables");
        CVSetup::setup(engine, cvSpecManager, biasSpecManager);
    }

    /**
     * @brief Sets up the collective variables (CVs) and bias manager in the
     * engine.
     *
     * @param engine
     * @param cvSpecManager
     * @param biasSpecManager
     */
    void CVSetup::setup(
        engine::Engine&            engine,
        const cv::CVSpecManager&   cvSpecManager,
        const cv::BiasSpecManager& biasSpecManager
    )
    {
        auto cvRegistry = cv::makeCVs(
            cvSpecManager.getAllCVSpecs(),
            engine.get_simulationBox()
        );
        std::unique_ptr<cv::BiasManager> biasManager =
            std::make_unique<cv::BiasManager>(std::move(cvRegistry));

        for (const auto& biasSpec : biasSpecManager.get_specs())
        {
            biasManager->addBiasEntry(
                cv::makeBias(biasSpec, biasManager->get_cvRegistry())
            );
        }

        engine.setBiasManager(std::move(biasManager));
    }

}   // namespace setup
