#include "input/cvFileReader/cvFileFinalizer.hpp"

#include "cvs/cv/cvSettings.hpp"
#include "cvs/cv/cvSpec.hpp"
#include "input/cvFileReader/cvFileAtomsSection.hpp"
#include "input/cvFileReader/cvFileCvsSection.hpp"
#include "input/cvFileReader/cvFileMassWeightedSection.hpp"
#include "input/cvFileReader/utils.hpp"

namespace input::cv
{
    /**
     * @brief Finalizes the CV and bias specifications.
     *
     * This function processes the raw CV and bias specifications, performs
     * necessary checks, constructs the corresponding CVSettings, and adds
     * them to the respective managers.
     *
     * @param registry The manager containing raw CV specifications.
     * @param biasRegistry The manager containing raw bias specifications.
     * @param cvSpecManager The manager to store finalized CV specifications.
     * @param biasSpecManager The manager to store finalized bias
     * specifications.
     */
    void CVFileFinalizer::finalize(
        const RawCVSpecManager   &registry,
        const RawBiasSpecManager &biasRegistry,
        ::cv::CVSpecManager      &cvSpecManager,
        ::cv::BiasSpecManager    &biasSpecManager
    )
    {
        for (auto rawCVSpec : registry.getCVs())
        {
            ::cv::CVSpec cvSpec;
            cvSpec.label = rawCVSpec.label;
            cvSpec.type  = rawCVSpec.type;

            CVFileAtomsSection::checkAtoms(rawCVSpec);
            CVFileMassWeightedSection::checkMassWeighting(rawCVSpec);
            CVFileCvsSection::checkDependentCVs(rawCVSpec, registry);

            cvSpec.settings = _makeCVSettings(rawCVSpec);

            cvSpecManager.addCVSpec(cvSpec);
        }

        // check for cyclic dependencies and validate all raw CV specifications
        // before finalizing
        registry.validate();
    }

    /**
     * @brief Constructs the CVSettings object for the given raw CV
     * specification.
     *
     * This function generates the appropriate CVSettings based on the type of
     * the CV and its associated atom indices.
     *
     * @param rawCVSpec The raw CV specification.
     * @return The constructed CVSettings object.
     */
    ::cv::CVSettings CVFileFinalizer::_makeCVSettings(
        const RawCVSpec &rawCVSpec
    )
    {
        switch (rawCVSpec.type)
        {
            case CVType::GyrationRadius:
                return ::cv::GyrationRadiusSettings{
                    rawCVSpec.massWeighted.get(),
                    rawCVSpec.atoms.get()
                };
            case CVType::DifferenceCV:
                return ::cv::CVofCVSettings{rawCVSpec.dependentCVs.get()};
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
                return ::cv::AtomicCVSettings{rawCVSpec.atoms.get()};
        }

        std::unreachable();
    }

}   // namespace input::cv
