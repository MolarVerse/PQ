#ifndef INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP

#include "strongTypes.hpp"
namespace input::cv
{
    struct RawCVSpec;
    class RawCVSpecManager;

    /**
     * @brief Section handler for dependent CVs in CV input files.
     *
     * This class is responsible for parsing and processing the dependent CVs
     * specified within a CV input file. It provides functionality to extract
     * and register dependent CVs for a given raw CV specification.
     */
    class CVFileCvsSection
    {
       public:
        static void parseDependentCVs(
            RawCVSpec         &rawCV,
            const std::string &value
        );

        static void checkDependentCVs(
            const RawCVSpec        &rawCV,
            const RawCVSpecManager &registry
        );

       private:
        static void _checkNumberOfDependentCVs(
            const RawCVSpec            &rawCV,
            const std::vector<CVLabel> &dependentCVNames
        );

        static void _checkDependentCVs(
            const RawCVSpec            &rawCV,
            const std::vector<CVLabel> &dependentCVNames,
            const RawCVSpecManager     &registry
        );

        static void _checkCyclicDependencies(
            const RawCVSpec        &rawCV,
            const RawCVSpecManager &registry
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP
