#ifndef INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP

#include "enums/cv.hpp"
#include "strongTypes.hpp"

namespace cv
{
    struct CVValueInfo;
}   // namespace cv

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

        [[nodiscard]]
        static std::unordered_map<CVLabel, ::cv::CVValueInfo> resolveValueTypes(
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

        static void _resolveValueType(
            const RawCVSpec                                &rawCV,
            const RawCVSpecManager                         &registry,
            std::unordered_map<CVLabel, ::cv::CVValueInfo> &done,
            std::vector<CVLabel>                           &path
        );

        static ::cv::CVValueInfo _combineValueTypes(
            const RawCVSpec                                      &rawCV,
            const std::vector<CVLabel>                           &inputs,
            const std::unordered_map<CVLabel, ::cv::CVValueInfo> &done
        );

        [[nodiscard]]
        static std::string _formatCycle(
            const std::vector<CVLabel> &path,
            const CVLabel              &label
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_FILE_CVS_SECTION_HPP
