#ifndef INPUT__CV_FILE_READER__CV_SECTION_HPP
#define INPUT__CV_FILE_READER__CV_SECTION_HPP

#include <mstd/types.hpp>
#include <string>

#include "enums/cv.hpp"
#include "exceptionTypes.hpp"
#include "input/common/beginEndSection.hpp"
#include "strongTypes.hpp"

namespace cv
{
    class CVSpecManager;
}   // namespace cv

namespace input::cv
{
    /**
     * @brief Section handler for collective variable (CV) specifications in CV
     * input files
     *
     * This class is responsible for parsing and processing the CV section
     * of a CV input file. It interacts with the CVSpecManager to register
     * the parsed CV specifications.
     */
    class CVSection : public BeginEndSection<ExceptionType::CVFileError>
    {
        mstd::Ref<::cv::CVSpecManager> _registry;

       public:
        CVSection(std::string fileName, ::cv::CVSpecManager &registry);

        [[nodiscard]]
        std::string getTitle() const override;

       private:
        void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _registerAtomicCV(
            std::unordered_map<std::string, std::string> keyValueMap,
            size_t                                       lineNumber,
            CVType                                       type,
            const CVLabel                               &label
        ) const;

        [[nodiscard]]
        static std::vector<AtomIndex> _parseAtomIndices(
            std::unordered_map<std::string, std::string> &keyValueMap,
            size_t                                        lineNumber,
            CVType                                        type
        );
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_SECTION_HPP
