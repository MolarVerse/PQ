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
    class CVSection : public BeginEndSection<ExceptionType::CVFileError>
    {
        mstd::Ref<::cv::CVSpecManager> _registry;

       public:
        CVSection(::cv::CVSpecManager &registry);

        [[nodiscard]]
        std::string getTitle() const override;

       private:
        void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const override;

        void _registerAtomicCV(
            std::vector<std::string> &lineElements,
            size_t                    lineNumber,
            CVType                    type,
            const CVLabel            &label
        ) const;

        [[nodiscard]]
        std::string _parseKey(
            std::vector<std::string> &lineElements,
            size_t                    lineNumber,
            std::string               key,
            CVType                    type
        ) const;

        [[nodiscard]]
        std::vector<AtomIndex> _parseAtomIndices(
            std::vector<std::string> &lineElements,
            size_t                    lineNumber,
            CVType                    type
        ) const;
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__CV_SECTION_HPP
