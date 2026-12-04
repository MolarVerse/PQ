#ifndef INPUT__COMMON__BEGIN_END_SECTION_HPP
#define INPUT__COMMON__BEGIN_END_SECTION_HPP

#include <fstream>
#include <mstd/utils/members.hpp>
#include <string>
#include <vector>

#include "exceptionTypes.hpp"

struct TestParameterFileSectionUtils;

namespace input
{
    /**
     * @brief Abstract base class representing a section in a begin-end
     * structured input file
     *
     * @details Derived classes should implement the getTitle and process
     * methods to handle specific sections of the input file.
     */
    template <ExceptionType Exception>
    class BeginEndSection
    {
       private:
        std::string _fileName;

       public:
        explicit BeginEndSection(std::string fileName);
        virtual ~BeginEndSection() = default;

        [[nodiscard]]
        virtual std::string getTitle() const = 0;

        void process(
            const std::vector<std::string> &lineElements,
            size_t                         &lineNumber,
            std::fstream                   &filePointer
        );

       protected:
        virtual void _processHeader(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const;

        virtual void _processSection(
            const std::vector<std::string> &lineElements,
            size_t                          lineNumber
        ) const;

        [[nodiscard]]
        virtual bool _isHeaderOnly() const
        {
            return false;
        }

        INTERNAL_CONST_GETTER(_fileName);

        friend struct ::TestParameterFileSectionUtils;

       private:
        void _endedNormally(bool endedNormally) const;
    };
}   // namespace input

#endif   // INPUT__COMMON__BEGIN_END_SECTION_HPP
