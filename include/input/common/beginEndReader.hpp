#ifndef INPUT__COMMON__BEGIN_END_READER_HPP
#define INPUT__COMMON__BEGIN_END_READER_HPP

#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "exceptionTypes.hpp"

struct TestParameterFileReaderUtils;

namespace input
{
    template <ExceptionType Exception>
    class BeginEndSection;

    template <ExceptionType Exception>
    class BeginEndReader
    {
       private:
        std::string                                              _filename;
        std::vector<std::unique_ptr<BeginEndSection<Exception>>> _sections;
        std::unordered_set<std::string> _possibleSectionNames;
        std::unordered_set<std::string> _parsedSectionNames;

       public:
        explicit BeginEndReader(std::string filename);
        virtual ~BeginEndReader();

        void read();

       protected:
        void _addSection(std::unique_ptr<BeginEndSection<Exception>> section);
        void _addPossibleSectionName(const std::string &sectionName);

       private:
        void _deleteSection(const BeginEndSection<Exception> *section);

        [[nodiscard]]
        BeginEndSection<Exception> *_determineSection(
            const std::vector<std::string> &lineElements
        );

        friend struct ::TestParameterFileReaderUtils;
    };
}   // namespace input

#endif   // INPUT__COMMON__BEGIN_END_READER_HPP
