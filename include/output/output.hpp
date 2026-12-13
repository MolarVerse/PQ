/*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
******************************************************************************/

#ifndef OUTPUT__OUTPUT_HPP
#define OUTPUT__OUTPUT_HPP

#include <cstddef>
#include <fstream>
#include <mstd/utils.hpp>
#include <mstd/utils/members.hpp>
#include <string>
#include <string_view>

struct TestOutputUtils;   // Friend test class

namespace out
{
    /**
     * @class Output
     *
     * @brief Base class for output files
     *
     */
    class BaseOutput
    {
       private:
        std::string   _fileName;
        std::ofstream _fp;

       public:
        void close();

        friend struct ::TestOutputUtils;

        CONST_GETTER(_fileName);

       protected:
        void _openFile();
        void _replaceFile(std::string_view content);
        void _writeComment(size_t, bool includeMetadata);
        void _writeForceComment(size_t, double, bool includeMetadata);

        [[nodiscard]]
        static std::string _formatForceComment(
            size_t step,
            double totalForce,
            bool   includeMetadata
        );

        [[nodiscard]]
        std::ofstream &_getFilePointerAndOpen();

        [[nodiscard]]
        bool _isOpen() const;

        INTERNAL_SETTER(_fileName);
    };

    /**
     * @class Output
     *
     * @brief Concrete output class derived from BaseOutput
     *
     */
    class Output : public BaseOutput
    {
       public:
        explicit Output(const std::string &fileName);
        ~Output();
        MSTD_NO_COPY(Output);
        Output(Output &&) noexcept            = default;
        Output &operator=(Output &&) noexcept = default;
    };

}   // namespace out

#endif   // OUTPUT__OUTPUT_HPP
