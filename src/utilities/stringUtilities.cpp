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

#include "stringUtilities.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "exceptions.hpp"

namespace utilities
{

    /**
     * @brief Removes comments from a line
     *
     * @details the comment char can be chosen freely - in the program ';' is
     * used
     *
     * @param line
     * @param commentChar
     * @return std::string
     */
    std::string removeComments(
        std::string            &line,
        const std::string_view &commentChar
    )
    {
        const auto commentPos = line.find(commentChar);

        if (commentPos != std::string::npos)
            line = line.substr(0, commentPos);

        return line;
    }

    /**
     * @brief get commands from a line
     *
     * @note split commands at every semicolon
     *
     * @param line
     * @param lineNumber
     * @return std::vector<std::string>
     *
     * @throw InputFileException if line does not end with a semicolon
     */
    std::vector<std::string> getLineCommands(
        const std::string &line,
        size_t             lineNumber
    )
    {
        for (auto i = static_cast<int>(line.size() - 1); i >= 0; --i)
        {
            if (';' == line[static_cast<size_t>(i)])
                break;

            if (!static_cast<bool>(::isspace(line[static_cast<size_t>(i)])))
            {
                throw exc::InputFileException(
                    std::format(
                        "Missing semicolon in input file at line {}",
                        lineNumber
                    )
                );
            }
        }

        using std::    operator""sv;
        constexpr auto delim{";"sv};

        auto transformView = [](auto &&view)
        { return std::string(view.begin(), view.end()); };

        auto splitView = line | std::views::split(delim) |
                         std::views::transform(transformView);

        std::vector<std::string> lineCommands;
        for (auto it : splitView) lineCommands.emplace_back(it);

        return {lineCommands.begin(), lineCommands.end() - 1};
    }

    /**
     * @brief Splits a string into a vector of strings at every whitespace
     *
     * @param line
     * @return std::vector<std::string>
     */
    std::vector<std::string> splitString(const std::string &line)
    {
        std::string              word;
        std::vector<std::string> lineElements = {};

        std::stringstream stringStream(line);

        while (stringStream >> word) lineElements.push_back(word);

        return lineElements;
    }

    /**
     * @brief returns a copy of a string all lower case
     *
     * @param myString
     * @return string
     */
    std::string toLowerCopy(std::string myString)
    {
        std::ranges::for_each(
            myString,
            [](char &character)
            { character = static_cast<char>(::tolower(character)); }
        );
        return myString;
    }

    /**
     * @brief returns a copy of a string all lower case
     *
     * @param myString
     * @return string
     */
    std::string toLowerCopy(std::string_view myString)
    {
        return toLowerCopy(std::string(myString));
    }

    /**
     * @brief returns a copy of a string all lower case and with '-' replaced by
     * '_'
     *
     * @param myString
     * @return string
     */
    std::string toLowerAndReplaceDashesCopy(std::string myString)
    {
        std::string result;
        for (char &character : myString)
        {
            character = static_cast<char>(::tolower(character));
            if (character == '-')
                character = '_';
            result += character;
        }
        return result;
    }

    /**
     * @brief returns a copy of a string all lower case and with '-' replaced by
     * '_'
     *
     * @param myString
     * @return string
     */
    std::string toLowerAndReplaceDashesCopy(std::string_view myString)
    {
        return toLowerAndReplaceDashesCopy(std::string(myString));
    }

    /**
     * @brief converts the first letter of a string to upper case and the rest
     * to lower case
     *
     * @param myString
     * @return std::string
     */
    std::string firstLetterToUpperCaseCopy(std::string myString)
    {
        myString[0] = static_cast<char>(::toupper(myString[0]));

        std::ranges::for_each(
            myString | std::views::drop(1),
            [](char &character)
            { character = static_cast<char>(::tolower(character)); }
        );

        return myString;
    }

    /**
     * @brief quotes one argument for a POSIX shell command
     *
     * @param argument
     * @return std::string
     */
    std::string shellQuote(std::string_view argument)
    {
        std::string quoted{"'"};
        quoted.reserve(argument.size() + 2);

        for (const auto character : argument)
        {
            if (character == '\'')
                quoted += "'\"'\"'";
            else
                quoted += character;
        }

        quoted += '\'';
        return quoted;
    }

    /**
     * @brief checks if the value of a input file keyword can be interpreted as
     * true or false
     *
     * @param lineElements
     * @return true if "on", "yes", "true"
     * @return false if "off", "no", "false"
     *
     * @throw InputFileException if none of these strings is matched
     */
    bool keywordToBool(const std::vector<std::string> &lineElements)
    {
        const auto option = toLowerCopy(lineElements[2]);

        if ("on" == option || "yes" == option || "true" == option)
            return true;

        if ("off" == option || "no" == option || "false" == option)
            return false;

        throw exc::InputFileException(
            std::format(
                "Invalid boolean option \"{}\" for keyword \"{}\" in input "
                "file.\n"
                "Possible values are: on, yes, true, off, no, false.",
                lineElements[2],
                lineElements[0]
            )
        );
    }

    /**
     * @brief adds leading and trailing spaces to a string
     *
     * @param command
     * @param stringToReplace
     * @param lineNumber
     *
     * @throw InputFileException if equal sign is missing
     */
    void addSpaces(
        std::string       &command,
        const std::string &stringToReplace,
        size_t             lineNumber
    )
    {
        const auto equalSignPos = command.find(stringToReplace);
        if (equalSignPos != std::string::npos)
            command.replace(equalSignPos, 1, " " + stringToReplace + " ");

        else
        {
            throw exc::InputFileException(
                std::format(
                    R"(Missing "{}" in command "{}" in line {})",
                    stringToReplace,
                    command,
                    lineNumber
                )
            );
        }
    }

    /**
     * @brief converts a string to a finite size_t
     *
     * @param str
     *
     * @throw invalid_argument if the string is not valid for conversion to
     * size_t
     * @throw out_of_range if number to be converted is negative or greater than
     * the maximum value representable by size_t
     */
    size_t stringToFiniteSizeT(const std::string &str)
    {
        if (str.empty())
        {
            throw std::invalid_argument(
                "Cannot convert empty string to size_t"
            );
        }

        size_t startPos = 0;
        if ((str[0] == '+' || str[0] == '-') && str.length() > 1)
        {
            startPos = 1;
        }

        for (size_t i = startPos; i < str.length(); ++i)
        {
            if (std::isdigit(static_cast<unsigned char>(str[i])) == 0)
            {
                throw std::invalid_argument(
                    std::format("String \"{}\" is not a valid size_t", str)
                );
            }
        }

        constexpr auto maxValue     = std::numeric_limits<size_t>::max();
        const auto     rangeMessage = std::format(
            "The number has to be an integer between \"0\" and \"{}\" "
                "(inclusive)",
            maxValue
        );

        // std::stoull silently wraps negative numbers, so reject them first
        // ("-0" is still a valid zero)
        if (str[0] == '-' && str.find_first_not_of('0', 1) != std::string::npos)
        {
            throw std::out_of_range(rangeMessage);
        }

        unsigned long long value{};
        try
        {
            value = std::stoull(str);
        }
        catch (const std::out_of_range &)
        {
            throw std::out_of_range(rangeMessage);
        }

        if (value > maxValue)   // only possible if size_t is narrower
        {
            throw std::out_of_range(rangeMessage);
        }

        return static_cast<size_t>(value);
    }

    /**
     * @brief converts a string to an uint_fast32_t
     *
     * @param str
     *
     * @throw invalid_argument if the string is not valid for conversion to
     * uint_fast32_t
     * @throw out_of_range if number to be converted is negative or greater than
     * an uint32
     */
    std::uint_fast32_t stringToUintFast32t(const std::string &str)
    {
        if (str.empty())
            throw std::invalid_argument(
                "Cannot convert empty string to unsigned integer"
            );

        size_t startPos = 0;
        if ((str[0] == '+' || str[0] == '-') && str.length() > 1)
            startPos = 1;

        for (size_t i = startPos; i < str.length(); ++i)
        {
            if (std::isdigit(static_cast<unsigned char>(str[i])) == 0)
            {
                throw std::invalid_argument(
                    std::format(
                        "String \"{}\" is not a valid unsigned integer",
                        str
                    )
                );
            }
        }

        std::int64_t   valueLL{std::stoll(str)};
        constexpr auto maxValue = static_cast<std::int64_t>(UINT32_MAX);

        if (valueLL < 0 || valueLL > maxValue)
        {
            throw std::out_of_range(
                std::format(
                    "The number has to be an integer between \"0\" and \"{}\" "
                    "(inclusive)",
                    maxValue
                )
            );
        }

        return static_cast<std::uint_fast32_t>(valueLL);
    }

    /**
     * @brief converts a string to an unsigned long long int
     *
     * @param str
     *
     * @throw invalid_argument if the string is not valid for conversion to
     * unsigned long long int
     * @throw out_of_range if number to be converted is negative or greater than
     * an unsigned long long int
     */
    std::uint64_t stringToULL(const std::string &str)
    {
        if (str.empty())
            throw std::invalid_argument(
                "Cannot convert empty string to unsigned long long"
            );

        const auto maxValue = std::numeric_limits<std::uint64_t>::max();

        if (str[0] == '-')
        {
            throw std::out_of_range(
                std::format(
                    "The number has to be an integer between \"0\" and "
                    "\"{}\" (inclusive)",
                    maxValue
                )
            );
        }

        size_t startPos = (str[0] == '+') ? 1 : 0;
        if (startPos == str.length())
        {
            throw std::invalid_argument(
                std::format(
                    "String \"{}\" is not a valid unsigned long long",
                    str
                )
            );
        }

        for (size_t i = startPos; i < str.length(); ++i)
        {
            if (std::isdigit(static_cast<unsigned char>(str[i])) == 0)
            {
                throw std::invalid_argument(
                    std::format(
                        "String \"{}\" is not a valid unsigned long long",
                        str
                    )
                );
            }
        }

        try
        {
            return std::stoull(str);
        }
        catch (const std::out_of_range &)
        {
            throw std::out_of_range(
                std::format(
                    "The number has to be an integer between \"0\" and \"{}\" "
                    "(inclusive)",
                    maxValue
                )
            );
        }
    }

    /**
     * @brief converts a complete string to an int
     *
     * @param str
     *
     * @throw invalid_argument if the complete string is not a valid integer
     * @throw out_of_range if number is out of range for an int
     */
    int stringToInt(const std::string &str)
    {
        size_t parsedCharacters{};
        int    value{};

        try
        {
            value = std::stoi(str, &parsedCharacters);
        }
        catch (const std::invalid_argument &)
        {
            throw std::invalid_argument(
                std::format("Invalid integer value '{}' encountered", str)
            );
        }
        catch (const std::out_of_range &)
        {
            throw std::out_of_range(
                std::format(
                    "Integer value '{}' exceeds the representable range for an "
                    "int",
                    str
                )
            );
        }

        if (parsedCharacters != str.size())
            throw std::invalid_argument(
                std::format("Invalid integer value '{}' encountered", str)
            );

        return value;
    }

    /**
     * @brief converts a string to a non-Nan and non-Inf double
     *
     * @param str
     *
     * @throw invalid_argument if the string is not valid for conversion to
     * double
     * @throw out_of_range if number is out of range for a double
     */
    double stringToFiniteDouble(const std::string &str)
    {
        size_t parsedCharacters{};
        double value{};

        try
        {
            value = std::stod(str, &parsedCharacters);
        }
        catch (const std::invalid_argument &)
        {
            throw std::invalid_argument(
                std::format(
                    "Invalid floating-point value '{}' encountered",
                    str
                )
            );
        }
        catch (const std::out_of_range &)
        {
            throw std::out_of_range(
                std::format(
                    "Floating-point value '{}' exceeds the representable range "
                    "for "
                    "a double",
                    str
                )
            );
        }

        if (parsedCharacters != str.size() || !std::isfinite(value))
        {
            throw std::invalid_argument(
                std::format(
                    "Invalid floating-point value '{}' encountered",
                    str
                )
            );
        }

        return value;
    }

    /**
     * @brief returns an unordered map as string
     *
     * @param unordered_map
     * @return std::string
     */
    template <typename K, typename V>
    std::string toString(const std::unordered_map<K, V> &unordered_map)
    {
        std::string unorderedMapStr;
        for (const auto &pair : unordered_map)
        {
            if (!unorderedMapStr.empty())
                unorderedMapStr += ", ";
            unorderedMapStr += std::format("{}: {}", pair.first, pair.second);
        }

        return unorderedMapStr;
    }

    // explicit template instantiations for commonly used unordered_map types
    template std::string toString<std::string, double>(
        const std::unordered_map<std::string, double> &
    );
    template std::string toString<std::string, std::string>(
        const std::unordered_map<std::string, std::string> &
    );

}   // namespace utilities
