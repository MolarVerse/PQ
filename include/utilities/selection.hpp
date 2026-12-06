#ifndef UTILITIES__SELECTION_HPP
#define UTILITIES__SELECTION_HPP

#include <cstdint>
#include <mstd/enum.hpp>
#include <optional>
#include <string>
#include <vector>

#define SELECTION_ERROR_LIST(X) \
    X(None)                     \
    X(Unknown)                  \
    X(NeedsPython)              \
    X(InvalidStartIndex)        \
    X(OutOfRangeStartIndex)     \
    X(InvalidEndIndex)          \
    X(OutOfRangeEndIndex)       \
    X(InvalidAtomIndex)         \
    X(OutOfRangeAtomIndex)      \
    X(EmptySelection)

MSTD_ENUM(SelectionError, std::uint8_t, SELECTION_ERROR_LIST);

#undef SELECTION_ERROR_LIST

/**
 * @brief Tag type for selections
 *
 */
struct SelectionTag
{
    std::vector<int> indices;

    SelectionError error = SelectionError::None;

    /// set if the selection grammar is used: the expression can only be
    /// resolved once the start/moldescriptor files are known (finalize)
    std::optional<std::string> expression = std::nullopt;
};

namespace utilities
{
    [[nodiscard]]
    std::string describeSelectionError(
        SelectionError     error,
        const std::string &rawExpression
    );

    [[nodiscard]]
    SelectionTag parseIndexList(const std::string &expression);

    [[nodiscard]]
    SelectionTag parseIndexListNoPython(const std::string &expression);

}   // namespace utilities

#endif   // UTILITIES__SELECTION_HPP
