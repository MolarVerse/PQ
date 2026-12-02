#ifndef CONFIG__ENUMS__UNITS_HPP
#define CONFIG__ENUMS__UNITS_HPP

#include <cstdint>
#include <mstd/enum/enum.hpp>

#define UNIT_LABEL_STYLE_LIST(X) X(H5MD) X(Input) X(Symbol)

MSTD_ENUM(UnitLabelStyle, std::uint8_t, UNIT_LABEL_STYLE_LIST)

#undef UNIT_LABEL_STYLE_LIST

#endif   // CONFIG__ENUMS__UNITS_HPP
