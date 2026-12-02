#ifndef CONFIG__ENUMS__CV_HPP
#define CONFIG__ENUMS__CV_HPP

#include <cstdint>
#include <mstd/enum.hpp>

#define BIAS_TYPE_LIST(X) X(Harmonic)

MSTD_ENUM(BiasType, std::uint8_t, BIAS_TYPE_LIST)

#undef BIAS_TYPE_LIST

#define CV_TYPE_LIST(X) X(Distance) X(Angle) X(Dihedral)

MSTD_ENUM(CVType, std::uint8_t, CV_TYPE_LIST)

#undef CV_TYPE_LIST

[[nodiscard]]
size_t getNumberOfAtoms(CVType cvType);

#endif   // CONFIG__ENUMS__CV_HPP
