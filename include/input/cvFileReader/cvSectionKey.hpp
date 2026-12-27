#ifndef INPUT__CV_FILE_READER__CV_SECTION_KEY_HPP
#define INPUT__CV_FILE_READER__CV_SECTION_KEY_HPP

#include <mstd/enum.hpp>

#define CV_SECTION_KEYS(X) X(Atoms) X(MassWeighted) X(CVS)

MSTD_ENUM(CVSectionKey, std::uint8_t, CV_SECTION_KEYS);

#undef CV_SECTION_KEYS

#endif   // INPUT__CV_FILE_READER__CV_SECTION_KEY_HPP
