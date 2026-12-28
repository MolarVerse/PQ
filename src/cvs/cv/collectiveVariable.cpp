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

#include "cvs/cv/collectiveVariable.hpp"

namespace cv
{
    /**
     * @brief Construct a new Collective Variable:: Collective Variable object
     *
     * @param atoms the vector of Atom pointers that this collective variable
     * will observe
     * @param label the label identifying this collective variable
     * @param settings the settings of the collective variable type (empty for
     * types without settings)
     */
    template <typename Q>
    CollectiveVariable<Q>::CollectiveVariable(
        std::vector<molsys::Atom*> atoms,
        CVLabel                    label,
        const CVSettings&          settings
    )
        : _atoms(std::move(atoms)),
          _label(std::move(label)),
          _settings(settings)
    {
    }

    /**
     * @brief Clear any cached intermediate computations
     *
     * @note The base implementation does nothing. Derived classes that
     * maintain caches should override this method to clear them.
     */
    template <typename Q>
    void CollectiveVariable<Q>::clearCache()
    {
    }

    template class CollectiveVariable<Pos>;
    template class CollectiveVariable<Angle>;

}   // namespace cv
