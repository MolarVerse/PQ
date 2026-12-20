#ifndef MOLSYS__MOLVIEW_HPP
#define MOLSYS__MOLVIEW_HPP

#include <memory>
#include <mstd/utils/members.hpp>
#include <type_traits>

#include "atom.hpp"
#include "molecule.hpp"

namespace molsys
{
    /**
     * @class BasicMolView
     * @brief Provides a view into a Molecule object, allowing access to its
     * atoms.
     *
     * @tparam Const A boolean template parameter that determines whether the
     * view is const or non-const.
     *
     * @details This class provides a lightweight interface to access the atoms
     * of a Molecule without copying them. It uses std::span to provide a view
     * into the underlying atom data, allowing for efficient iteration and
     * access.
     */
    template <bool Const>
    class BasicMolView
    {
        using MolT  = std::conditional_t<Const, const Molecule, Molecule>;
        using AtomT = std::conditional_t<Const, const Atom, Atom>;

        MolT *_molInfo;
        std::span<const std::shared_ptr<Atom>>
            _atoms;   // gets changed to AtomT

       public:
        explicit BasicMolView(MolT &mol);

        GETTER(_molInfo);

        void calculateCenterOfMass(const Box &);

        [[nodiscard]]
        auto get_atoms() const
        {
            return _atoms | std::views::transform(
                                [](const std::shared_ptr<Atom> &atomPtr
                                ) -> AtomT & { return *atomPtr; }
                            );
        }

        [[nodiscard]]
        auto get_atoms(MolecularAtomIndex index) const -> AtomT &
        {
            return *_atoms[index.get()];
        }
    };

    using MolView      = BasicMolView<false>;
    using ConstMolView = BasicMolView<true>;
}   // namespace molsys

#endif   // MOLSYS__MOLVIEW_HPP
