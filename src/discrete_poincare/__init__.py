"""
discrete_poincare
=================

Discrete Poincaré and Bogovskiĭ operators on cochains and lowest-order Whitney
forms on tetrahedral meshes. This package accompanies the paper

    J. Guzmán, A. N. Hirani, B. Liu and P. Potu,
    Discrete Poincaré and Bogovskiĭ operators on cochains and Whitney forms.

Every operator T maps a k-cochain (or Whitney k-form) u to a (k-1)-cochain
T^k u and satisfies the homotopy formula d T^k + T^{k+1} d = id - pi^k, so that
T^k u is a potential of u whenever u is exact.

Modules
-------
mesh3d       tetrahedral meshes (``TetMesh``), orientations, incidence matrices,
             Kuhn and Gmsh mesh generators
whitney3d    lowest-order Whitney forms: mass matrices, de Rham maps, evaluation
collapse3d   P_C: the combinatorial operator of a collapse (Definitions 3.4, 4.3)
strong3d     P_Psi: the combinatorial operator of a strong collapse (Definitions 5.6, 6.7)
geometric3d  the operators on Whitney forms: P_W, with straight cones (Definitions 3.6, 4.7),
             a Lipschitz contraction (Definition 5.9) and the Bogovskii operator (7.6)
baselines3d  H: the potential of smallest L^2 norm, by a global solve ((8.1))
norms3d      L^2 operator norms on all forms or on exact forms (Lanczos)
team7        TEAM Workshop Problem 7: mesh, coil current density, Biot-Savart field

The classes and mesh generators used most often are available at the top level.
"""

__version__ = "1.0.0"

from .mesh3d import (TetMesh, gmsh_box_mesh, gmsh_cut_box_mesh, kuhn_cube_mesh,
                     kuhn_voxel_mesh, load_mesh)
from .collapse3d import CollapsePoincare3D
from .strong3d import StrongCollapsePoincare3D
from .geometric3d import ConeBogovskii3D, ConePoincare3D, SweepPoincare3D, generic_point
from .baselines3d import BStarOperator
from .norms3d import operator_norm

__all__ = [
    "__version__",
    "TetMesh",
    "gmsh_box_mesh",
    "gmsh_cut_box_mesh",
    "kuhn_cube_mesh",
    "kuhn_voxel_mesh",
    "load_mesh",
    "CollapsePoincare3D",
    "StrongCollapsePoincare3D",
    "ConePoincare3D",
    "SweepPoincare3D",
    "ConeBogovskii3D",
    "generic_point",
    "BStarOperator",
    "operator_norm",
]
