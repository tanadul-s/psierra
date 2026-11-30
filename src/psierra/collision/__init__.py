"""
Legacy rigid-obstacle queries used only by the reduced contact model
(``hyperreduction/contact.py``). Superseded by ``psierra.contact`` (contact v2);
removed in Phase 5 when the reduced model is rebuilt.
"""

from psierra.collision.shapes import (
    CollisionShape,
    RigidPlane,
    RigidSphere,
    RigidCylinder,
    InfiniteCylinder,
    CappedCylinder,
)
from psierra.collision.raytrace import RayMeshObstacle
from psierra.collision.detector import CollisionDetector, ContactQueryResult
from psierra.collision.manifold import (
    ensure_consistent_surface_orientation,
    is_inside_closed_surface,
    compute_angle_weighted_pseudonormals,
    query_closed_surface_signed_distance,
)

__all__ = [
    "CollisionShape",
    "RigidPlane",
    "RigidSphere",
    "RigidCylinder",
    "InfiniteCylinder",
    "CappedCylinder",
    "RayMeshObstacle",
    "CollisionDetector",
    "ContactQueryResult",
    "ensure_consistent_surface_orientation",
    "is_inside_closed_surface",
    "compute_angle_weighted_pseudonormals",
    "query_closed_surface_signed_distance",
]

