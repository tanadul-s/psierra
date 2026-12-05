"""Contact mechanics: barrier and penalty contact potentials (contract .claude/memory/contracts/contact.md).

Public entry points for user scripts:
- ``ContactSurface``: triangulated boundary of a body on the global DOF numbering.
- ``SurfaceContact``: deformable–deformable and self-contact (barrier, improved max approximator).
- ``ObstacleContact``: deformable surface against rigid obstacles (barrier or penalty).
- Obstacles: ``PlaneObstacle``, ``SphereObstacle``, ``CapsuleObstacle``, ``CylinderObstacle``, ``MeshObstacle``.
"""

from psierra.contact.model import ContactDiagnostics, ContactPotential, ObstacleContact, SurfaceContact
from psierra.contact.obstacle import (
    CapsuleObstacle,
    CylinderObstacle,
    MeshObstacle,
    Obstacle,
    PlaneObstacle,
    SphereObstacle,
)
from psierra.contact.surface import ContactSurface

__all__ = [
    "ContactSurface",
    "SurfaceContact",
    "ObstacleContact",
    "ContactPotential",
    "ContactDiagnostics",
    "Obstacle",
    "PlaneObstacle",
    "SphereObstacle",
    "CapsuleObstacle",
    "CylinderObstacle",
    "MeshObstacle",
]
