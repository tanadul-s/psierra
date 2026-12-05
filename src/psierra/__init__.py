"""
Project Sierra - High-Performance Finite Element Structural Analysis Package.
"""

from psierra.contact import (
    CapsuleObstacle,
    ContactSurface,
    CylinderObstacle,
    MeshObstacle,
    ObstacleContact,
    PlaneObstacle,
    SphereObstacle,
    SurfaceContact,
)
from psierra.hyperreduction import (
    ECSWOptimizer,
    ECSWTrainingMatrix,
    HyperReducedDEIMModel,
    HyperReducedDynamicSolver,
    HyperReducedECSWModel,
    HyperReducedSolverStats,
    HyperReducedStaticSolver,
    ReducedIntegrationDomain,
    ReducedObstacleContact,
)
from psierra.inverse import (
    DiscreteSensor,
    FullOrderShapeSensingSolver,
    IdentificationResult,
    MaterialParameterIdentifier,
    ParameterBounds,
    ReducedOrderShapeSensingSolver,
    ReducedSensorObservationOperator,
    SensorObservationOperator,
    ShapeSensingResult,
    StressFreeConfigurationSolver,
    StressFreeResult,
)
from psierra.multibody import MultiDomain
from psierra.multibody.system import MultiBodySystem
from psierra.reduction import (
    PODBasis,
    ReducedLinearDynamicSolver,
    ReducedLinearModel,
    ReducedLinearStaticSolver,
    ReducedSolverStats,
    SnapshotManager,
    SurfacePODBasis,
)

__version__ = "26.10"
__all__ = [
    "MultiBodySystem",
    "MultiDomain",
    "ContactSurface",
    "SurfaceContact",
    "ObstacleContact",
    "PlaneObstacle",
    "SphereObstacle",
    "CapsuleObstacle",
    "CylinderObstacle",
    "MeshObstacle",
    "PODBasis",
    "SurfacePODBasis",
    "SnapshotManager",
    "ReducedLinearModel",
    "ReducedLinearDynamicSolver",
    "ReducedLinearStaticSolver",
    "ReducedSolverStats",
    "ReducedIntegrationDomain",
    "ECSWTrainingMatrix",
    "ECSWOptimizer",
    "HyperReducedECSWModel",
    "HyperReducedDEIMModel",
    "HyperReducedStaticSolver",
    "HyperReducedDynamicSolver",
    "HyperReducedSolverStats",
    "ReducedObstacleContact",
    "DiscreteSensor",
    "SensorObservationOperator",
    "ReducedSensorObservationOperator",
    "ShapeSensingResult",
    "FullOrderShapeSensingSolver",
    "ReducedOrderShapeSensingSolver",
    "ParameterBounds",
    "IdentificationResult",
    "MaterialParameterIdentifier",
    "StressFreeResult",
    "StressFreeConfigurationSolver",
]
