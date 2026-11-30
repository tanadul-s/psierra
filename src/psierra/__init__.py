"""
Project Sierra - High-Performance Finite Element Structural Analysis Package.
"""

from psierra.multibody.system import MultiBodySystem
from psierra.multibody import MultiDomain
from psierra.contact import (
    ContactSurface,
    SurfaceContact,
    ObstacleContact,
    PlaneObstacle,
    SphereObstacle,
    CapsuleObstacle,
    CylinderObstacle,
    MeshObstacle,
)
from psierra.reduction import (
    PODBasis,
    SurfacePODBasis,
    SnapshotManager,
    ReducedLinearModel,
    ReducedLinearDynamicSolver,
    ReducedLinearStaticSolver,
    ReducedSolverStats,
)
from psierra.hyperreduction import (
    ReducedIntegrationDomain,
    ECSWTrainingMatrix,
    ECSWOptimizer,
    HyperReducedECSWModel,
    HyperReducedDEIMModel,
    HyperReducedStaticSolver,
    HyperReducedDynamicSolver,
    HyperReducedSolverStats,
    ReducedObstacleContact,
)
from psierra.inverse import (
    DiscreteSensor,
    SensorObservationOperator,
    ReducedSensorObservationOperator,
    ShapeSensingResult,
    FullOrderShapeSensingSolver,
    ReducedOrderShapeSensingSolver,
    ParameterBounds,
    IdentificationResult,
    MaterialParameterIdentifier,
    StressFreeResult,
    StressFreeConfigurationSolver,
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
