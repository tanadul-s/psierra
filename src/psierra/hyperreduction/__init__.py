"""
Hyper-Reduction Framework (ECSW & DEIM).

Provides:
- ReducedIntegrationDomain: Sparse cubature mesh sub-domain and positive weights.
- ECSWTrainingMatrix: Elemental virtual work training matrix builder.
- ECSWOptimizer: Greedy active-set Non-Negative Least Squares (NNLS) cubature selector.
- HyperReducedECSWModel: ECSW empirical cubature mechanical continuum model.
- HyperReducedDEIMModel: Discrete Empirical Interpolation Method (DEIM) mechanical continuum model.
- ContactAwareHyperReducedModel: Contact-aware cubature mechanical continuum model.
- HyperReducedStaticSolver: Dense r x r Newton-Raphson static equilibrium solver.
- HyperReducedDynamicSolver: Real-time Generalized-alpha nonlinear dynamic solver.
- HyperReducedQuasiStaticSolver: Rate-dependent viscoelastic quasi-static solver.
- HyperReducedDynamicRelaxationSolver: Explicit kinetic energy peak-damping solver.
- HyperReducedSolverStats: Execution performance and energy telemetry container.
"""

from psierra.hyperreduction.contact import ReducedObstacleContact
from psierra.hyperreduction.contact_ecsw import (
    ContactAwareECSWOptimizer,
    ContactAwareECSWTrainingMatrix,
    ContactAwareHyperReducedModel,
    ContactAwareReducedIntegrationDomain,
)
from psierra.hyperreduction.deim import (
    DEIMForceBasis,
    greedy_deim,
    q_deim,
)
from psierra.hyperreduction.deim_model import HyperReducedDEIMModel
from psierra.hyperreduction.dynamic import (
    HyperReducedDynamicSolver,
    HyperReducedSolverStats,
)
from psierra.hyperreduction.dynamic_relaxation import (
    HyperReducedDynamicRelaxationSolver,
    HyperReducedDynamicRelaxationStats,
)
from psierra.hyperreduction.ecsw import (
    ECSWOptimizer,
    ECSWTrainingMatrix,
    ReducedIntegrationDomain,
)
from psierra.hyperreduction.ecsw_model import HyperReducedECSWModel
from psierra.hyperreduction.quasi_static import HyperReducedQuasiStaticSolver
from psierra.hyperreduction.snapshots import ForceSnapshotManager
from psierra.hyperreduction.static import HyperReducedStaticSolver

__all__ = [
    "ReducedIntegrationDomain",
    "ECSWTrainingMatrix",
    "ECSWOptimizer",
    "ContactAwareReducedIntegrationDomain",
    "ContactAwareECSWTrainingMatrix",
    "ContactAwareECSWOptimizer",
    "ContactAwareHyperReducedModel",
    "greedy_deim",
    "q_deim",
    "DEIMForceBasis",
    "ForceSnapshotManager",
    "HyperReducedECSWModel",
    "HyperReducedDEIMModel",
    "HyperReducedStaticSolver",
    "HyperReducedDynamicSolver",
    "HyperReducedDynamicRelaxationSolver",
    "HyperReducedQuasiStaticSolver",
    "HyperReducedSolverStats",
    "HyperReducedDynamicRelaxationStats",
    "ReducedObstacleContact",
]
