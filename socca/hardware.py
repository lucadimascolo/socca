"""Detect an MPI launcher."""

import os

# set by common MPI launchers; SOCCA_MPI=1/0 forces MPI on/off
_MPI_ENV_VARS = [
    "OMPI_COMM_WORLD_SIZE",  # Open MPI
    "PMI_SIZE",  # MPICH / Intel MPI
    "PMIX_RANK",  # PMIx (srun --mpi=pmix, Open MPI 5)
    "MPI_LOCALNRANKS",  # MS-MPI
    "SLURM_MPI_TYPE",  # SLURM + MPI
]
LAUNCHED = os.environ.get("SOCCA_MPI") == "1" or (
    "SOCCA_MPI" not in os.environ
    and any(var in os.environ for var in _MPI_ENV_VARS)
)
