from odmantic import Field, Model, Reference

from molecular_qm_models import QMInput
from molecular_qm_psi4.models.int_list import IntList
from simstack.models import FileStack, simstack_model


@simstack_model
class PySCFHessianInput(Model):
    """Optimized QMInput plus the SCF wavefunction written by pyscf_calculator."""

    field_name: str = "PySCFHessianInput"
    qm_input: QMInput = Reference()
    wavefunction: FileStack = Reference()


@simstack_model
class PySCFHessianStageInput(Model):
    """Wavefunction for one short Hessian stage.

    ``hessian_task_id`` is a hash of the QMInput, not the parent task id. Init
    and assembly are separate tasks, so contributions are stored under that
    hash. The field name is unchanged.
    """

    field_name: str = "PySCFHessianStageInput"
    hessian_task_id: str
    qm_input: QMInput = Reference()
    wavefunction: FileStack = Reference()
    integrals: FileStack = Reference()


@simstack_model
class PySCFHessianPlan(Model):
    """Batch size and aux-shell groups for one Hessian, without a live mean field.

    ``shell_starts[i]:shell_ends[i]`` is one aux-shell group. ``include_nlc``
    records whether the mean field includes VV10. PySCF ``do_nlc()`` returns
    that as a bool or as the libxc integers 0 and 1. The orchestrator launches
    cloud children from this plan and from rows already stored for the calculation.
    """

    field_name: str = "PySCFHessianPlan"
    n_atoms: int
    batch_size: int
    shell_starts: IntList = Reference()
    shell_ends: IntList = Reference()
    include_nlc: bool


@simstack_model
class PySCFHessianAtomsInput(Model):
    """One analytical-Hessian batch.

    ``hessian_task_id`` is a hash of the QMInput. Contributions are stored under
    that hash, so a later call for the same calculation, including one on
    another cloud VM, finds atoms that already finished.
    """

    field_name: str = "PySCFHessianAtomsInput"
    hessian_task_id: str
    qm_input: QMInput = Reference()
    wavefunction: FileStack = Reference()
    integrals: FileStack = Reference()


@simstack_model
class PySCFHessianAtomContribution(Model):
    """CPHF response and Coulomb slices for one atom of one pyscf_hessian task.

    ``mo1`` is ``(3, nao, nocc)``, ``mo_e1`` is ``(3, nocc, nocc)``,
    ``h1ao`` is ``(3, nao, nao)``, and ``rhoj1`` / ``wj1`` are ``(naux, 3)``.
    """

    field_name: str = "PySCFHessianAtomContribution"
    hessian_task_id: str = Field(index=True)
    atom_index: int = Field(index=True)
    n_atoms: int
    nao: int
    nocc: int
    naux: int
    mo1_file: FileStack = Reference()
    mo_e1_file: FileStack = Reference()
    h1ao_file: FileStack = Reference()
    rhoj1_file: FileStack = Reference()
    wj1_file: FileStack = Reference()


@simstack_model
class PySCFSpanSegmentInput(Model):
    """One aux-span VM of ``pyscf_span_calculator``.

    ``hessian_task_id`` is a hash of the QMInput. The parent stores one
    ``rhoj1`` and one ``wj1`` per atom before this VM starts. This VM streams
    one aux span and contracts it from those slices.
    """

    field_name: str = "PySCFSpanSegmentInput"
    hessian_task_id: str
    qm_input: QMInput = Reference()
    wavefunction: FileStack = Reference()
    shell_start: int
    shell_end: int


@simstack_model
class PySCFCphfSegmentInput(Model):
    """One atom-range CPHF VM of ``pyscf_span_calculator``.

    ``hessian_task_id`` is a hash of the QMInput. The parent stores one
    ``h1ao`` per atom before this VM starts. This VM solves ``[atom_start,
    atom_end)`` and writes ``mo1`` and ``mo_e1`` for those atoms.
    """

    field_name: str = "PySCFCphfSegmentInput"
    hessian_task_id: str
    qm_input: QMInput = Reference()
    wavefunction: FileStack = Reference()
    atom_start: int
    atom_end: int


@simstack_model
class PySCFHessianPartialInput(Model):
    """One cloud chunk of the density-fitted partial Hessian.

    ``piece`` is ``aux``, ``xc`` or ``nlc``. An aux piece covers aux shells
    ``[shell_start, shell_end)``. XC and NLC pieces are not aux ranges, so both
    shell bounds are 0.
    """

    field_name: str = "PySCFHessianPartialInput"
    hessian_task_id: str
    qm_input: QMInput = Reference()
    wavefunction: FileStack = Reference()
    integrals: FileStack = Reference()
    piece: str
    shell_start: int
    shell_end: int


@simstack_model
class PySCFHessianPartialContribution(Model):
    """Stored ``(natm, natm, 3, 3)`` piece of one pyscf_hessian task."""

    field_name: str = "PySCFHessianPartialContribution"
    hessian_task_id: str = Field(index=True)
    piece: str = Field(index=True)
    shell_start: int = Field(index=True)
    shell_end: int = Field(index=True)
    n_atoms: int
    partial_file: FileStack = Reference()


@simstack_model
class PySCFHessianMemoryRecord(Model):
    """Allocated PySCF budget and the DF Hessian peak for one Hessian task.

    Written by ``pyscf_hessian_init`` and by each child that builds the mean field
    (``pyscf_hessian_for_atoms_ext`` and ``pyscf_hessian_partial_ext``).
    ``hessian_task_id`` is a hash of the QMInput. ``task_id`` is the task that
    recorded the row. ``scope`` is ``df_hessian``, an atom span such as
    ``atoms 20-39``, or a partial span such as ``aux 0:400``.

    ``allocated_memory_mb`` is the PySCF ``max_memory`` budget. For init
    and a partial child, ``required_memory_mb`` is the density-fitted partial
    peak from ``df_hessian_memory``. For an atom batch it is the ``make_h1``
    peak at PySCF's 480-function aux block: the XC derivative, a Coulomb
    buffer for every atom, ``int3c2e_ip1``, the hybrid einsum copy, and the
    ``(blk, nao, nao)`` exchange fit. The coefficient HDF5 file is not in
    this peak. Its page cache is fsynced and dropped after each atom; a
    def2-SVP file for the whole molecule is tens of GB and SIGKILLs a 32 GB
    cgroup while those pages are still dirty.
    """

    field_name: str = "PySCFHessianMemoryRecord"
    hessian_task_id: str = Field(index=True)
    task_id: str = Field(index=True)
    node_name: str = Field(index=True)
    call_path: str
    scope: str
    n_atoms: int
    basis: str
    functional: str
    allocated_memory_mb: float
    required_memory_mb: float
    fits: bool
    nao: int
    naux: int
    nocc: int
    aux_blk: int
