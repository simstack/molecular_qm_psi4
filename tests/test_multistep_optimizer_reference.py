from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from molecular_qm_dftb.models.dftb_input import DftbInput
from molecular_qm_models import (
    BasisSet,
    Functional,
    GridType,
    Molecule,
    OptimizationAccuracy,
    QMInput,
    QMResult,
    SCFAccuracy,
)
from molecular_qm_models.basis_set import BasisSetEnum
from molecular_qm_psi4.nodes.multistep_optimizer import (
    OptimizationStepInput,
    PreOptimizerInput,
)
from molecular_qm_psi4.nodes.multistep_optimizer_reference import (
    multistep_optimizer_reference,
)
from molecular_qm_psi4.util.qm_engine import QMEngine
from simstack.core.definitions import TaskStatus


@pytest.fixture(scope="session", autouse=True)
def initialized_context():
    """These tests mock child nodes and do not open the session Mongo fixture."""
    yield


def _water():
    molecule = Molecule.from_sites(
        elements=["O", "H", "H"],
        sites=[[0.0, 0.0, 0.117], [0.0, 0.755, -0.471], [0.0, -0.755, -0.471]],
    )
    molecule.smiles = "O"
    molecule.formula = "H2O"
    return molecule


def _step(basis):
    return OptimizationStepInput(
        basis_set=BasisSet(basis_set=basis),
        functional=Functional(functional="PBE"),
        scf_accuracy=SCFAccuracy.Tight,
        optimization_accuracy=OptimizationAccuracy.Strong,
        grid_type=GridType.Grid4,
    )


def _shifted(molecule, dx):
    sites = [[atom.x + dx, atom.y, atom.z] for atom in molecule.atoms]
    elements = [str(atom.element) for atom in molecule.atoms]
    copied = Molecule.from_sites(elements=elements, sites=sites)
    copied.smiles = molecule.smiles
    copied.formula = molecule.formula
    copied.field_name = molecule.field_name
    return copied


@pytest.mark.asyncio
async def test_steps_call_reference_calculator_and_propagate_geometry(monkeypatch):
    import molecular_qm_psi4.nodes.multistep_optimizer_reference as mod

    calls = []

    async def fake_reference(qm_input, **kwargs):
        calls.append(
            (
                qm_input.molecule.atoms[0].x,
                qm_input.basis_set.basis_set.value,
                qm_input.frequencies,
                qm_input.optimization,
                qm_input.max_optimization_iterations,
                qm_input.max_scf_iterations,
            )
        )
        optimized = _shifted(qm_input.molecule, 0.1)
        return SimpleNamespace(
            status=TaskStatus.COMPLETED,
            qm_result=QMResult(final_structure=optimized, final_energy=-76.0),
        )

    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    node_runner = MagicMock()
    node_runner.succeed = MagicMock(return_value=node_runner)
    node_runner.fail = MagicMock(return_value=node_runner)
    qm_input = QMInput(
        molecule=_water(),
        basis_set=BasisSet(basis_set=BasisSetEnum.Def2_SVP),
        functional=Functional(functional="PBE"),
        frequencies=True,
    )
    preopt = PreOptimizerInput(
        engine=QMEngine.PYSCF,
        steps=[
            _step(BasisSetEnum.Def2_SVP),
            _step(BasisSetEnum.Def2_TZVP),
        ],
    )

    result = await multistep_optimizer_reference.__wrapped__(
        qm_input, preopt, node_runner=node_runner
    )

    assert result is node_runner
    assert [call[1] for call in calls] == ["def2-SVP", "def2-TZVP"]
    assert [call[2] for call in calls] == [False, True]
    assert all(call[3] is True for call in calls)
    assert all(call[4] == 1000 and call[5] == 1000 for call in calls)
    assert calls[1][0] == pytest.approx(calls[0][0] + 0.1)
    assert node_runner.qm_result.final_structure.atoms[0].x == pytest.approx(
        calls[1][0] + 0.1
    )
    assert [row["step"] for row in node_runner.step_table.row] == [
        "pyscf-1",
        "pyscf-2",
        "total",
    ]
    node_runner.fail.assert_not_called()


@pytest.mark.asyncio
async def test_dftb_geometry_is_the_reference_start(monkeypatch):
    import molecular_qm_psi4.nodes.multistep_optimizer_reference as mod

    seen = []

    async def fake_dftb(molecule, opts, **kwargs):
        assert opts.optimization is True
        return SimpleNamespace(
            status=TaskStatus.COMPLETED,
            qm_result=QMResult(final_structure=_shifted(molecule, 0.2), final_energy=-10.0),
        )

    async def fake_reference(qm_input, **kwargs):
        seen.append(qm_input.molecule.atoms[0].x)
        return SimpleNamespace(
            status=TaskStatus.COMPLETED,
            qm_result=QMResult(
                final_structure=_shifted(qm_input.molecule, 0.0),
                final_energy=-76.0,
            ),
        )

    monkeypatch.setattr(mod, "dftb_calculator", fake_dftb)
    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    node_runner = MagicMock()
    node_runner.succeed = MagicMock(return_value=node_runner)
    node_runner.fail = MagicMock(return_value=node_runner)
    start = _water()
    qm_input = QMInput(
        molecule=start,
        basis_set=BasisSet(basis_set=BasisSetEnum.Def2_SVP),
        functional=Functional(functional="PBE"),
        frequencies=False,
    )

    await multistep_optimizer_reference.__wrapped__(
        qm_input,
        PreOptimizerInput(
            dftb_opt=True,
            dftb_input=DftbInput(),
            engine=QMEngine.PYSCF,
            steps=[_step(BasisSetEnum.Def2_SVP)],
        ),
        node_runner=node_runner,
    )

    assert seen == [pytest.approx(start.atoms[0].x + 0.2)]


@pytest.mark.asyncio
async def test_rejects_non_pyscf_engine():
    node_runner = MagicMock()
    with pytest.raises(ValueError, match="uses PySCF"):
        await multistep_optimizer_reference.__wrapped__(
            QMInput(
                molecule=_water(),
                basis_set=BasisSet(basis_set=BasisSetEnum.Def2_SVP),
                functional=Functional(functional="PBE"),
            ),
            PreOptimizerInput(
                engine=QMEngine.PSI4,
                steps=[_step(BasisSetEnum.Def2_SVP)],
            ),
            node_runner=node_runner,
        )


@pytest.mark.asyncio
async def test_reference_failure_stops_later_steps(monkeypatch):
    import molecular_qm_psi4.nodes.multistep_optimizer_reference as mod

    calls = []

    async def fake_reference(qm_input, **kwargs):
        calls.append(qm_input.basis_set.basis_set.value)
        raise RuntimeError("scf did not converge")

    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    node_runner = MagicMock()
    node_runner.fail = MagicMock(return_value=node_runner)

    result = await multistep_optimizer_reference.__wrapped__(
        QMInput(
            molecule=_water(),
            basis_set=BasisSet(basis_set=BasisSetEnum.Def2_SVP),
            functional=Functional(functional="PBE"),
        ),
        PreOptimizerInput(
            engine=QMEngine.PYSCF,
            steps=[
                _step(BasisSetEnum.Def2_SVP),
                _step(BasisSetEnum.Def2_TZVP),
            ],
        ),
        node_runner=node_runner,
    )

    assert result is node_runner
    assert calls == ["def2-SVP"]
    message = node_runner.fail.call_args.args[0]
    assert "pyscf-1 failed: scf did not converge" in message
