from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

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
from molecular_qm_models.dispersion_correction import (
    DispersionCorrection,
    DispersionCorrectionEnum,
)
from molecular_qm_models.energy_units import MolecularEnergyUnitEnum, convert_energy_unit
from molecular_qm_psi4.nodes.multistep_optimizer import PreOptimizerInput
from molecular_qm_psi4.util.qm_engine import QMEngine
from molecular_qm_psi4.nodes.thermo_benchmark2 import (
    ThermoBenchmark2MethodList,
    ThermoBenchmark2Step,
)
from molecular_qm_psi4.nodes.thermo_benchmark_reference import (
    thermo_benchmark_reference,
)
from simstack.core.definitions import TaskStatus
from simstack.models.simple_table import SimpleTable


@pytest.fixture(scope="session", autouse=True)
def initialized_context():
    """These tests mock context and child nodes and do not open Mongo."""
    yield


def _water():
    molecule = Molecule.from_sites(
        elements=["O", "H", "H"],
        sites=[[0.0, 0.0, 0.117], [0.0, 0.755, -0.471], [0.0, -0.755, -0.471]],
    )
    molecule.smiles = "O"
    molecule.formula = "H2O"
    return molecule


def _qm_input(molecule):
    return QMInput(
        molecule=molecule,
        basis_set=BasisSet(basis_set=BasisSetEnum.Def2_SVP),
        functional=Functional(functional="PBE"),
    )


def _methods():
    pbe_d3 = Functional(
        functional="PBE",
        dispersion_correction=DispersionCorrection(value=DispersionCorrectionEnum.D3),
    )
    pbe_d3bj = Functional(
        functional="PBE",
        dispersion_correction=DispersionCorrection(value=DispersionCorrectionEnum.D3BJ),
    )
    return ThermoBenchmark2MethodList(
        elements=[
            ThermoBenchmark2Step(
                basis_set=BasisSet(basis_set=BasisSetEnum.Def2_SVP),
                functional=pbe_d3,
                scf_accuracy=SCFAccuracy.Tight,
                dft_grid=GridType.Grid4,
                optimization_accuracy=OptimizationAccuracy.Strong,
            ),
            ThermoBenchmark2Step(
                basis_set=BasisSet(basis_set=BasisSetEnum.Def2_TZVP),
                functional=pbe_d3bj,
                scf_accuracy=SCFAccuracy.VeryTight,
                dft_grid=GridType.Grid5,
                optimization_accuracy=OptimizationAccuracy.Tight,
            ),
        ]
    )


def _kcal(value):
    return convert_energy_unit(
        MolecularEnergyUnitEnum.HARTREE,
        value,
        MolecularEnergyUnitEnum.KCAL_PER_MOL,
    )


def _thermo_table(g_tot, g_elec, h_tot, zpe, e_tot, s_tot):
    table = SimpleTable(name="Thermodynamics Table")
    table.add_column("Label", "string")
    table.add_column("elec", "number")
    table.add_column("tot", "number")
    table.add_row({"Label": "G", "elec": g_elec, "tot": g_tot})
    table.add_row({"Label": "H", "tot": h_tot})
    table.add_row({"Label": "ZPE", "tot": zpe})
    table.add_row({"Label": "E", "tot": e_tot})
    table.add_row({"Label": "S", "tot": s_tot})
    return table


def _frequencies(wavenumber=100.0):
    table = SimpleTable(name="Vibrational Frequencies")
    table.add_column("Mode", "number")
    table.add_column("Wavenumber", "number")
    table.add_row({"Mode": 1, "Wavenumber": wavenumber})
    return table


def _reference_result(molecule, g_tot, g_elec, h_tot, zpe, e_tot, s_tot, scf, wavenumber=100.0):
    optimized = Molecule.from_molecule(molecule)
    optimized.smiles = molecule.smiles
    optimized.formula = molecule.formula
    optimized.field_name = molecule.field_name
    return SimpleNamespace(
        status=TaskStatus.COMPLETED,
        qm_result=QMResult(final_structure=optimized, final_energy=scf),
        thermodynamics_table=_thermo_table(g_tot, g_elec, h_tot, zpe, e_tot, s_tot),
        vibrational_frequencies=_frequencies(wavenumber),
    )


@pytest.mark.asyncio
async def test_optimizer_then_reference_product(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    mol1 = _water()
    mol2 = _water()
    mol2.formula = "H2O-b"
    methods = _methods()
    order = []

    async def fake_optimizer(qm_input, preopt, **kwargs):
        order.append(("opt", qm_input.molecule.formula, qm_input.frequencies))
        assert preopt.engine is QMEngine.PYSCF
        optimized = Molecule.from_molecule(qm_input.molecule)
        optimized.smiles = qm_input.molecule.smiles
        optimized.formula = f"{qm_input.molecule.formula}-opt"
        optimized.field_name = qm_input.molecule.field_name
        return SimpleNamespace(
            qm_result=QMResult(final_structure=optimized, final_energy=-76.0)
        )

    async def fake_reference(qm_input, **kwargs):
        order.append(
            (
                "ref",
                qm_input.molecule.formula,
                qm_input.basis_set.basis_set.value,
                qm_input.functional.functional.value,
                qm_input.functional.dispersion_correction.value,
                qm_input.scf_accuracy,
                qm_input.grid_type,
                qm_input.optimization_accuracy,
                qm_input.max_optimization_iterations,
                qm_input.optimization,
                qm_input.frequencies,
            )
        )
        if qm_input.molecule.formula == "H2O-opt":
            return _reference_result(
                qm_input.molecule,
                g_tot=-75.90,
                g_elec=-76.00,
                h_tot=-75.95,
                zpe=0.020,
                e_tot=-75.96,
                s_tot=0.050,
                scf=-76.00,
            )
        return _reference_result(
            qm_input.molecule,
            g_tot=-75.80,
            g_elec=-75.99,
            h_tot=-75.85,
            zpe=0.021,
            e_tot=-75.86,
            s_tot=0.055,
            scf=-75.99,
        )

    async def keep(model, *args, **kwargs):
        return model

    monkeypatch.setattr(mod, "multistep_optimizer_reference", fake_optimizer)
    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    monkeypatch.setattr(mod, "_persist_qm_input", keep)
    monkeypatch.setattr(mod, "_persist_step_molecule", keep)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=AsyncMock())),
    )

    node_runner = MagicMock()
    node_runner.succeed = MagicMock(return_value=node_runner)
    node_runner.fail = MagicMock(return_value=node_runner)

    result = await thermo_benchmark_reference.__wrapped__(
        _qm_input(mol1),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        mol2,
        methods,
        node_runner=node_runner,
    )

    assert result is node_runner
    assert [step[0] for step in order] == ["opt", "opt", "ref", "ref", "ref", "ref"]
    assert order[0][1:] == ("H2O", False)
    assert order[1][1:] == ("H2O-b", False)
    assert [step[1] for step in order[2:]] == [
        "H2O-opt",
        "H2O-b-opt",
        "H2O-opt",
        "H2O-b-opt",
    ]
    assert [(step[2], step[3], step[4]) for step in order[2:4]] == [
        ("def2-SVP", "PBE", DispersionCorrectionEnum.D3),
        ("def2-SVP", "PBE", DispersionCorrectionEnum.D3),
    ]
    assert [(step[5], step[6], step[7], step[8]) for step in order[2:4]] == [
        (SCFAccuracy.Tight, GridType.Grid4, OptimizationAccuracy.Strong, 300),
        (SCFAccuracy.Tight, GridType.Grid4, OptimizationAccuracy.Strong, 300),
    ]
    assert all(step[9] is True and step[10] is True for step in order[2:])
    assert len(node_runner.table.row) == 2
    row = node_runner.table.row[0]
    assert row["name"] == "H2O"
    assert row["engine"] == "pyscf"
    assert row["dispersion_correction"] == "D3"
    assert row["DDG"] == pytest.approx(_kcal(0.10))
    assert row["DDZ"] == pytest.approx(_kcal(0.001))
    assert row["DDH"] == pytest.approx(_kcal(0.10))
    assert row["G_minus_elec_1"] == pytest.approx(_kcal(0.10))
    assert row["G_minus_elec_2"] == pytest.approx(_kcal(0.19))
    assert row["DDG_minus_elec"] == pytest.approx(_kcal(0.09))
    assert row["DE_scf"] == pytest.approx(_kcal(0.01))
    assert row["DE_thermo"] == pytest.approx(_kcal(0.10))
    assert row["DS"] == pytest.approx(0.005)
    assert node_runner.table.row[1]["dispersion_correction"] == "D3BJ"
    node_runner.fail.assert_not_called()


@pytest.mark.asyncio
async def test_default_conformer_names_use_formula(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    mol1 = _water()
    mol1.field_name = "Molecule"
    mol2 = _water()
    mol2.field_name = "molecule"
    names = []

    async def fake_optimizer(qm_input, preopt, **kwargs):
        optimized = Molecule.from_molecule(qm_input.molecule)
        optimized.smiles = qm_input.molecule.smiles
        optimized.formula = qm_input.molecule.formula
        optimized.field_name = qm_input.molecule.field_name
        return SimpleNamespace(
            qm_result=QMResult(final_structure=optimized, final_energy=-76.0)
        )

    async def persist_molecule(molecule, node_runner, step_name, db=None):
        names.append(molecule.field_name)
        return molecule

    async def stop_reference(qm_input, **kwargs):
        raise RuntimeError("past-names")

    async def keep(model, *args, **kwargs):
        return model

    monkeypatch.setattr(mod, "multistep_optimizer_reference", fake_optimizer)
    monkeypatch.setattr(mod, "pyscf_reference_calculator", stop_reference)
    monkeypatch.setattr(mod, "_persist_qm_input", keep)
    monkeypatch.setattr(mod, "_persist_step_molecule", persist_molecule)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=AsyncMock())),
    )

    with pytest.raises(RuntimeError, match="past-names"):
        await thermo_benchmark_reference.__wrapped__(
            _qm_input(mol1),
            PreOptimizerInput(engine=QMEngine.PYSCF),
            mol2,
            _methods(),
            node_runner=MagicMock(),
        )

    assert names == ["H2O", "H2O"]


@pytest.mark.asyncio
async def test_rejects_different_conformer_names(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    mol1 = _water()
    mol1.field_name = "boat"
    mol2 = _water()
    mol2.field_name = "chair"

    async def fake_optimizer(qm_input, preopt, **kwargs):
        raise AssertionError("optimizer should not run")

    monkeypatch.setattr(mod, "multistep_optimizer_reference", fake_optimizer)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=AsyncMock())),
    )

    with pytest.raises(ValueError, match="does not match"):
        await thermo_benchmark_reference.__wrapped__(
            _qm_input(mol1),
            PreOptimizerInput(engine=QMEngine.PYSCF),
            mol2,
            _methods(),
            node_runner=MagicMock(),
        )


@pytest.mark.asyncio
async def test_rejects_non_pyscf_engine():
    node_runner = MagicMock()
    with pytest.raises(ValueError, match="uses PySCF"):
        await thermo_benchmark_reference.__wrapped__(
            _qm_input(_water()),
            PreOptimizerInput(engine=QMEngine.PSI4),
            _water(),
            _methods(),
            node_runner=node_runner,
        )


@pytest.mark.asyncio
async def test_blank_formula_is_derived_from_atoms(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    molecule = _water()
    molecule.formula = "  "
    saved = []

    async def save(obj):
        saved.append(obj)

    async def stop_optimizer(*args, **kwargs):
        raise RuntimeError("formula-filled")

    monkeypatch.setattr(mod, "multistep_optimizer_reference", stop_optimizer)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=save)),
    )

    with pytest.raises(RuntimeError, match="formula-filled"):
        await thermo_benchmark_reference.__wrapped__(
            _qm_input(molecule),
            PreOptimizerInput(engine=QMEngine.PYSCF),
            _water(),
            _methods(),
            node_runner=MagicMock(),
        )

    assert molecule.formula == "H2O"
    assert molecule in saved


@pytest.mark.asyncio
async def test_rejects_empty_method_list():
    node_runner = MagicMock()
    with pytest.raises(ValueError, match="methods is empty"):
        await thermo_benchmark_reference.__wrapped__(
            _qm_input(_water()),
            PreOptimizerInput(engine=QMEngine.PYSCF),
            _water(),
            ThermoBenchmark2MethodList(elements=[]),
            node_runner=node_runner,
        )


@pytest.mark.asyncio
async def test_optimizer_failure_skips_reference(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    async def fake_optimizer(qm_input, preopt, **kwargs):
        return SimpleNamespace()

    async def fake_reference(qm_input, **kwargs):
        raise AssertionError("pyscf_reference_calculator should not run")

    async def keep(model, *args, **kwargs):
        return model

    monkeypatch.setattr(mod, "multistep_optimizer_reference", fake_optimizer)
    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    monkeypatch.setattr(mod, "_persist_qm_input", keep)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=AsyncMock())),
    )

    node_runner = MagicMock()
    node_runner.fail = MagicMock(return_value=node_runner)
    result = await thermo_benchmark_reference.__wrapped__(
        _qm_input(_water()),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        _water(),
        _methods(),
        node_runner=node_runner,
    )
    assert result is node_runner
    message = node_runner.fail.call_args.args[0]
    assert "multistep_optimizer_reference failed for molecule 1" in message


@pytest.mark.asyncio
async def test_reference_failure_stops_the_benchmark(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    async def fake_optimizer(qm_input, preopt, **kwargs):
        optimized = Molecule.from_molecule(qm_input.molecule)
        optimized.smiles = qm_input.molecule.smiles
        optimized.formula = qm_input.molecule.formula
        optimized.field_name = qm_input.molecule.field_name
        return SimpleNamespace(
            qm_result=QMResult(final_structure=optimized, final_energy=-76.0)
        )

    async def fake_reference(qm_input, **kwargs):
        return SimpleNamespace(status=TaskStatus.FAILED, error_message="scf did not converge")

    async def keep(model, *args, **kwargs):
        return model

    monkeypatch.setattr(mod, "multistep_optimizer_reference", fake_optimizer)
    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    monkeypatch.setattr(mod, "_persist_qm_input", keep)
    monkeypatch.setattr(mod, "_persist_step_molecule", keep)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=AsyncMock())),
    )

    node_runner = MagicMock()
    node_runner.fail = MagicMock(return_value=node_runner)
    result = await thermo_benchmark_reference.__wrapped__(
        _qm_input(_water()),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        _water(),
        _methods(),
        node_runner=node_runner,
    )
    assert result is node_runner
    message = node_runner.fail.call_args.args[0]
    assert "pyscf_reference_calculator failed for molecule 1" in message
    assert "scf did not converge" in message


@pytest.mark.asyncio
async def test_imaginary_frequency_fails_the_benchmark(monkeypatch):
    import molecular_qm_psi4.nodes.thermo_benchmark_reference as mod

    async def fake_optimizer(qm_input, preopt, **kwargs):
        optimized = Molecule.from_molecule(qm_input.molecule)
        optimized.smiles = qm_input.molecule.smiles
        optimized.formula = qm_input.molecule.formula
        optimized.field_name = qm_input.molecule.field_name
        return SimpleNamespace(
            qm_result=QMResult(final_structure=optimized, final_energy=-76.0)
        )

    async def fake_reference(qm_input, **kwargs):
        return _reference_result(
            qm_input.molecule,
            g_tot=-75.90,
            g_elec=-76.00,
            h_tot=-75.95,
            zpe=0.020,
            e_tot=-75.96,
            s_tot=0.050,
            scf=-76.00,
            wavenumber=-80.0,
        )

    async def keep(model, *args, **kwargs):
        return model

    monkeypatch.setattr(mod, "multistep_optimizer_reference", fake_optimizer)
    monkeypatch.setattr(mod, "pyscf_reference_calculator", fake_reference)
    monkeypatch.setattr(mod, "_persist_qm_input", keep)
    monkeypatch.setattr(mod, "_persist_step_molecule", keep)
    monkeypatch.setattr(
        mod,
        "context",
        SimpleNamespace(initialize=AsyncMock(), db=SimpleNamespace(save=AsyncMock())),
    )

    node_runner = MagicMock()
    node_runner.fail = MagicMock(return_value=node_runner)
    result = await thermo_benchmark_reference.__wrapped__(
        _qm_input(_water()),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        _water(),
        _methods(),
        node_runner=node_runner,
    )
    assert result is node_runner
    message = node_runner.fail.call_args.args[0]
    assert "Imaginary frequencies" in message
