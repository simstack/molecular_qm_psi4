import asyncio
import inspect
from types import SimpleNamespace

import pytest

from molecular_qm_models import (
    Atom,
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
from molecular_qm_psi4.nodes.compare_conformers import CompareConformersResult
from molecular_qm_psi4.nodes.multistep_optimizer import PreOptimizerInput
from molecular_qm_psi4.nodes.pyscf_span_calculator import pyscf_span_calculator
from molecular_qm_psi4.nodes.thermo_benchmark2 import (
    ThermoBenchmark2MethodList,
    ThermoBenchmark2Step,
)
from molecular_qm_psi4.nodes.thermo_span_benchmark import thermo_span_benchmark
from molecular_qm_psi4.util.qm_engine import QMEngine, run_qm_calculator
from simstack.core.definitions import TaskStatus
from simstack.util.docstring_parser import DocstringParser


def _method_step():
    return ThermoBenchmark2Step.model_validate(
        {
            "basis_set": {"basis_set": BasisSetEnum.Def2_TZVP.value},
            "functional": {"functional": "PBE0"},
            "scf_accuracy": SCFAccuracy.Tight.value,
            "dft_grid": GridType.Grid4.value,
            "optimization_accuracy": OptimizationAccuracy.Tight.value,
        }
    )


def test_thermo_span_benchmark_documents_the_span_calculator():
    parsed = DocstringParser(inspect.unwrap(thermo_span_benchmark).__doc__)
    results = parsed.simstack_results()
    if results is None or results["table"]["type"] != "SimpleTable":
        raise AssertionError("thermo_span_benchmark table result is missing")
    called = parsed.called_nodes()
    if called != [
        "multistep_optimizer",
        "compare_span_conformers",
    ]:
        raise AssertionError(f"called nodes are {called}")


@pytest.mark.asyncio
async def test_run_qm_calculator_uses_the_passed_node_and_does_not_forward_it():
    seen = {}

    async def fake_calculator(qm_input, **kwargs):
        seen["qm_input"] = qm_input
        seen["kwargs"] = kwargs
        return "ran"

    qm_input = object()
    result = await run_qm_calculator(
        qm_input, QMEngine.PYSCF, calculator=fake_calculator, node_runner="runner"
    )
    if result != "ran" or seen["qm_input"] is not qm_input:
        raise AssertionError("the explicit calculator was not called")
    if "calculator" in seen["kwargs"] or seen["kwargs"].get("node_runner") != "runner":
        raise AssertionError(f"calculator kwargs were {seen['kwargs']}")
    with pytest.raises(ValueError, match="node function"):
        await run_qm_calculator(qm_input, QMEngine.PYSCF, calculator="pyscf_span_calculator")


@pytest.mark.asyncio
async def test_thermo_span_benchmark_passes_the_span_calculator(monkeypatch):
    atoms = [Atom(element="C", x=0.0, y=0.0, z=0.0)]
    first = Molecule(field_name="pair", smiles="C", formula="C", atoms=atoms)
    second = Molecule(field_name="pair", smiles="C", formula="C", atoms=list(atoms))
    seen = []

    async def initialize():
        return None

    async def persist_input(opts, node_runner, db=None):
        return opts

    async def persist_molecule(molecule, node_runner, step_name, db=None):
        return molecule

    async def optimizer(qm_input, preopt, **kwargs):
        seen.append(kwargs.get("calculator"))
        return QMResult(final_structure=Molecule.from_molecule(qm_input.molecule))

    async def compare(arg, **kwargs):
        seen.append(kwargs.get("calculator"))
        raise RuntimeError("compared")

    node = inspect.unwrap(thermo_span_benchmark)
    module = inspect.getmodule(node)
    monkeypatch.setattr(
        module,
        "context",
        SimpleNamespace(initialize=initialize, db=SimpleNamespace(save=initialize)),
    )
    monkeypatch.setattr(module, "_persist_qm_input", persist_input)
    monkeypatch.setattr(module, "_persist_step_molecule", persist_molecule)
    monkeypatch.setattr(module, "multistep_optimizer", optimizer)
    monkeypatch.setattr(module, "compare_span_conformers", compare)
    step = _method_step()
    runner = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        table=None,
        fail=lambda message: SimpleNamespace(error_message=message, status=TaskStatus.FAILED),
        succeed=lambda: SimpleNamespace(status=TaskStatus.COMPLETED),
    )
    result = await node(
        QMInput(molecule=first, basis_set=step.basis_set, functional=step.functional),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        second,
        ThermoBenchmark2MethodList(elements=[step]),
        node_runner=runner,
    )
    if seen != [pyscf_span_calculator, pyscf_span_calculator, pyscf_span_calculator]:
        raise AssertionError(f"calculators passed to children were {seen}")
    if result.status != TaskStatus.FAILED or "compared" not in result.error_message:
        raise AssertionError(getattr(result, "error_message", result))


def _compare_result(arg, delta_delta_g):
    return CompareConformersResult(
        molecule2=arg.molecule,
        qm_input=arg.qm_input,
        delta_delta_g=delta_delta_g,
        delta_delta_zpe_tot=0.2,
        delta_h=0.3,
        g_minus_elec_1=0.4,
        g_minus_elec_2=0.5,
        delta_g_minus_elec=0.1,
        delta_e_scf=0.6,
        delta_e_thermo=0.7,
        delta_s=0.8,
        final_molecule1=arg.qm_input.molecule,
        final_molecule2=arg.molecule,
    )


@pytest.mark.asyncio
async def test_thermo_span_benchmark_runs_method_compares_in_parallel(monkeypatch):
    atoms = [Atom(element="C", x=0.0, y=0.0, z=0.0)]
    first = Molecule(field_name="pair", smiles="C", formula="C", atoms=atoms)
    second = Molecule(field_name="pair", smiles="C", formula="C", atoms=list(atoms))
    started = {"count": 0, "release": asyncio.Event()}
    names = []

    async def initialize():
        return None

    async def persist_input(opts, node_runner, db=None):
        return opts

    async def persist_molecule(molecule, node_runner, step_name, db=None):
        return molecule

    async def optimizer(qm_input, preopt, **kwargs):
        return QMResult(final_structure=Molecule.from_molecule(qm_input.molecule))

    async def compare(arg, **kwargs):
        names.append(kwargs.get("custom_name"))
        started["count"] += 1
        if started["count"] < 2:
            await asyncio.wait_for(started["release"].wait(), timeout=2)
        else:
            started["release"].set()
        delta = 1.5 if arg.qm_input.basis_set.basis_set == BasisSetEnum.Def2_TZVP else 2.5
        return _compare_result(arg, delta)

    node = inspect.unwrap(thermo_span_benchmark)
    module = inspect.getmodule(node)
    monkeypatch.setattr(
        module,
        "context",
        SimpleNamespace(initialize=initialize, db=SimpleNamespace(save=initialize)),
    )
    monkeypatch.setattr(module, "_persist_qm_input", persist_input)
    monkeypatch.setattr(module, "_persist_step_molecule", persist_molecule)
    monkeypatch.setattr(module, "multistep_optimizer", optimizer)
    monkeypatch.setattr(module, "compare_span_conformers", compare)
    methods = ThermoBenchmark2MethodList(
        elements=[
            _method_step(),
            ThermoBenchmark2Step.model_validate(
                {
                    "basis_set": {"basis_set": BasisSetEnum.Def2_SVP.value},
                    "functional": {"functional": "PBE"},
                    "scf_accuracy": SCFAccuracy.Medium.value,
                    "dft_grid": GridType.Grid2.value,
                    "optimization_accuracy": OptimizationAccuracy.Medium.value,
                }
            ),
        ]
    )
    runner = SimpleNamespace(
        info=lambda *args, **kwargs: None,
        table=None,
        fail=lambda message: SimpleNamespace(error_message=message, status=TaskStatus.FAILED),
        succeed=lambda: SimpleNamespace(status=TaskStatus.COMPLETED, table=runner.table),
    )
    result = await node(
        QMInput(
            molecule=first,
            basis_set=BasisSet(basis_set=BasisSetEnum.Def2_TZVP),
            functional=Functional(functional="PBE0"),
        ),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        second,
        methods,
        node_runner=runner,
    )
    if result.status != TaskStatus.COMPLETED:
        raise AssertionError(getattr(result, "error_message", result))
    if started["count"] != 2:
        raise AssertionError(f"compare_span_conformers started {started['count']} times")
    if len(names) != 2 or names[0] == names[1]:
        raise AssertionError(f"custom names were {names}")
    if not all(isinstance(name, str) and name.startswith("pyscf-span-") for name in names):
        raise AssertionError(f"custom names were {names}")
    if len(runner.table.row) != 2:
        raise AssertionError(f"table rows were {runner.table.row}")
    if runner.table.row[0]["DDG"] != 1.5 or runner.table.row[1]["DDG"] != 2.5:
        raise AssertionError(f"table rows were {runner.table.row}")
    if runner.table.row[0]["basis_set"] != BasisSetEnum.Def2_TZVP.value:
        raise AssertionError(f"first row basis was {runner.table.row[0]['basis_set']}")
    if runner.table.row[1]["basis_set"] != BasisSetEnum.Def2_SVP.value:
        raise AssertionError(f"second row basis was {runner.table.row[1]['basis_set']}")


@pytest.mark.asyncio
async def test_thermo_span_benchmark_keeps_finished_rows_when_one_method_fails(monkeypatch):
    atoms = [Atom(element="C", x=0.0, y=0.0, z=0.0)]
    first = Molecule(field_name="pair", smiles="C", formula="C", atoms=atoms)
    second = Molecule(field_name="pair", smiles="C", formula="C", atoms=list(atoms))

    async def initialize():
        return None

    async def persist_input(opts, node_runner, db=None):
        return opts

    async def persist_molecule(molecule, node_runner, step_name, db=None):
        return molecule

    async def optimizer(qm_input, preopt, **kwargs):
        return QMResult(final_structure=Molecule.from_molecule(qm_input.molecule))

    async def compare(arg, **kwargs):
        if arg.qm_input.basis_set.basis_set == BasisSetEnum.Def2_SVP:
            raise RuntimeError("span pair failed")
        return _compare_result(arg, 1.5)

    node = inspect.unwrap(thermo_span_benchmark)
    module = inspect.getmodule(node)
    monkeypatch.setattr(
        module,
        "context",
        SimpleNamespace(initialize=initialize, db=SimpleNamespace(save=initialize)),
    )
    monkeypatch.setattr(module, "_persist_qm_input", persist_input)
    monkeypatch.setattr(module, "_persist_step_molecule", persist_molecule)
    monkeypatch.setattr(module, "multistep_optimizer", optimizer)
    monkeypatch.setattr(module, "compare_span_conformers", compare)
    methods = ThermoBenchmark2MethodList(
        elements=[
            _method_step(),
            ThermoBenchmark2Step.model_validate(
                {
                    "basis_set": {"basis_set": BasisSetEnum.Def2_SVP.value},
                    "functional": {"functional": "PBE"},
                    "scf_accuracy": SCFAccuracy.Medium.value,
                    "dft_grid": GridType.Grid2.value,
                    "optimization_accuracy": OptimizationAccuracy.Medium.value,
                }
            ),
        ]
    )
    runner = SimpleNamespace(table=None, error_message=None, status=None)

    def info(*args, **kwargs):
        return None

    def fail(message):
        runner.error_message = message
        runner.status = TaskStatus.FAILED
        return runner

    def succeed():
        runner.status = TaskStatus.COMPLETED
        return runner

    runner.info = info
    runner.fail = fail
    runner.succeed = succeed
    first_method = methods.elements[0]
    result = await node(
        QMInput(
            molecule=first,
            basis_set=first_method.basis_set,
            functional=first_method.functional,
        ),
        PreOptimizerInput(engine=QMEngine.PYSCF),
        second,
        methods,
        node_runner=runner,
    )
    if result.status != TaskStatus.FAILED or "span pair failed" not in result.error_message:
        raise AssertionError(getattr(result, "error_message", result))
    if len(result.table.row) != 1:
        raise AssertionError(f"table rows were {result.table.row}")
    if result.table.row[0]["basis_set"] != BasisSetEnum.Def2_TZVP.value:
        raise AssertionError(f"kept row was {result.table.row[0]}")
    if result.table.row[0]["DDG"] != 1.5:
        raise AssertionError(f"kept row was {result.table.row[0]}")
