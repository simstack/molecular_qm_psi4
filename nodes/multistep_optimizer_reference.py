from typing import Optional

from molecular_qm_dftb.nodes.dftb_calculator import dftb_calculator
from molecular_qm_models import QMInput, QMResult
from molecular_qm_psi4.nodes.multistep_optimizer import (
    PreOptimizerInput,
    _STEP_MAX_ITERATIONS,
    _append_step_row,
    _child_qm_result,
    _dftb_method_label,
    _dftb_preopt_input,
    _molecule_from_qm_result,
    _persist_dftb_input,
    _persist_qm_input,
    _persist_step_molecule,
    _qm_input_for_step,
    _setting_label,
)
from molecular_qm_psi4.nodes.pyscf_reference_calculator import pyscf_reference_calculator
from molecular_qm_psi4.util.qm_engine import QMEngine, timings_from_child_result
from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult
from simstack.models.simple_table import SimpleTable


@node
async def multistep_optimizer_reference(
    qm_input: QMInput, preopt: PreOptimizerInput, **kwargs
) -> SimstackResult:
    """Run an optional DFTB pre-optimization, then PySCF reference optimizations.

    Each DFT step uses the previous step's final geometry and calls
    ``pyscf_reference_calculator``. Charge, solvent, and other QMInput settings
    are copied from ``qm_input``. Each step overrides basis set, functional,
    SCF accuracy, optimization accuracy, and grid. SCF and geometry-optimization
    iteration limits are always 1000. Frequencies from ``qm_input`` run only on
    the last step. ``preopt.engine`` must be PySCF.

    Parameters:
        qm_input (QMInput): Molecule and shared QM settings used as the copy template.
        preopt (PreOptimizerInput): DFTB toggle, full DftbInput, ordered DFT steps, and engine.

    Called Nodes:
        dftb_calculator
        pyscf_reference_calculator

    SimstackResult:
        qm_result (QMResult): Result of the last successful step.
        step_table (SimpleTable): Per-step settings (including dispersion), energy, iterations, optimization wall/CPU time, frequency wall/CPU time, and totals.
    """
    node_runner = kwargs.get("node_runner")
    if node_runner is None:
        raise ValueError("node_runner is required")
    if qm_input is None:
        raise ValueError("qm_input is not set")
    if qm_input.molecule is None:
        raise ValueError("QMInput.molecule is not set")
    if preopt is None:
        raise ValueError("preopt is not set")
    if preopt.engine != QMEngine.PYSCF:
        raise ValueError(
            f"multistep_optimizer_reference uses PySCF, got engine {preopt.engine!r}"
        )
    if preopt.dftb_opt is None:
        raise ValueError("preopt.dftb_opt is not set")
    if preopt.steps is None:
        raise ValueError("preopt.steps is not set")
    if preopt.dftb_opt and preopt.dftb_input is None:
        raise ValueError("preopt.dftb_input is not set")
    steps = list(preopt.steps)
    if not preopt.dftb_opt and not steps:
        return node_runner.fail(
            "PreOptimizerInput has no steps and dftb_opt is False"
        )

    qm_input.optimization = True
    molecule = qm_input.molecule
    last_result: Optional[QMResult] = None
    step_table = SimpleTable(name="Multistep optimizer reference")
    step_table.add_column("step", "string")
    step_table.add_column("basis_set", "string")
    step_table.add_column("functional", "string")
    step_table.add_column("dispersion_correction", "string")
    step_table.add_column("scf_accuracy", "string")
    step_table.add_column("optimization_accuracy", "string")
    step_table.add_column("grid_type", "string")
    step_table.add_column("energy", "number")
    step_table.add_column("n_iterations", "number")
    step_table.add_column("wall_time_s", "number")
    step_table.add_column("cpu_time_s", "number")
    step_table.add_column("freq_wall_time_s", "number")
    step_table.add_column("freq_cpu_time_s", "number")
    tolerate_failure = bool(getattr(qm_input, "tolerate_failure", False))
    step_walls = []
    step_cpus = []
    step_iters = []
    step_freq_walls = []
    step_freq_cpus = []

    if preopt.dftb_opt:
        if dftb_calculator is None:
            return node_runner.fail(
                "DFTB pre-optimization is not available in this image; "
                "run it in molecular-qm-dftb"
            )
        opts = _dftb_preopt_input(qm_input, preopt.dftb_input)
        opts = await _persist_dftb_input(opts, node_runner)
        method = _dftb_method_label(opts)
        node_runner.info(
            f"Starting DFTB pre-optimization "
            f"(hamiltonian={opts.hamiltonian}, method={method}, "
            f"max_optimization_steps={opts.max_optimization_steps})"
        )
        try:
            calc_result = await dftb_calculator(molecule, opts, **kwargs)
        except Exception as exc:
            error = str(exc)
            qm_result = None
            calc_result = None
        else:
            qm_result, error = _child_qm_result(calc_result)
        if error:
            if tolerate_failure:
                node_runner.warning(f"DFTB pre-optimization failed: {error}")
            else:
                return node_runner.fail(f"DFTB pre-optimization failed: {error}")
        else:
            last_result = qm_result
            next_mol = _molecule_from_qm_result(qm_result, molecule, node_runner, "dftb")
            if next_mol is not molecule:
                molecule = await _persist_step_molecule(next_mol, node_runner, "dftb")
            wall_s, cpu_s, n_iterations, freq_wall_s, freq_cpu_s = timings_from_child_result(
                calc_result
            )
            if wall_s is not None:
                step_walls.append(wall_s)
            if cpu_s is not None:
                step_cpus.append(cpu_s)
            if n_iterations is not None:
                step_iters.append(n_iterations)
            if freq_wall_s is not None:
                step_freq_walls.append(freq_wall_s)
            if freq_cpu_s is not None:
                step_freq_cpus.append(freq_cpu_s)
            _append_step_row(
                step_table,
                "dftb",
                "",
                method,
                qm_result,
                node_runner,
                n_iterations=n_iterations,
                wall_time_s=wall_s,
                cpu_time_s=cpu_s,
                freq_wall_time_s=freq_wall_s,
                freq_cpu_time_s=freq_cpu_s,
            )
            node_runner.info("DFTB pre-optimization finished")

    for index, step in enumerate(steps, start=1):
        if step is None:
            raise ValueError(f"preopt step {index} is not set")
        if step.basis_set is None:
            raise ValueError(f"basis_set is not set for preopt step {index}")
        if step.functional is None:
            raise ValueError(f"functional is not set for preopt step {index}")
        step_name = f"pyscf-{index}"
        basis_name = step.basis_set.basis_set.value
        functional_name = step.functional.functional.value
        dispersion_name = _setting_label(getattr(step.functional, "dispersion_correction", None))
        run_frequencies = bool(qm_input.frequencies) and index == len(steps)
        node_runner.info(
            f"Starting {step_name} with pyscf_reference_calculator: "
            f"basis={basis_name}, functional={functional_name}, "
            f"dispersion_correction={dispersion_name}, "
            f"scf_accuracy={_setting_label(step.scf_accuracy)}, "
            f"optimization_accuracy={_setting_label(step.optimization_accuracy)}, "
            f"grid_type={_setting_label(step.grid_type)}, "
            f"frequencies={run_frequencies}, "
            f"max_optimization_iterations={_STEP_MAX_ITERATIONS}, "
            f"max_scf_iterations={_STEP_MAX_ITERATIONS}"
        )
        current_input = _qm_input_for_step(
            qm_input, step, molecule, frequencies=run_frequencies
        )
        current_input = await _persist_qm_input(current_input, node_runner)
        kwargs["custom_name"] = f"{basis_name}/{functional_name}"
        try:
            calc_result = await pyscf_reference_calculator(current_input, **kwargs)
        except Exception as exc:
            error = str(exc)
            qm_result = None
            calc_result = None
        else:
            qm_result, error = _child_qm_result(calc_result)
        if error:
            if tolerate_failure:
                node_runner.warning(f"{step_name} failed: {error}")
                break
            return node_runner.fail(f"{step_name} failed: {error}")
        last_result = qm_result
        next_mol = _molecule_from_qm_result(qm_result, molecule, node_runner, step_name)
        if next_mol is not molecule:
            molecule = await _persist_step_molecule(next_mol, node_runner, step_name)
        wall_s, cpu_s, n_iterations, freq_wall_s, freq_cpu_s = timings_from_child_result(
            calc_result
        )
        if wall_s is not None:
            step_walls.append(wall_s)
        if cpu_s is not None:
            step_cpus.append(cpu_s)
        if n_iterations is not None:
            step_iters.append(n_iterations)
        if freq_wall_s is not None:
            step_freq_walls.append(freq_wall_s)
        if freq_cpu_s is not None:
            step_freq_cpus.append(freq_cpu_s)
        _append_step_row(
            step_table,
            step_name,
            basis_name,
            functional_name,
            qm_result,
            node_runner,
            dispersion_correction=dispersion_name,
            scf_accuracy=_setting_label(step.scf_accuracy),
            optimization_accuracy=_setting_label(step.optimization_accuracy),
            grid_type=_setting_label(step.grid_type),
            n_iterations=n_iterations,
            wall_time_s=wall_s,
            cpu_time_s=cpu_s,
            freq_wall_time_s=freq_wall_s,
            freq_cpu_time_s=freq_cpu_s,
        )

    if last_result is None:
        return node_runner.fail("multistep_optimizer_reference produced no QMResult")

    _append_step_row(
        step_table,
        "total",
        "",
        "",
        None,
        node_runner,
        n_iterations=sum(step_iters) if step_iters else None,
        wall_time_s=sum(step_walls) if step_walls else None,
        cpu_time_s=sum(step_cpus) if step_cpus else None,
        freq_wall_time_s=sum(step_freq_walls) if step_freq_walls else None,
        freq_cpu_time_s=sum(step_freq_cpus) if step_freq_cpus else None,
    )
    node_runner.qm_result = last_result
    node_runner.step_table = step_table
    return node_runner.succeed()
