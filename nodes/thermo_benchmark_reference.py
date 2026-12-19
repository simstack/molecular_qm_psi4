from molecular_qm_models import Molecule, QMInput, QMResult
from molecular_qm_util import molecule_to_rdkit
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from molecular_qm_psi4.nodes.compare_conformers import (
    _final_structure_molecule,
    _imaginary_frequency_failure,
    _kcal_per_mol_from_hartree,
    _pair_difference,
    _thermo_component,
)
from molecular_qm_psi4.nodes.multistep_optimizer import (
    PreOptimizerInput,
    _child_qm_result,
    _persist_qm_input,
    _persist_step_molecule,
)
from molecular_qm_psi4.nodes.multistep_optimizer_reference import (
    multistep_optimizer_reference,
)
from molecular_qm_psi4.nodes.pyscf_reference_calculator import pyscf_reference_calculator
from molecular_qm_psi4.nodes.thermo_benchmark2 import ThermoBenchmark2MethodList
from molecular_qm_psi4.util.qm_engine import QMEngine
from simstack.core.context import context
from simstack.core.definitions import TaskStatus
from simstack.core.node import node
from simstack.core.simstack_result import SimstackResult
from simstack.models.simple_table import SimpleTable


_MAX_OPTIMIZATION_ITERATIONS = 300


@node
async def thermo_benchmark_reference(
    qm_input: QMInput,
    preopt: PreOptimizerInput,
    molecule: Molecule,
    methods: ThermoBenchmark2MethodList,
    **kwargs,
) -> SimstackResult:
    """Optimize both conformers, then compare them with ``pyscf_reference_calculator``.

    ``qm_input`` is the shared template (conformer 1, charge, solvent). The
    optimization protocol is ``preopt``, passed to ``multistep_optimizer_reference``.
    That optimizer calls ``pyscf_reference_calculator`` for each DFT step.
    ``preopt.engine`` must be PySCF. Each method then runs
    ``pyscf_reference_calculator`` on both optimized conformers with
    optimization and frequencies enabled. Deltas match ``compare_conformers``:
    energies are converted from Hartree to kcal/mol, and entropy stays in
    kcal/mol/K. ``methods`` is one list of basis-set and functional pairs.
    Each pair also carries SCF accuracy, DFT grid, and optimization accuracy.
    Geometry optimization uses 300 iterations. Dispersion stays on ``Functional``.

    Parameters:
        qm_input (QMInput): Conformer 1 and shared QM settings passed to
            ``multistep_optimizer_reference``.
        preopt (PreOptimizerInput): DFTB toggle, DFT steps, and engine.
            Engine must be PySCF.
        molecule (Molecule): Conformer 2.
        methods (ThermoBenchmark2MethodList): Ordered basis-set and functional
            pairs, each with SCF accuracy, DFT grid, and optimization accuracy.
            Dispersion is the functional's own dispersion correction.

    Called Nodes:
        multistep_optimizer_reference
        pyscf_reference_calculator

    SimstackResult:
        table (SimpleTable): One row per basis-set and functional pair with
            name, smiles, formula, engine, basis_set, functional,
            dispersion_correction, DDG, DDZ, DDH, G_minus_elec_1,
            G_minus_elec_2, DDG_minus_elec, DE_scf, DE_thermo, and DS.
    """
    node_runner = kwargs.get("node_runner")
    if node_runner is None:
        raise ValueError("node_runner is required")

    if qm_input is None:
        raise ValueError("qm_input is not set")
    if getattr(qm_input, "molecule", None) is None:
        raise ValueError("QMInput.molecule is not set")
    if molecule is None:
        raise ValueError("molecule is not set")
    if preopt is None:
        raise ValueError("preopt is not set")
    if preopt.engine != QMEngine.PYSCF:
        raise ValueError(
            f"thermo_benchmark_reference uses PySCF, got engine {preopt.engine!r}"
        )
    if methods is None or methods.elements is None:
        raise ValueError("methods is not set")
    if len(methods) == 0:
        raise ValueError("methods is empty")

    await context.initialize()

    for label, current in (
        ("QMInput.molecule", qm_input.molecule),
        ("molecule", molecule),
    ):
        changed = False
        smiles = current.smiles
        if smiles is None or (isinstance(smiles, str) and not smiles.strip()):
            current.smiles = current.make_smiles()
            changed = True
        if not isinstance(current.smiles, str) or not current.smiles.strip():
            raise ValueError(f"SMILES is empty for {label}")
        formula = current.formula
        if formula is None or (isinstance(formula, str) and not formula.strip()):
            if not current.atoms:
                raise ValueError(f"Cannot compute formula for empty {label}")
            computed = CalcMolFormula(molecule_to_rdkit(current))
            if not isinstance(computed, str) or not computed.strip():
                raise ValueError(f"formula is empty for {label}")
            current.formula = computed.strip()
            changed = True
        if not isinstance(current.formula, str) or not current.formula.strip():
            raise ValueError(f"formula is empty for {label}")
        if changed:
            await context.db.save(current)

    if kwargs.get("custom_name", None) is None:
        node_runner.custom_name = qm_input.molecule.formula

    source_names = []
    for label, current in (
        ("QMInput.molecule", qm_input.molecule),
        ("molecule", molecule),
    ):
        source_name = current.field_name
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError(f"{label} field_name is empty")
        source_name = source_name.strip()
        if source_name.casefold() != "molecule":
            source_names.append(source_name)
    if len(set(source_names)) > 1:
        raise ValueError(
            f"conformer field_name {qm_input.molecule.field_name!r} does not match "
            f"{molecule.field_name!r}"
        )
    if source_names:
        pair_name = source_names[0]
    else:
        pair_name = qm_input.molecule.formula
        if not isinstance(pair_name, str) or not pair_name.strip():
            raise ValueError("formula is empty for QMInput.molecule")
        pair_name = pair_name.strip()

    optimized = []
    for index, current in enumerate((qm_input.molecule, molecule), start=1):
        current_input = QMInput.from_model(qm_input)
        current_input.molecule = current
        current_input.optimization = True
        current_input.frequencies = False
        current_input.field_name = "QMInput"
        current_input = await _persist_qm_input(current_input, node_runner)
        kwargs["custom_name"] = f"opt-mol{index}"
        opt_result = await multistep_optimizer_reference(current_input, preopt, **kwargs)
        qm_result, error = _child_qm_result(opt_result)
        if error:
            return node_runner.fail(
                f"multistep_optimizer_reference failed for molecule {index}: {error}"
            )
        if not isinstance(qm_result, QMResult):
            return node_runner.fail(
                f"multistep_optimizer_reference returned no QMResult for molecule {index}"
            )
        structure = getattr(qm_result, "final_structure", None)
        atoms = getattr(structure, "atoms", None) if structure is not None else None
        if not atoms:
            return node_runner.fail(
                f"multistep_optimizer_reference returned no final_structure for molecule {index}"
            )
        optimized_molecule = Molecule.from_molecule(structure)
        optimized_molecule.field_name = pair_name
        optimized.append(
            await _persist_step_molecule(
                optimized_molecule,
                node_runner,
                f"opt-mol{index}",
            )
        )
    mol1, mol2 = optimized

    table = SimpleTable(name="Thermo Benchmark Reference")
    table.add_column("name", "string")
    table.add_column("smiles", "string")
    table.add_column("formula", "string")
    table.add_column("engine", "string")
    table.add_column("basis_set", "string")
    table.add_column("functional", "string")
    table.add_column("dispersion_correction", "string")
    table.add_column("DDG", "number")
    table.add_column("DDZ", "number")
    table.add_column("DDH", "number")
    table.add_column("G_minus_elec_1", "number")
    table.add_column("G_minus_elec_2", "number")
    table.add_column("DDG_minus_elec", "number")
    table.add_column("DE_scf", "number")
    table.add_column("DE_thermo", "number")
    table.add_column("DS", "number")

    for index, step in enumerate(methods, start=1):
        if step is None:
            raise ValueError(f"methods entry {index} is not set")
        if step.basis_set is None:
            raise ValueError(f"basis_set is not set for method {index}")
        if step.functional is None:
            raise ValueError(f"functional is not set for method {index}")
        if step.scf_accuracy is None:
            raise ValueError(f"scf_accuracy is not set for method {index}")
        if step.dft_grid is None:
            raise ValueError(f"dft_grid is not set for method {index}")
        if step.optimization_accuracy is None:
            raise ValueError(f"optimization_accuracy is not set for method {index}")
        dispersion = step.functional.dispersion_correction
        if dispersion is None or getattr(dispersion, "value", None) is None:
            raise ValueError(
                f"functional dispersion_correction is not set for method {index}"
            )
        basis_name = step.basis_set.basis_set.value
        functional_name = step.functional.functional.value
        dispersion_name = dispersion.value.value
        node_runner.info(
            f"pyscf_reference_calculator basis={basis_name} "
            f"functional={functional_name} dispersion_correction={dispersion_name} "
            f"scf_accuracy={step.scf_accuracy.value} dft_grid={step.dft_grid.value} "
            f"optimization_accuracy={step.optimization_accuracy.value} "
            f"max_optimization_iterations={_MAX_OPTIMIZATION_ITERATIONS}"
        )
        g_values = []
        zpe_values = []
        h_values = []
        g_minus_elec_values = []
        scf_values = []
        e_thermo_values = []
        s_values = []
        for mol_index, current in enumerate((mol1, mol2), start=1):
            current_input = QMInput.from_model(qm_input)
            current_input.molecule = current
            current_input.basis_set = step.basis_set
            current_input.functional = step.functional
            current_input.scf_accuracy = step.scf_accuracy
            current_input.grid_type = step.dft_grid
            current_input.optimization_accuracy = step.optimization_accuracy
            current_input.max_optimization_iterations = _MAX_OPTIMIZATION_ITERATIONS
            current_input.optimization = True
            current_input.frequencies = True
            current_input.field_name = "QMInput"
            current_input = await _persist_qm_input(current_input, node_runner)
            kwargs["custom_name"] = (
                f"ref-{basis_name}-{functional_name}-{dispersion_name}-mol{mol_index}"
            )
            calc_result = await pyscf_reference_calculator(current_input, **kwargs)
            status = getattr(calc_result, "status", None)
            if status is not None and status != TaskStatus.COMPLETED:
                error = getattr(calc_result, "error_message", None) or status
                return node_runner.fail(
                    f"pyscf_reference_calculator failed for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}, "
                    f"dispersion {dispersion_name}: {error}"
                )
            qm_result, error = _child_qm_result(calc_result)
            if error:
                return node_runner.fail(
                    f"pyscf_reference_calculator failed for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}, "
                    f"dispersion {dispersion_name}: {error}"
                )
            if not isinstance(qm_result, QMResult):
                return node_runner.fail(
                    f"pyscf_reference_calculator returned no QMResult for molecule "
                    f"{mol_index}, basis {basis_name}, functional {functional_name}, "
                    f"dispersion {dispersion_name}"
                )
            final_mol = _final_structure_molecule(qm_result, current)
            if final_mol is None:
                return node_runner.fail(
                    f"pyscf_reference_calculator returned no final_structure for "
                    f"molecule {mol_index}, basis {basis_name}, "
                    f"functional {functional_name}, dispersion {dispersion_name}"
                )
            await _persist_step_molecule(
                final_mol,
                node_runner,
                f"ref-mol{mol_index}",
            )
            freq_error = _imaginary_frequency_failure(calc_result, qm_result)
            if freq_error is not None:
                return node_runner.fail(
                    f"Molecule {mol_index}, basis {basis_name}, "
                    f"functional {functional_name}, dispersion {dispersion_name}: "
                    f"{freq_error}"
                )
            scf_energy = qm_result.final_energy
            if scf_energy is None:
                node_runner.warning(
                    f"SCF energy not found for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}"
                )
            else:
                node_runner.info(
                    f"Molecule {mol_index} SCF energy: {scf_energy}"
                )
            scf_values.append(scf_energy)

            g_tot = _thermo_component(calc_result, "G")
            if g_tot is None:
                return node_runner.fail(
                    f"Gibbs Free Energy calculation failed for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}, "
                    f"dispersion {dispersion_name}"
                )
            g_elec = _thermo_component(calc_result, "G", "elec")
            if g_elec is None:
                return node_runner.fail(
                    f"Electronic Gibbs free energy is missing for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}, "
                    f"dispersion {dispersion_name}"
                )
            h_tot = _thermo_component(calc_result, "H")
            if h_tot is None:
                return node_runner.fail(
                    f"Enthalpy calculation failed for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}, "
                    f"dispersion {dispersion_name}"
                )
            g_values.append(g_tot)
            h_values.append(h_tot)
            g_minus_elec_values.append(g_tot - g_elec)
            zpe_tot = _thermo_component(calc_result, "ZPE")
            if zpe_tot is None:
                node_runner.warning(
                    f"ZPE tot not found for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}"
                )
            zpe_values.append(zpe_tot)
            e_tot = _thermo_component(calc_result, "E")
            if e_tot is None:
                node_runner.warning(
                    f"E tot not found for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}"
                )
            e_thermo_values.append(e_tot)
            s_tot = _thermo_component(calc_result, "S")
            if s_tot is None:
                node_runner.warning(
                    f"S tot not found for molecule {mol_index}, "
                    f"basis {basis_name}, functional {functional_name}"
                )
            s_values.append(s_tot)

        table.add_row(
            {
                "name": pair_name,
                "smiles": mol1.smiles,
                "formula": mol1.formula,
                "engine": QMEngine.PYSCF.value,
                "basis_set": basis_name,
                "functional": functional_name,
                "dispersion_correction": dispersion_name,
                "DDG": _kcal_per_mol_from_hartree(_pair_difference(g_values)),
                "DDZ": _kcal_per_mol_from_hartree(_pair_difference(zpe_values)),
                "DDH": _kcal_per_mol_from_hartree(_pair_difference(h_values)),
                "G_minus_elec_1": _kcal_per_mol_from_hartree(g_minus_elec_values[0]),
                "G_minus_elec_2": _kcal_per_mol_from_hartree(g_minus_elec_values[1]),
                "DDG_minus_elec": _kcal_per_mol_from_hartree(
                    g_minus_elec_values[1] - g_minus_elec_values[0]
                ),
                "DE_scf": _kcal_per_mol_from_hartree(_pair_difference(scf_values)),
                "DE_thermo": _kcal_per_mol_from_hartree(
                    _pair_difference(e_thermo_values)
                ),
                "DS": _pair_difference(s_values),
            }
        )

    node_runner.table = table
    node_runner.info(
        f"Built thermo-benchmark-reference table with {len(table.row)} row(s)"
    )
    return node_runner.succeed()
