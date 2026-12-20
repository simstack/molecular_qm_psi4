# CHANGELOG

<!-- version list -->

## v0.48.0 (2026-12-20)

### Features

- Host thermo_benchmark_reference in the Psi4 package
  ([`831a89f`](https://github.com/simstack/molecular_qm_psi4/commit/831a89fe7381597b5e018bc09cdc088e4871d573))

Co-authored-by: Grok Build <cursoragent@cursor.com>


## v0.47.1 (2026-12-19)

### Bug Fixes

- Declare SimstackResult outputs for span segment nodes
  ([`7764be1`](https://github.com/simstack/molecular_qm_psi4/commit/7764be1b4aa7a4d174dc590e9cb4bdd65d211205))

Node table warned that pyscf_span_segment and pyscf_cphf_segment did not define their results.

Co-authored-by: Grok Build <cursoragent@cursor.com>


## v0.47.0 (2026-12-14)

### Features

- Run span benchmark method comparisons in parallel
  ([`5fb2f4d`](https://github.com/simstack/molecular_qm_psi4/commit/5fb2f4d3cc7479ee824cfb85d4fb3f935cf19058))

Method rows are independent, so the compare_span_conformers calls start together and finished rows
  stay on the table when one fails.

Co-authored-by: Grok Build <cursoragent@cursor.com>


## v0.46.0 (2026-11-28)

### Features

- Split density-fitted CPHF across atom-range VMs
  ([`1741fdd`](https://github.com/simstack/molecular_qm_psi4/commit/1741fddbd96499d62a4364d28497570af92edb41))

The parent writes per-atom h1ao after make_h1, then solves mo1 and mo_e1 on up to max_vm child VMs
  while XC and NLC run on the parent.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.45.0 (2026-11-26)

### Features

- Compare span conformers through pyscf_span_calculator
  ([`c484c9d`](https://github.com/simstack/molecular_qm_psi4/commit/c484c9df37f7fae6103c5b59218c9585b8149358))

The span benchmark calls that node directly so the span calculator is a registered child.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.44.0 (2026-11-26)

### Features

- Call pyscf_optimization directly from PySCF preoptimization
  ([`073fce6`](https://github.com/simstack/molecular_qm_psi4/commit/073fce66fb282b374e96b35cb1a0fafa663b9163))

Steps without frequencies skip the calculator wrapper and call pyscf_optimization.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.43.0 (2026-11-26)

### Features

- Run span VMs from prepared slices and add a span thermo benchmark
  ([`9317fb7`](https://github.com/simstack/molecular_qm_psi4/commit/9317fb74a87c120d112d35862ed8be6a44af9e9d))

Span children contract as soon as the Coulomb slices exist, and the thermo benchmark uses
  pyscf_span_calculator.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.42.0 (2026-11-25)

### Features

- Run Hessian spans and optimization as child nodes
  ([`afe3a8d`](https://github.com/simstack/molecular_qm_psi4/commit/afe3a8d004bf3fcc4135e2bf81181e7e266e9143))

The span calculator had no called nodes, so frequencies and geometry optimization stayed on the
  parent VM.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.41.0 (2026-11-25)

### Features

- Read the span Hessian wave width from config.toml
  ([`07e5a72`](https://github.com/simstack/molecular_qm_psi4/commit/07e5a72349acf1be7f49040dee42705ffc5b0575))

The number of concurrent aux-span VMs is pyscf_span_calculator.max_vm, and a missing or non-positive
  value raises.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.40.0 (2026-11-25)

### Features

- Evaluate the analytical Hessian one aux span at a time
  ([`5962f73`](https://github.com/simstack/molecular_qm_psi4/commit/5962f73dbb2052378da5370a8a5dc4ae796e3a07))

A full int3c2e_ip1 file does not fit on VM scratch, so pyscf_span_calculator streams one span,
  stores its partials, and deletes the span before the next one.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.39.0 (2026-11-24)

### Features

- Read raw int3c2e_ip1 once instead of recomputing it in every Hessian block
  ([`46272fa`](https://github.com/simstack/molecular_qm_psi4/commit/46272fafdb114de82505ec03bc7921570e5c6614))

Store the derivative in df_integrals.h5. Each partial VM solves its aux span from one read, and each
  atom VM contracts that file once. A stored file without the derivative is rewritten.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.38.1 (2026-11-24)

### Bug Fixes

- Keep the partial Hessian inside the VM and drop its files
  ([`c6118ff`](https://github.com/simstack/molecular_qm_psi4/commit/c6118ff334db276d5900e50821c37fcfa8c27dfa))

Stream the repeated ip1 solve so the first aux block fits in memory, fold the atom batch into
  pyscf_hessian_for_atoms_ext, and delete partial.npy and df_integrals.h5 after a successful
  assembly.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.38.0 (2026-11-23)

### Features

- Reuse stored DF integrals in the Hessian
  ([`2edeafd`](https://github.com/simstack/molecular_qm_psi4/commit/2edeafdbc718ac7b5bf4d9f87ecaf5cf7b7880b1))

The orchestrator writes the full-range int2c2e and int3c2e once, and the atom, partial, and assembly
  tasks read that file instead of recomputing it for every aux block.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.37.0 (2026-11-23)

### Features

- Store DF integrals on the shared simstack work directory
  ([`80092da`](https://github.com/simstack/molecular_qm_psi4/commit/80092daa7b19e452e7a9851c6e5ec40dcf40daa0))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.6 (2026-11-21)

### Bug Fixes

- Separate the supermolecule charge and explain multiplicity mismatches
  ([`0b23325`](https://github.com/simstack/molecular_qm_psi4/commit/0b2332565139ff0c511318f209816c50a7088df4))

Psi4 treats a charge line with no atoms as the whole molecule only when it is its own block. Report
  every fragment whose electron count cannot have the given multiplicity.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.5 (2026-11-21)

### Bug Fixes

- Allow several bond paths between the intramolecular fragment atoms
  ([`3e366b9`](https://github.com/simstack/molecular_qm_psi4/commit/3e366b9ce2378b7aea2c9dd717edd2a04d416861))

A ring stays one linker when the two selected atoms cut the bond graph into three disjoint sets.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.4 (2026-11-21)

### Bug Fixes

- Solve the Hessian ip1 integral one aux chunk at a time
  ([`20b7824`](https://github.com/simstack/molecular_qm_psi4/commit/20b78243bcb56b644a71cf0dbfefa01e51f44f32))

The full-aux atom tensor was killed on a 32 GB VM during the first partial block. Only the aux
  window is kept.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.3 (2026-11-20)

### Bug Fixes

- Derive the intramolecular linker from two atom selections
  ([`c9a97ac`](https://github.com/simstack/molecular_qm_psi4/commit/c9a97acae454222af076810c8a9c16dd02f5f6b2))

Two selected atoms stay in fragments A and B, and the unique bridge between them is the linker.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.2 (2026-11-20)

### Bug Fixes

- Remove an existing wavefunction file before downloading it
  ([`d5918d0`](https://github.com/simstack/molecular_qm_psi4/commit/d5918d0712f00f393310a1122186c4a9710ca46a))

FileStack.get refuses to overwrite result.wfn.npy when a previous run left it in the work directory.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.1 (2026-11-19)

### Bug Fixes

- Match a PySCF wavefunction by bonds and atom indices
  ([`a7df9e6`](https://github.com/simstack/molecular_qm_psi4/commit/a7df9e68557027ed80c239372c6b20195b418258))

A stored geometry can differ by a fraction of a milliångström. Fragments use that geometry and the
  molecule's atom selections.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.36.0 (2026-11-19)

### Features

- Derive the intramolecular fragments from three atom selections
  ([`6b26203`](https://github.com/simstack/molecular_qm_psi4/commit/6b2620388496b1cc9511dbc2881216621eb7d551))

The molecule supplies the two fragment atoms and the linker atom. The saved PySCF file stays a
  separate input.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.35.0 (2026-11-19)

### Features

- Analyze an intramolecular contact with I-SAPT0 and NCI images
  ([`a95f037`](https://github.com/simstack/molecular_qm_psi4/commit/a95f037c7d974a6f2d99fccc63668ce8282a9fc2))

Reuse the saved PySCF geometry for Psi4 and the saved orbitals for the density picture.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.34.3 (2026-11-18)

### Bug Fixes

- Solve DF Hessian ip1 per AO shell so the partial fits in 32 GB
  ([`9643a52`](https://github.com/simstack/molecular_qm_psi4/commit/9643a5284450fed3da10b818bd939e94737223a0))

The full-atom int3c2e_ip1 and its metric-solve copies sit beside rhok0 and are killed by the cgroup
  even when the aux block fits.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.34.2 (2026-11-16)

### Bug Fixes

- Keep stored Hessian aux blocks from an older block size
  ([`ade3616`](https://github.com/simstack/molecular_qm_psi4/commit/ade361606498c82a9d003459c0d83011fb5a7261))

A rerun raised when shells 633:670 overlapped the narrower 633:661 block. Finished ranges stay, and
  only the gap is computed.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.34.1 (2026-11-15)

### Bug Fixes

- Size the Hessian CPHF aux block from reserved memory
  ([`c3eb5f6`](https://github.com/simstack/molecular_qm_psi4/commit/c3eb5f659baa8eaf8a328d35c96c6f7efe9e30a7))

Co-authored-by: Cursor <cursoragent@cursor.com>

- Size the Hessian partial aux block from the int3c2e_ipip2 peak
  ([`76304d7`](https://github.com/simstack/molecular_qm_psi4/commit/76304d748423355fcdf9e42c9f5e74085373c903))

The earlier ipip1 estimate left a 77-function block that was killed on a 32 GB VM while the
  9-component integral and int3c_ip2 were still live.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.34.0 (2026-11-10)

### Bug Fixes

- Take the PySCF recovery deadline from its assignment rule
  ([`649cc3f`](https://github.com/simstack/molecular_qm_psi4/commit/649cc3f769c2e2c38676dd2b5f706275c1d15393))

The recovery VM was keeping the timed-out job's Slurm time instead of the time on the coordinator's
  pyscf_reference_calculator rule.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features

- Use the QMInput auxiliary basis in PySCF reference DFT
  ([`2da4fe0`](https://github.com/simstack/molecular_qm_psi4/commit/2da4fe08db4fce55b870d61580bff3af697e934a))

Map labels such as def2/J and def2/JK onto PySCF fitting bases and fail when the requested basis
  cannot be loaded.


## v0.33.1 (2026-11-08)

### Bug Fixes

- Retry conformer calculations once on a finer DFT grid
  ([`ec0703d`](https://github.com/simstack/molecular_qm_psi4/commit/ec0703da5bc01d3811c9a24c49d8f9569135377c))

Negative frequencies and a failed first grid are logged, then the last geometry is reoptimized. A
  second failure still fails the node.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.33.0 (2026-11-07)

### Features

- Store the nuclear gradient and AO density in the reference wavefunction
  ([`4f687f1`](https://github.com/simstack/molecular_qm_psi4/commit/4f687f19c615caa3740d2127b64440a8276ef995))

Fixed-geometry gradient calculations need the density matrix, overlap, and basis record in the
  payload so a later step can reuse the wavefunction.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.32.6 (2026-11-06)

### Bug Fixes

- Print the Slurm time when a job will exceed it
  ([`7af1de1`](https://github.com/simstack/molecular_qm_psi4/commit/7af1de1a99bc663a59fc717b37bd57445c956baa))

The heartbeat reported only how far past the allocation a block would finish. Include the Slurm
  limit so the log shows the time that was exceeded.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.32.4 (2026-11-05)

### Bug Fixes

- Do not connect to Mongo when importing the probe script
  ([`dddb48c`](https://github.com/simstack/molecular_qm_psi4/commit/dddb48c7ceefc1cba1034db6f035cf1a7596d2a4))

Table builds import every package module, and the probe opened a client at import time.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.32.3 (2026-11-05)

### Bug Fixes

- Install the Apptainer deb that matches the runner libfuse3
  ([`fe27909`](https://github.com/simstack/molecular_qm_psi4/commit/fe279094faa7c774697b18e7c92678048304fc17))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.32.2 (2026-11-05)

### Bug Fixes

- Record TDDFT excited states on the PySCF result
  ([`80d7c73`](https://github.com/simstack/molecular_qm_psi4/commit/80d7c73bcffc14c1e8edacd95157aa40ab2f59a3))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.32.1 (2026-11-05)

### Bug Fixes

- Calibrate analytical Hessian times from finished SaaS jobs
  ([`4f67cc9`](https://github.com/simstack/molecular_qm_psi4/commit/4f67cc98cda0a1a3f690d7af20d678f51d4a86bc))

Replace the unfinished wB97X-V reference scale with p90 atom-batch rates by basis, a 3x wB97X-V
  factor, and QMInput-keyed hessian_task_id storage.


## v0.32.0 (2026-10-29)

### Features

- Evaluate NMR on a solvent-polarized density
  ([`7815fcd`](https://github.com/simstack/molecular_qm_psi4/commit/7815fcd306b20aa12f3d20a001867d8e4690bb55))

Optimize the sample and the TMS reference when optimization is set, then drop the solvent model
  before the GIAO response.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.31.1 (2026-10-29)

### Bug Fixes

- Start PySCF recovery on a new cloud VM
  ([`467e50a`](https://github.com/simstack/molecular_qm_psi4/commit/467e50a0c535975d11f3c09d98badebd72ccef8a))

The recovery child stayed on the VM already running, so its slurm time was not the deadline that
  fired.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.31.0 (2026-10-28)

### Bug Fixes

- Continue PySCF recovery when a snapshot has no orbitals
  ([`9b9e992`](https://github.com/simstack/molecular_qm_psi4/commit/9b9e9926b6140a50959c55a2860bb4db87739ac2))

Use the saved geometry for a fresh SCF when mo_coeff, mo_occ, and mo_energy were never stored.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features

- Recover timed-out PySCF jobs in parallel
  ([`1f1574e`](https://github.com/simstack/molecular_qm_psi4/commit/1f1574ebe923c46a8e399a7a5df2e5a189420e18))

Start every matching reference calculation at once and copy each result back as that child finishes.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.30.0 (2026-10-27)

### Features

- Enhance process heartbeat for parent death detection and task orphaning
  ([`7f132a7`](https://github.com/simstack/molecular_qm_psi4/commit/7f132a7a6a9b711e1c1f531046195cbada9ebd9a))

Add parent death notice support to improve task handling in Dockerized environments. Introduce
  `_arm_parent_death_notice` for Linux-based parent monitoring, `_fail_orphaned_task` for marking
  orphaned tasks as failed, and update logging and MongoDB functionality for improved error
  reporting.

- Recover timed-out PySCF jobs from the last snapshot
  ([`470b517`](https://github.com/simstack/molecular_qm_psi4/commit/470b517924db6ad263cc42af49d0a6b9882126c6))

Restart matching timeout nodes with pyscf_reference_calculator and copy the child result back onto
  the original registry entry.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.29.1 (2026-10-26)

### Bug Fixes

- Check Hessian stationarity before launching children
  ([`cf3d0f9`](https://github.com/simstack/molecular_qm_psi4/commit/cf3d0f9e7dc3c50f129ae779d54eb5e8c3a08963))

Reject a nonstationary geometry in pyscf_hessian_init, and allow twice the optimizer gradient limits
  so a tighter SCF does not fail a converged optimization.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.29.0 (2026-10-25)

### Features

- Add container-only density nodes and descriptors
  ([`48f5435`](https://github.com/simstack/molecular_qm_psi4/commit/48f543517a30cb199bb9101d1d4d60b0956d7b14))

Introduce PySCF-based utilities for container-exclusive density artifact generation and analytic
  nuclear response descriptors. Includes file-backed artifact handling, density fitting, CPKS-based
  response calculations, and Hessian archive generation. Comprehensive testing added for density
  fitting.


## v0.28.0 (2026-10-25)

### Bug Fixes

- Skip the PySCF memory budget when optimization runs in child nodes
  ([`5b51fde`](https://github.com/simstack/molecular_qm_psi4/commit/5b51fde8c005ab9f52390de09da500f8495bc5a2))

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features

- Pre-optimize both thermo_benchmark2 conformers at the same time
  ([`3de94d5`](https://github.com/simstack/molecular_qm_psi4/commit/3de94d5070921f461fb784888c19cbfea2e0c782))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.27.0 (2026-10-25)

### Features

- Add PySCF density and density response nodes
  ([`accd2fa`](https://github.com/simstack/molecular_qm_psi4/commit/accd2fa13f033846a69d87cf2369bff2ec0c343b))

Introduce container-only nodes for computing fixed-geometry density artifacts and relaxed analytic
  density responses using PySCF. Includes file-backed artifact storage for wavefunction data,
  gradients, and response coefficients.


## v0.26.0 (2026-10-25)

### Features

- Compute NMR chemical shifts with PySCF GIAO
  ([`6a4c541`](https://github.com/simstack/molecular_qm_psi4/commit/6a4c5411694876097342f8b7003fe86b4f903b9e))

Chemical shifts are the reference shielding minus the sample shielding, at a shared HF or DFT level.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.25.0 (2026-10-25)


## v0.24.0 (2026-10-24)


## v0.23.0 (2026-10-24)

### Features

- Accept compare_conformers_reference in temperature analysis
  ([`bd45408`](https://github.com/simstack/molecular_qm_psi4/commit/bd45408f88d67b6a5ca0dfde32af16a83456c904))

Temperature analysis can recompute thermochemistry from a compare_conformers_reference parent the
  same way it does for thermo_benchmark_reference.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Refactoring

- Generalize reference job processing for multiple benchmarks
  ([`a2b9f28`](https://github.com/simstack/molecular_qm_psi4/commit/a2b9f283bd26c5e04f9927f6dfab673a33ec67d1))

Standardized handling of `thermo_benchmark_reference` and `thermo_reference_benchmark2` jobs by
  introducing `_THERMO_REFERENCE_JOBS` and `_THERMO_REFERENCE_LABEL`. Updated logs, queries, and
  error messages for clarity and extensibility.


## v0.22.0 (2026-10-21)

### Features

- Add picklable xTB worker for molecule energy/gradient calculation and optimization
  ([`328f88c`](https://github.com/simstack/molecular_qm_psi4/commit/328f88c7c15d8f9b23f39fdd95ee84735449defb))

Introduce `xtb_worker` module enabling energy and gradient computation with optional geometry
  optimization using isolated processes. Configurable thread limits ensure compatibility with native
  libraries.


## v0.21.0 (2026-10-21)

### Features

- Add parallelized xTB batch execution and optimization
  ([`6b2a136`](https://github.com/simstack/molecular_qm_psi4/commit/6b2a136b39bf76e3adf6e24bfd33feb34e7531d7))

Introduce parallelized xTB batch processing methods using reusable process pools with Slurm task
  allocation support. Includes energy and gradient computation, as well as optional geometry
  optimization, to improve scalability and robustness for molecule collections.


## v0.20.0 (2026-10-19)

### Features

- Preoptimize both reference conformers at the same time
  ([`3e52859`](https://github.com/simstack/molecular_qm_psi4/commit/3e52859a738f76b411624e222f9c72eb687875f9))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.19.0 (2026-10-19)

### Features

- Run reference benchmark methods in parallel and keep finished rows
  ([`7ec891d`](https://github.com/simstack/molecular_qm_psi4/commit/7ec891dc3fdbf4953c0aabc205e1b2761ede96d7))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.18.0 (2026-10-19)

### Features

- Preoptimize thermo reference benchmarks with the PySCF multistep optimizer
  ([`586d434`](https://github.com/simstack/molecular_qm_psi4/commit/586d434ae2598aee35e8222bb733bc82048bf38a))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.17.0 (2026-10-19)

### Bug Fixes

- Scan every project for completed thermo benchmark jobs
  ([`f8a58b7`](https://github.com/simstack/molecular_qm_psi4/commit/f8a58b71e34843b5f19f52f28994ee215f93b935))

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features

- Run reference thermochemistry for both conformers in parallel
  ([`ad1bebe`](https://github.com/simstack/molecular_qm_psi4/commit/ad1bebed0371ecda9c8bc4865dd8505054575c9c))

Group each basis set and functional into compare_conformers_reference so both optimizations and both
  thermochemistry calculations run together and the step fails if either molecule fails.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.16.1 (2026-10-18)

### Bug Fixes

- Pair renamed reference calculators by creation time
  ([`c990d6b`](https://github.com/simstack/molecular_qm_psi4/commit/c990d6bf577e4bcd077dd61bd67af07f1efe9bd1))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.16.0 (2026-10-18)

### Features

- Evaluate thermo_benchmark_reference pairs in temperature analysis
  ([`5ab71d0`](https://github.com/simstack/molecular_qm_psi4/commit/5ab71d0827eb931b494973a6a97bf1204eae6be8))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.15.2 (2026-10-18)

### Bug Fixes

- Use the job custom name for the ddg_reference name column
  ([`68e8bda`](https://github.com/simstack/molecular_qm_psi4/commit/68e8bdac7008be907708d87da536cd3fe6c17c31))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.15.1 (2026-10-17)

### Bug Fixes

- Accept BSON project ids in ddg_reference
  ([`c84608c`](https://github.com/simstack/molecular_qm_psi4/commit/c84608ca8a4894d2e1d7f691c2a72f062da67cd6))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.15.0 (2026-10-17)

### Features

- Aggregate completed thermo benchmark jobs into ddg_reference
  ([`9875d4a`](https://github.com/simstack/molecular_qm_psi4/commit/9875d4ae667d255758e4d34c7cfe0d398dd52a36))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.8 (2026-10-13)

### Bug Fixes

- Judge Hessian stationarity with the geomeTRIC gradient
  ([`9e89e30`](https://github.com/simstack/molecular_qm_psi4/commit/9e89e301f0dff2b1d1ce753676df0628490c66f8))

A looser SCF tolerance was leaving a density error above VeryTight on a geometry geomeTRIC had
  already accepted.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.7 (2026-10-12)

### Bug Fixes

- Stabilize the split Hessian aux-metric inverse across BLAS threads
  ([`597639b`](https://github.com/simstack/molecular_qm_psi4/commit/597639b0949f4d6d5be89d12c4bc822f64e09924))

A threaded float64 pseudoinverse of the ill-conditioned aux metric moved the Coulomb response by
  tenths of a Hartree/Bohr^2 and produced a spurious imaginary frequency.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.6 (2026-10-12)

### Bug Fixes

- Ignore OpenBabel format lines that lack a description separator
  ([`0d8fbbe`](https://github.com/simstack/molecular_qm_psi4/commit/0d8fbbee741d6efceb6d8004d6b7694dbe1c900a))

pybel unpacks every format description on import, so a plugin line without ' -- ' raises ValueError
  and blocks the image.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.5 (2026-10-11)

### Bug Fixes

- Reoptimize saddles the BFGS Hessian reports as minima
  ([`db86c3b`](https://github.com/simstack/molecular_qm_psi4/commit/db86c3b932dbc90b21e091fc6e9649a71eaac837))

BFGS keeps the optimizer Hessian positive definite, so a converged geometry can still have large
  imaginary modes. Follow those modes and refuse thermochemistry until the payload geometry is
  stationary.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.4 (2026-10-11)

### Bug Fixes

- Contract Hessian partials with GEMM instead of full-tensor einsum
  ([`24a56a3`](https://github.com/simstack/molecular_qm_psi4/commit/24a56a354f12cb5814447fd76817eb3d936e130c))

The vk2buf einsum kept a multi-index intermediate large enough to SIGKILL the worker.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.3 (2026-10-11)

### Bug Fixes

- Keep one Hartree offset on the optimizer energy chart
  ([`58d0065`](https://github.com/simstack/molecular_qm_psi4/commit/58d00654c6e96c27bb645f8c848221c5dd2411f4))

Per-point truncation jumps by 1000 mHa when the integer before the decimal changes.

Co-authored-by: Cursor <cursoragent@cursor.com>

- Keep the Hessian TaskGroup child error in the failure text
  ([`96e7b23`](https://github.com/simstack/molecular_qm_psi4/commit/96e7b238839c93a77ab02be8b45db5a0d3ff6762))

str(ExceptionGroup) drops the child, so a failed aux partial was stored as an empty TaskGroup
  summary.

Co-authored-by: Cursor <cursoragent@cursor.com>

- Log each large Hessian partial buffer before and after allocation
  ([`e6006d7`](https://github.com/simstack/molecular_qm_psi4/commit/e6006d70fc055b66293757df1b82700c90eeb294))

A killed aux partial kept no traceback, so the last allocating line is the buffer that did not
  return.

Co-authored-by: Cursor <cursoragent@cursor.com>

- Plot optimizer energy as fractional milliHartree and criteria as log10
  ([`0ea80a9`](https://github.com/simstack/molecular_qm_psi4/commit/0ea80a949b4b8840ce77996db60bd9928e95a015))

The integer Hartree hides the energy change, and log-axis ticks for the small grms-scale values all
  render as zero.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.2 (2026-10-11)

### Bug Fixes

- Accept default conformer names in thermo_benchmark2
  ([`18ea70e`](https://github.com/simstack/molecular_qm_psi4/commit/18ea70ed49d53e8bc304f25b4f9e05179eccee90))

Molecule and molecule are unset labels, so use the formula instead of failing after optimization.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.1 (2026-10-11)

### Bug Fixes

- Derive a blank thermo formula from the structure
  ([`67d4d7e`](https://github.com/simstack/molecular_qm_psi4/commit/67d4d7e6f750832bafad4a20a46422837a2765f7))

Use the Hill formula from molecular_qm_util instead of a PubChem IUPAC name.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Testing

- Cover parallel molecule pair optimizations
  ([`68e123c`](https://github.com/simstack/molecular_qm_psi4/commit/68e123cc1aa5b4595e517083301fcd01e7860412))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.14.0 (2026-10-11)

### Features

- Write successful pair optimizations into a selected dataset section
  ([`f759aec`](https://github.com/simstack/molecular_qm_psi4/commit/f759aec5a404e34284e298e6f730ba1275ab6c55))

Run the multistep optimizer on each selected row of two molecules and store only the pairs that
  succeed.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.13.1 (2026-10-10)

### Bug Fixes

- Compute a blank molecule formula in thermo_benchmark2
  ([`052895d`](https://github.com/simstack/molecular_qm_psi4/commit/052895df332b973c49fee5aa191f5be8817a8858))

A stored empty formula was rejected instead of being generated from the structure.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Testing

- Cover thermo_benchmark2 and thermo_benchmark_dataset contracts
  ([`a1c71b1`](https://github.com/simstack/molecular_qm_psi4/commit/a1c71b13af2eaee22110577be43fe9a59a550264))

Check the node signatures, documented SimstackResult outputs, method-step fields, and dataset row
  labels.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.13.0 (2026-10-10)

### Features

- Run PySCF thermochemistry benchmarks from dataset selections
  ([`a68d9dc`](https://github.com/simstack/molecular_qm_psi4/commit/a68d9dcbbf9207eadef7d80cde938222a519539c))

Add thermo_benchmark2, which optimizes both conformers before comparing method rows, and a dataset
  node that submits it for each selected molecule, protocol, and target.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.12.3 (2026-10-10)

### Bug Fixes

- Add fallback namefix handling: and add de `-fallbackduplicate_name thermo` rows and
  ([`b7be69e`](https://github.com/simstack/molecular_qm_psi4/commit/b7be69e9fb56d4424b4cc0e9de8703c45b52c8c7))

enhanceAdd table ` logicfallback for_name conform`er field comparisons and

logicIntroduce for ` assigningfallback molecule_name names` when support missing for or conform
  invalider. processing Ensure and thermo ensure_results molecule table names de are-
  properlyduplicates handled incoming throughout rows. and Enhance combines table with generation
  existing by data dropping efficiently duplicate. rows and updating the thermo results table within
  the database.

- Release dirty Hessian coefficient pages after each atom
  ([`b4ae51e`](https://github.com/simstack/molecular_qm_psi4/commit/b4ae51e24b0ca24fea8b2e878a04627141b1e763))

DONTNEED does not drop dirty HDF5 pages, so the whole-molecule coefficient file stayed in the cgroup
  and SIGKILLed the 32 GB atom batch before the aux block.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.12.2 (2026-10-10)

### Bug Fixes

- Declare the partial Hessian contribution as a SimstackResult output
  ([`ba82276`](https://github.com/simstack/molecular_qm_psi4/commit/ba82276a52c7f00c3b5a42d5185afbd3fed5330e))

The node table parser skipped the prose docstring and warned that pyscf_hessian_partial_ext defined
  no outputs.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.12.1 (2026-10-10)

### Bug Fixes

- Drop Hessian HDF5 page cache before the make_h1 aux block
  ([`f53da3f`](https://github.com/simstack/molecular_qm_psi4/commit/f53da3fd851c3059ba1ce883c64f01f8523cf296))

The cgroup counts that cache, lib.current_memory does not, and the 480-function block was SIGKILLed
  on top of it.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.12.0 (2026-10-10)


## v0.11.0 (2026-10-10)

### Features

- Add a stock PySCF reference calculator for frequency checks
  ([`79004ab`](https://github.com/simstack/molecular_qm_psi4/commit/79004ab7443cc01a4e947258b5701bf16ab9a2a7))

Run SCF, Hessian.kernel, and harmonic analysis in one process so water frequencies can be compared
  with the orchestrated calculator.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.18 (2026-10-10)


## v0.10.17 (2026-10-09)

### Bug Fixes

- Fail unconverged PySCF optimizations and export Molden modes
  ([`b24f16e`](https://github.com/simstack/molecular_qm_psi4/commit/b24f16e6dd37fde58e4996a11568c88048ee9a92))

Geometry optimization now stops when the iteration limit is reached without convergence. Frequency
  results include a vibrations.molden file for Molden and Avogadro.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.16 (2026-10-09)

### Bug Fixes

- Show live optimization criteria and plot each cutoff
  ([`1621e8d`](https://github.com/simstack/molecular_qm_psi4/commit/1621e8d028429e6d46245242cc9fbff60bd28daa))

Iteration lines report the current values, with a star when a cutoff is met, and the heartbeat
  repeats every five minutes. Each criterion is saved as a chart with its threshold drawn as a flat
  line.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.15 (2026-10-09)

### Bug Fixes

- Fail unknown PySCF optimization accuracy instead of using Medium
  ([`fbd1343`](https://github.com/simstack/molecular_qm_psi4/commit/fbd134355927db296919f0a3aa3b75ad58c84a85))

Print the five geomeTRIC cutoffs, plus the last RMS and max gradient, on the optimization heartbeat.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.14 (2026-10-09)

### Bug Fixes

- Add imaginary frequency validation and error reporting
  ([`145f343`](https://github.com/simstack/molecular_qm_psi4/commit/145f34351bd0a9efc508ebe99ce9ce2a16299d50))

Introduce `_imaginary_frequency_failure` to identify negative vibrational frequencies below a
  defined threshold. Validate vibrational data across multiple workflows and handle errors with
  specific failure messages. Add corresponding unit tests for edge cases and exception handling.


## v0.10.13 (2026-10-09)

### Bug Fixes

- Keep the Hessian waiter off the large mean-field allocation
  ([`777e308`](https://github.com/simstack/molecular_qm_psi4/commit/777e3088b70dce026fceb9850e4938c1afb02162))

Split planning and assembly into short tasks so the process that waits on cloud children does not
  hold the mean field.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.12 (2026-10-08)

### Bug Fixes

- Record the make_h1 peak for Hessian atom batches
  ([`c8ba5e5`](https://github.com/simstack/molecular_qm_psi4/commit/c8ba5e51120a4ebf7d049b990ef22130378a735d))

A 32 GB atom VM is SIGKILLed while make_h1 holds the XC derivative, the all-atom Coulomb buffer, and
  a 480-function int3c2e_ip1 block. The partial-Hessian estimate shrinks that block and understates
  the memory the batch needs.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.11 (2026-10-08)

### Bug Fixes

- Give large Hessians a fixed memory reserve and record what they need
  ([`f7d0910`](https://github.com/simstack/molecular_qm_psi4/commit/f7d09109b20604b89e13b18cc259b8c452a8f487))

A 15 percent cut of a 125 GB allocation rejected a density-fitted Hessian that fits after a fixed OS
  and Docker reserve. Store atom count, basis, functional, the PySCF budget, and the estimated peak
  for the parent and each child.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.10 (2026-10-08)

### Bug Fixes

- Bound the Hessian make_h1 aux block so a 32 GB container is not SIGKILLed
  ([`6ad64fc`](https://github.com/simstack/molecular_qm_psi4/commit/6ad64fc4fe11ab131491363eb1c850bd1023e088))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.9 (2026-10-07)

### Bug Fixes

- Stop test scripts from importing psi4_calculator
  ([`7721534`](https://github.com/simstack/molecular_qm_psi4/commit/77215344bb33c37a3dad10dfae7ba423172aa44a))

create_model_table loads every testing module, and the package no longer exports that name.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.8 (2026-10-07)

### Bug Fixes

- Size the JK aux block after the Coulomb vectors are resident
  ([`b2654dc`](https://github.com/simstack/molecular_qm_psi4/commit/b2654dc12f5a3bd908a896d2fb7107bae7b72da3))

Re-measuring memory inside the contraction rejected a shell window that was one function over the
  new limit.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.7 (2026-10-06)

### Bug Fixes

- Pin PySCF BLAS to one thread and OpenMP to the Slurm CPU count
  ([`0da8654`](https://github.com/simstack/molecular_qm_psi4/commit/0da8654fcef7f5124e4c6277af8c077708d754a0))

Importing the package no longer loads Psi4, so the BLAS pool is sized before NumPy and does not nest
  inside the OpenMP team.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.6 (2026-10-05)

### Bug Fixes

- Clear the range-separated density-fitting cache before CPHF
  ([`e737d33`](https://github.com/simstack/molecular_qm_psi4/commit/e737d3301f3c69a719f9cc0a7aeceea763aaf2eb))

make_h1 leaves a stale omega on the cached auxmol, and the next exchange build asserts. Drop that
  cache after the AO derivatives.

Co-authored-by: Cursor <cursoragent@cursor.com>

- Log Hessian assembly while atom results are loaded
  ([`2d0f676`](https://github.com/simstack/molecular_qm_psi4/commit/2d0f67635f16dd26275335fb271be0121e36866e))

The parent task was silent after the atom batches finished, so a database download looked idle.
  Report each load, the Coulomb contraction, and the final assembly.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.5 (2026-10-05)

### Bug Fixes

- Drop the range-separated DF cache before Hessian CPHF
  ([`390d968`](https://github.com/simstack/molecular_qm_psi4/commit/390d968b64c93852b97bf1b70017d0384a036bd2))

make_h1 leaves a cached auxiliary molecule at omega 0, so the following get_k asserts. Clear that
  cache before solve_mo1.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.4 (2026-10-05)

### Bug Fixes

- Stop calling BLAS thread setters through ctypes
  ([`c117f09`](https://github.com/simstack/molecular_qm_psi4/commit/c117f0926765a36669c55859c166b2bef510c7b4))

mkl_set_num_threads and openblas_set_num_threads segfault the Psi4 process (exit 139). Set the
  OpenMP environment and use PySCF lib.num_threads.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.3 (2026-10-05)

### Bug Fixes

- Stop PySCF set_resources from loading a second BLAS
  ([`d754c50`](https://github.com/simstack/molecular_qm_psi4/commit/d754c50f0c2b3df2428cb2579f182e489368ddff))

Opening libmkl_rt.so or libopenblas.so segfaults the Psi4 process (exit 139). Call thread setters
  only if they are already linked.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.2 (2026-10-05)

### Bug Fixes

- Use the full Slurm task count for PySCF Hessian threads
  ([`f27cc1e`](https://github.com/simstack/molecular_qm_psi4/commit/f27cc1e54f4a84e20c669d323da4d145835a0fc3))

A default tasks of 1 hid tasks_per_node, so Hessian nodes ran on one thread. Apply that count before
  the molecule is built and to the BLAS pools.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.1 (2026-10-04)

### Bug Fixes

- Finish the DF Hessian partial without a missing auxmol or rc=137
  ([`6e9f0c7`](https://github.com/simstack/molecular_qm_psi4/commit/6e9f0c72d677dbbfa6434f9c75183d291d475722))

Attach the aux molecule density_fit() leaves unset, copy only the aux window so slices do not retain
  the full tensor, and run ProcessHeartbeat as a context manager.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.10.0 (2026-10-03)

### Features

- Introduce `pyscf_hessian_partial` utility for density-fitted RKS partial Hessians
  ([`34c00b1`](https://github.com/simstack/molecular_qm_psi4/commit/34c00b1f002477246c8bd62595f0c587b97e344d))

- Implements functions for aux-shell grouping, memory handling, and Hessian computation. - Supports
  hybrid and range-separated functionals for accurate calculations. - Enhances auxiliary response
  handling and integration consistency checking.

- Split the DF partial Hessian into memory-sized cloud chunks.
  ([`8a7f75f`](https://github.com/simstack/molecular_qm_psi4/commit/8a7f75f98fd8dd45521d7da1f78753976e2b293d))

Aux, XC, and NLC work leaves the parent, which only sums the stored pieces with the CPHF response.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.9.1 (2026-10-02)

### Bug Fixes

- Check DF Hessian memory on the Hessian node, not the cloud calculator.
  ([`4baf7f4`](https://github.com/simstack/molecular_qm_psi4/commit/4baf7f4f1681b6b3a4ee8d537ae7f8cef3f76601))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.9.0 (2026-10-01)

### Bug Fixes

- Adding missing files for frequency
  ([`9b0b4fa`](https://github.com/simstack/molecular_qm_psi4/commit/9b0b4fa6038db89c808aa60609f564a821fca5ac))

- Drop snapshot.wfn.npy from successful Psi4 and PySCF jobs.
  ([`016d1ff`](https://github.com/simstack/molecular_qm_psi4/commit/016d1ff7bb3f3be61ea96a763cca17e78ce308bc))

Keep result.wfn.npy as the reusable wavefunction and attach the snapshot only when that result file
  was not produced.

Co-authored-by: Cursor <cursoragent@cursor.com>

### Features

- Add `pyscf_hessian_for_atoms_ext` node and improve batch resource assignment
  ([`85d3bef`](https://github.com/simstack/molecular_qm_psi4/commit/85d3bef7831f122198a663124259a0c825453a01))

- Introduce `pyscf_hessian_for_atoms_ext` node for cloud-based Hessian atom batch computation. -
  Modify resource assignment rules to distinguish between local and cloud resources for Hessian
  batches. - Refactor batch handling logic, removing `_batch_parameters` for streamlined workflow. -
  Update export list and docstrings to reflect new node and functionality.

- Add entropy unit conversion, max geometry optimization iterations, and PySCF Hessian support
  ([`8812bf0`](https://github.com/simstack/molecular_qm_psi4/commit/8812bf021dc93f731affdd730607c72aa2f9b2dc))

- Introduce `entropy_to_kcal_per_mol_k` for converting entropy units (Hartree/K or mHartree/K) to
  kcal/(mol·K). - Add `max_iters` field for controlling xTB geometry optimization iterations. -
  Implement `pyscf_hessian` and `pyscf_hessian_for_atoms` nodes for analytical Hessian and frequency
  analysis. - Enhance `compare_conformers` to compute entropy differences in kcal/mol/K. - Extend
  `crest_input` and `__init__.py` to support new features and models. - Update dependencies with
  added support for `molecular-qm-dftb`.

- Cap concurrent Hessian cloud VMs at three, including the master.
  ([`c44191e`](https://github.com/simstack/molecular_qm_psi4/commit/c44191e796dcdb345f7c691b28d04e18a191d62c))

Co-authored-by: Cursor <cursoragent@cursor.com>

- Reuse a finished PySCF optimization and assign Hessian batches to free VMs.
  ([`f9a141f`](https://github.com/simstack/molecular_qm_psi4/commit/f9a141f1249e0925355074459d5aefb0d113df81))

Co-authored-by: Cursor <cursoragent@cursor.com>

- Support configurable PySCF scratch directory and enhance Hessian node documentation
  ([`c6a1a8c`](https://github.com/simstack/molecular_qm_psi4/commit/c6a1a8c1ca6154b73367c7a82684294acde394e2))

- Add `PYSCF_TMPDIR` handling to isolate PySCF scratch files from orchestrator NFS volume. - Extend
  `pyscf_hessian` and `pyscf_hessian_for_atoms` node docstrings with called node references.


## v0.8.1 (2026-09-17)

### Bug Fixes

- Count DF Hessian peak RAM before choosing that path.
  ([`210ab9d`](https://github.com/simstack/molecular_qm_psi4/commit/210ab9dac485185737c98b071433b9e4e5500258))

The rhok0-only estimate reported 1.3 GB for 38-atom TZVP B3LYP, then the DF Hessian SIGKILL -9 on
  int3c IPIP blocks.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.8.0 (2026-09-17)

### Features

- Store batch optimization geometries on QMResult.structures.
  ([`e81f095`](https://github.com/simstack/molecular_qm_psi4/commit/e81f095f6e6ed9b19dfdf0b6bc2e1e8875886379))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.7.0 (2026-09-06)

### Features

- Add `thermo_benchmark` workflow and support for DFTB integration
  ([`912ed4e`](https://github.com/simstack/molecular_qm_psi4/commit/912ed4e8083445e1cdc69d8476ba5cf86fad62b0))

- Introduce new `thermo_benchmark` node enabling combined DFTB and PBE/def2-SVP optimization
  workflows. - Add support for `molecular_qm_dftb` with hierarchical method step execution. - Extend
  `CompareConformersResult` and outputs to include final molecule structures. - Enhance test
  coverage to validate `thermo_benchmark` functionality and related utilities. - Bump dependencies:
  `molecular-qm-models` to `0.4.0`, `Simstack` to latest `ww/new-features`.


## v0.6.4 (2026-09-06)

### Bug Fixes

- Adjust PySCF memory handling to prevent SIGKILL in memory-constrained environments
  ([`9f70957`](https://github.com/simstack/molecular_qm_psi4/commit/9f70957b5add036168475dd5f34ca2e833807439))

- Apply `_PYSCF_MEMORY_FRACTION_OF_CONTAINER` (0.85) for `max_memory` to reserve space for other
  processes. - Update logs and error messages to reflect adjusted memory budget. - Modify unit tests
  to validate new memory calculation approach.


## v0.6.3 (2026-09-05)

### Bug Fixes

- Loosen engine-specific optimization iteration timeouts.
  ([`7ee5829`](https://github.com/simstack/molecular_qm_psi4/commit/7ee58291c41f11c054c360b52dbee06bd67b3f04))

Psi4 and PySCF used a 1 h per-gradient cap that killed large TZVP jobs.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.6.2 (2026-09-04)


## v0.6.1 (2026-09-04)

### Bug Fixes

- Keep PySCF live logs during long Hessian and opt steps
  ([`20ac21a`](https://github.com/simstack/molecular_qm_psi4/commit/20ac21a20e3834fa3ac4e289717605e69dead582))

Spawn a GIL-free heartbeat process and log iteration/Hessian start so Simstack still shows progress
  when C code holds the interpreter.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.6.0 (2026-09-04)

### Features

- Persist Cartesian forces from Psi4 gradient single-points
  ([`80318e7`](https://github.com/simstack/molecular_qm_psi4/commit/80318e71ef093423f3458c65f2ef39620ad64a08))

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.5.1 (2026-09-04)

### Bug Fixes

- Log every PySCF optimization step to the Simstack log
  ([`312c87e`](https://github.com/simstack/molecular_qm_psi4/commit/312c87e9d2c08e206a008c41697f036f190b5c91))

Emit energy, gradient norm, and wall/CPU timings from each scanner evaluation so steps appear in
  node_runner.log like Psi4.

Co-authored-by: Cursor <cursoragent@cursor.com>


## v0.5.0 (2026-09-04)

### Refactoring

- Replace QMThermoResult with thermodynamics SimpleTable
  ([`80c0044`](https://github.com/simstack/molecular_qm_psi4/commit/80c0044635601955b78d48bb9153c71855320a23))

- Streamlined thermochemistry outputs by replacing `QMThermoResult` with `SimpleTable` for
  consistency and future extensibility. - Updated Psi4 and PySCF calculators, result classes, and
  node logic to use the new table format. - Added utility for attaching total thermochemistry values
  (e.g., G_tot, ZPE_tot) to NodeRunner. - Adjusted tests and fallback mechanisms to support the new
  format while maintaining legacy compatibility.


## v0.4.0 (2026-09-03)

### Features

- Enhance Psi4 error handling and debugging with detailed logs
  ([`bd59e68`](https://github.com/simstack/molecular_qm_psi4/commit/bd59e68cd5b773bb526f6f7a93317d556bf3a4ae))

- Added `_attach_psi4_result_files` and `_log_energy_gradient_summary` for improved artifact
  management and runtime summaries. - Introduced `psi4_out_progress` to parse and track Psi4 output
  progress, including convergence and errors. - Enhanced error reporting with
  `_meaningful_psi4_error` for clearer diagnostics during failures. - Updated artifact handling to
  prevent duplicates and ensure all relevant files are attached. - Improved optimization steps
  logging with timestamps and detailed summaries.


## v0.3.2 (2026-09-03)

### Bug Fixes

- Add logging and snapshot tracking for PySCF optimization
  ([`c329a76`](https://github.com/simstack/molecular_qm_psi4/commit/c329a766d2c45284414ac7f4b4ad6a27848b50ac))

- Introduced a `PySCFOptCycleReporter` to log and track optimization cycle details, including
  energy, delta energy, and gradient norm. - Enhanced `OptimizationSnapshotter` with streamlined
  chart recording and stdout redirection using `_TeeStdout`. - Added regex-based parsing for PySCF
  geometry optimization log lines. - Updated tests to validate new logging, charting, and reporting
  functionalities.


## v0.3.1 (2026-09-03)

### Bug Fixes

- Add orbital energy utilities and optimization geometry tracking
  ([`26952e8`](https://github.com/simstack/molecular_qm_psi4/commit/26952e80ca9e847d58ab29d123aed0c2e7eeb035))

- Introduced `orbital_energies.py` for HOMO/LUMO energy extraction and gap calculations. - Added
  `opt_structures.py` to build MoleculeList from optimization snapshots and final geometries. -
  Enhanced QM result handling with orbital energy outputs and molecule tracking.


## v0.3.0 (2026-09-03)


## v0.2.0 (2026-09-03)


## v0.1.0 (2026-09-03)

### Bug Fixes

- Add missing files for vibrational frequency and optimization timing table generation
  ([`d384326`](https://github.com/simstack/molecular_qm_psi4/commit/d3843268afa5992e7fbd8cf8f1a31e636dc4f013))

- Introduced utility functions for vibrational frequency calculations and anomaly detection. -
  Implemented `attach_vibrational_frequencies` to integrate frequency data with QM results and node
  runner. - Added table generation for optimization timing metrics, including iteration and overall
  statistics. - Developed comprehensive unit tests to validate new features.

- Add opt_coordinates option for optimization in Psi4Calculator
  ([`4883981`](https://github.com/simstack/molecular_qm_psi4/commit/4883981244caeeebe5dcb83ecb3f64d3737949ea))

- Introduced the "optking__opt_coordinates" option set to "cartesian" when optimization is enabled,
  ensuring proper handling of redundant internals during optimization. - Updated tests to verify the
  presence of this option when optimization is active and its absence when optimization is disabled.

- Add psi4 import handling and clean up molecule function signature
  ([`28df91a`](https://github.com/simstack/molecular_qm_psi4/commit/28df91ac8710242632dd669cc1a121ab77b5d85c))

- Implemented a try-except block for importing psi4 to handle potential ImportError gracefully. -
  Simplified the function signature of `_molecule_from_psi4_molecule` by removing unnecessary blank
  lines, improving code readability.

- Enhance molecule snapshot handling and optimize Psi4 integration
  ([`52b0cf4`](https://github.com/simstack/molecular_qm_psi4/commit/52b0cf45458924841a223fe0ddc2a383d4ffac2f))

- Added functions to append snapshots to dataset sections while preserving existing rows, improving
  dataset management. - Implemented conformer labeling for molecules based on RMSD thresholds,
  enhancing the identification of molecular conformers. - Refactored database interaction for
  snapshot persistence, ensuring robust handling of existing datasets and improved error management.
  - Updated tests to validate the new snapshot appending functionality and confirm correct behavior
  under various conditions.

- Enhance multistep optimizer with DFTB input persistence and validation
  ([`6508b6d`](https://github.com/simstack/molecular_qm_psi4/commit/6508b6d970d86da58329f12bb34d5458328f76f9))

- Added `compute_gradients` and `optimization` fields to `dftb_input` handling in
  `PreOptimizerInput`. - Implemented `_persist_dftb_input` function to save DFTB settings for nested
  docker reloading. - Updated `_dftb_preopt_input` to utilize `model_copy` for better field
  management. - Ensured that DFTB input is persisted during the multistep optimization process. -
  Refactored related functions for improved clarity and maintainability.

- Enhance QMInput handling and persistence in multistep optimizer
  ([`432554d`](https://github.com/simstack/molecular_qm_psi4/commit/432554d86ad133e5d13255220a25c3370d69d2c3))

- Updated `_qm_input_for_step` to use `model_copy` for better field management and ensure all fields
  are marked as modified. - Introduced `_persist_qm_input` function to save QMInput for nested
  docker reloading, improving data persistence. - Enhanced multistep optimizer to call
  `_persist_qm_input`, ensuring QMInput is saved during the optimization process. - Added tests for
  `_persist_qm_input` to validate the correct saving of iteration limits and field modifications.

- Improve Dockerfile and dependency handling logic
  ([`16aa548`](https://github.com/simstack/molecular_qm_psi4/commit/16aa548e69e2976346d0f6f7e519046b70828853))

- Adjusted Dockerfile to dynamically locate and copy `pyproject.docker` to `pyproject.toml` based on
  file location. - Corrected dependencies in `pyproject.docker` to use hyphenated names
  (`molecular-qm-models` and `molecular-qm-util`) for consistency. - Updated `tool.uv.sources` and
  `override-dependencies` to reflect corrected naming conventions.

- Prefix OptKing step-limit keywords so they reach the optimizer.
  ([`0fe15d0`](https://github.com/simstack/molecular_qm_psi4/commit/0fe15d0731ccf457ef283fb4b50901336857f564))

Unprefixed intrafrag/dynamic_level options were dropped by the Psi4 task planner, so the trust
  radius still grew to 1.0 and back-transformation aborted.

Co-authored-by: Cursor <cursoragent@cursor.com>

- Refactor molecule snapshot inspector and enhance multistep optimizer
  ([`d4fa0e6`](https://github.com/simstack/molecular_qm_psi4/commit/d4fa0e63ce4ea7220b6749aef38c64a5226f208e))

- Introduced `MoleculeSnapshotInspectorInput` and `SnapshotMethod` for improved dataset management.
  - Updated `_snapshot_row` to synchronize smiles and formula between molecule and snapshot. -
  Enhanced `aligned_rmsd` function for better geometry comparison. - Modified `PreOptimizerInput` to
  include full `dftb_input` and updated related validation logic. - Added tests for new
  functionalities in the molecule snapshot inspector and multistep optimizer. - Refactored existing
  tests for clarity and to accommodate new input structures.

- Update PreOptimizerInput schema for DFTB input handling
  ([`28f7335`](https://github.com/simstack/molecular_qm_psi4/commit/28f73351374007457539404e80b97d53a1d7ae32))

- Refactored the `json_schema` method in `PreOptimizerInput` to utilize `DftbInput.json_schema()`
  for improved schema representation. - Removed the previous handling of `dftb_input` and integrated
  a more structured definition with appropriate titles and descriptions. - Updated tests to validate
  the new schema structure and ensure correct properties are present in the DFTB input.

### Documentation

- Update return types in compare_conformers and xtb optimization functions
  ([`616482e`](https://github.com/simstack/molecular_qm_psi4/commit/616482ea747e83c8b04abe1a11f42437b9702de2))

- Enhanced docstrings in `compare_conformers` and `compare_conformers_over_temperature` to specify
  the result types returned from the calculations. - Added detailed return information for the
  `xtb_optimize_molecule_list` and `xtb_molecule_list` functions, clarifying the structure of the
  results and parameters. - Updated the `delta_g_table` function documentation to include the result
  types for better clarity on output expectations.

### Features

- Add `pyproject.toml` for project metadata and configuration
  ([`00ce3d6`](https://github.com/simstack/molecular_qm_psi4/commit/00ce3d62a3e11b2b55162fbdc729e86fb5b8ea03))

- Introduced `pyproject.toml` with project details, dependencies, and entry points for Simstack
  modules. - Defined compatibility with Python 3.12 and added MIT license.

- Add `QMEngineInput` support to `relax_harmonic` function
  ([`b3884c1`](https://github.com/simstack/molecular_qm_psi4/commit/b3884c1f4274a6a554d606dd3594e48dd8dacde1))

- Updated `relax_harmonic_testing.py` to include `QMEngineInput` for consistent quantum mechanics
  engine handling.

- Add accuracy and grid settings support in table generation
  ([`d07f6ce`](https://github.com/simstack/molecular_qm_psi4/commit/d07f6ce3034d399a09d0eb38d0466209e329afb0))

- Introduced new attributes (`scf_accuracy`, `optimization_accuracy`, and `grid_type`) to conformer
  comparison results. - Enhanced table entries to include these additional settings. - Updated
  dependencies in `uv.lock` to align with new table generation features.

- Add deploy workflow and resolve container deps from git
  ([`1223f28`](https://github.com/simstack/molecular_qm_psi4/commit/1223f2881419844eb9f5fcedb8b53216b6d3fde6))

Co-authored-by: Cursor <cursoragent@cursor.com>

- Add fallbacks for missing DFTB dependencies and improve Psi4 logging
  ([`36035a0`](https://github.com/simstack/molecular_qm_psi4/commit/36035a004d94e0332b4dad5c67fa33201b5e4bd1))

- Implemented fallbacks to handle missing DFTB binaries or inputs, enabling graceful degradation of
  features in unsupported environments. - Simplified Psi4 logging by removing `OptKingSummaryFilter`
  and consolidating log handling logic. - Updated Dockerfile with enhanced dependency management and
  streamlined build process. Added conda Open Babel support (`BABEL_DATADIR`) for improved
  compatibility. - Introduced `resolve_uv_git_shas.py` enhancements to normalize and expand cache
  key generation with `HEAD` commits. - Improved Docker documentation and build sequence for both
  local and Simstack contexts. - Refactored `pyproject.docker` to include `molecular_qm_util` and
  `simstack` dependencies for better integration.

- Add PySCF calculator, thermochemistry, and shared QM engine modules
  ([`0056784`](https://github.com/simstack/molecular_qm_psi4/commit/0056784494d3dc50579d5dd465f580581ad75291))

Co-authored-by: Cursor <cursoragent@cursor.com>

- Add SCF/optimization accuracy and grid settings to multistep optimizer
  ([`2716319`](https://github.com/simstack/molecular_qm_psi4/commit/27163190d4111a874bdee6c026907a4301bbb676))

- Introduced `scf_accuracy`, `optimization_accuracy`, and `grid_type` to multistep optimizer and
  corresponding QM inputs. - Enhanced table generation with detailed timing metrics (wall and CPU).
  - Added functions for extracting and attaching timing data from calculations. - Updated Psi4
  optimizations to record timing history and support new settings. - Improved tests to validate the
  integration of accuracy, grid settings, and timing data.

- Extend Psi4 functionality and enhance dependency management
  ([`6e99d49`](https://github.com/simstack/molecular_qm_psi4/commit/6e99d497f9313428cce3fc8abdfa90fd4e77cdca))

- Updated `Dockerfile` to include additional dependencies (`molecular-qm-dftb`, `pubchempy`, etc.)
  and refined build sequence for flexibility. - Introduced `_SNAPSHOT_WFN_NAME` and
  `_cleanup_snapshot_files` for better wavefunction snapshot handling and cleanup. - Added fallback
  attributes (`smiles`, `formula`, `basis_set`, `functional`) in `compare_conformers` for improved
  metadata resilience. - Enhanced `temperature_analysis` to handle broader parent call paths
  (`compare_energy` and `compare_conformers`) and improved child node validation with robust
  logging. - Implemented additional safeguards for molecule and QMInput metadata handling across
  modules.

- Honor DFT grid and abort stalled Psi4 optimizations.
  ([`02b2040`](https://github.com/simstack/molecular_qm_psi4/commit/02b204067ab44cb54ed68933cba7203da8ba48cf))

Map grid_type and scf_accuracy onto Psi4 options, fail hung or oscillating geometry steps, and log
  timestamped energy and gradient each iteration.

Co-authored-by: Cursor <cursoragent@cursor.com>

- Integrate PySCF engine support alongside Psi4
  ([`acb4968`](https://github.com/simstack/molecular_qm_psi4/commit/acb496850f7da82099c8db3143a58ca31027f721))

- Added support for PySCF as an alternative quantum mechanics engine. - Updated
  `multistep_optimizer`, `geometric_neb`, and `relax_harmonic` to respect the selected engine. -
  Introduced `QMEngineInput` for unified engine handling. - Enhanced templates for both Psi4 and
  PySCF in DFT and gradient computations. - Updated tests and schemas to include PySCF-related
  configurations and validation.

- Integrate UV Git SHA resolution into build workflow
  ([`cab9f88`](https://github.com/simstack/molecular_qm_psi4/commit/cab9f88307262807f5565578e87a273bd9058d5d))

- Added `resolve_uv_git_shas.py` step to fetch UV Git SHAs dynamically. - Passed UV Git SHAs as
  build arguments to Docker images for improved version tracking and reproducibility.

- Rename project to `molecular_qm_psi4` and update metadata
  ([`ccdff56`](https://github.com/simstack/molecular_qm_psi4/commit/ccdff5674540be1d0d29d3556d3067e49a9731f0))

- Updated `pyproject.toml` to reflect the project's renaming from `molecular_qm_orca` to
  `molecular_qm_psi4`. - Enhanced dependency and entry-point configurations, introducing
  `molecular_qm_util` and `molecular_qm_dftb`. - Simplified Python compatibility and added Hatch
  build system support. - Defined repository dependencies and improved package structure inclusion
  for wheel builds.

- Update Dockerfile with new dependencies and Simstack workdir improvements
  ([`346721f`](https://github.com/simstack/molecular_qm_psi4/commit/346721f38ff171a514ead2739d4c3e109a962aa0))

- Added `crest` and `xtb-python` dependencies to the Dockerfile. - Created and linked the
  `/tmp/simstack` directory to maintain compatibility with Simstack workdir configurations.

### Refactoring

- Remove DFTB fallbacks and standardize dependencies in multistep optimizer
  ([`b2aa0d5`](https://github.com/simstack/molecular_qm_psi4/commit/b2aa0d59880d36587f64ebffded975ef6ea86d2e))

- Eliminated fallback logic for missing DFTB dependencies, ensuring standardization across
  environments. - Updated `pyproject.docker` to include `molecular_qm_dftb` as a required
  dependency. - Simplified `_dftb_preopt_input` by removing redundant parameter assignments for DFTB
  inputs.

- Replace `compare_conformers_over_temperature` with `temperature_analysis`
  ([`9ae1480`](https://github.com/simstack/molecular_qm_psi4/commit/9ae14808880e3ef4b727147684f414c9ced6875c))

- Removed `compare_conformers_over_temperature` and introduced `temperature_analysis` for
  streamlined thermochemical property analysis over temperature ranges. - Refactored database
  interactions to directly utilize completed `psi4_calculator` results. - Updated tests to validate
  `temperature_analysis` functionality and ensure correct integration.

- Standardize iteration limits, add dispersion and iteration metrics to tables
  ([`9fed963`](https://github.com/simstack/molecular_qm_psi4/commit/9fed963be843df251d0b66eeba48f5679e506079))

- Replaced per-step configurable iteration limits with a consistent global default of 1000 for SCF
  and geometry optimization iterations. - Updated tables to include dispersion correction and
  per-step iteration counts. - Simplified timing-table logic; removed redundant optimization fields
  (`wall_time_s`, `cpu_time_s`) in Psi4 and PySCF integration. - Enhanced timing data handling,
  limiting charts to the last 20 steps for better clarity. - Adjusted tests to align with the new
  behavior and metrics.
