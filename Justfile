# PECOS Development Justfile
# Cross-platform command runner (Windows, macOS, Linux)
# Install: cargo install just
# Usage: just <recipe> or just --list

# Default recipe: show quick-start guide + recipe list
default:
    @echo "PECOS Development"
    @echo "================="
    @echo ""
    @echo "Quick start:"
    @echo "  just install-cli    # Optional: install pecos CLI for direct use"
    @echo "  just setup          # First time: detect and install dependencies"
    @echo "  just setup-env      # Configure LLVM 21.1 for local development"
    @echo "  just dev-preflight  # Check LLVM before the longer dev workflow"
    @echo "  just build          # Build PECOS (runs setup if needed)"
    @echo "  just test           # Run all tests"
    @echo "  just dev            # Build + test (runs dev-preflight first)"
    @echo "  just lint           # Check formatting and linting"
    @echo "  just security-check # Check dependency/security policy"
    @echo "  just doctor         # Diagnose environment problems"
    @echo ""
    @echo "Recipe arguments are positional. Entries like 'build profile=\"debug\"' below are"
    @echo "signatures (parameter name + default), so run 'just build release', not"
    @echo "'just build profile=release' -- the latter passes the literal text 'profile=release'."
    @echo ""
    @echo "All commands:"
    @just --list --list-heading ''

# =============================================================================
# Settings
# =============================================================================

# Requires bash (Windows: use Git Bash from https://git-scm.com or WSL)
set shell := ["bash", "-cu"]

# PECOS CLI - must be installed (run 'just install-cli' first)
pecos := "cargo run --locked -p pecos-cli --"

# uv version for lockfile generation, single-sourced from the CI pin.
# Lockfiles must be written by this exact version: a different uv can
# re-simplify dependency markers, polluting diffs and failing CI's
# `uv lock --check`.
uv-pin := `sed -n 's/^required-version = "==\(.*\)"$/\1/p' .github/uv.toml`

# Kani version, single-sourced from the CI workflow's install step.
kani-pin := `sed -n 's/.*--version \([0-9.]*\) kani-verifier.*/\1/p' .github/workflows/kani.yml`

# =============================================================================
# Getting Started
# =============================================================================

# Install or update the PECOS CLI
[group('setup')]
install-cli: _msvc-bootstrap
    @echo "Installing PECOS CLI..."
    cargo install --locked --path crates/pecos-cli --force
    @echo ""
    @echo "Done! You can now run: just build"

# Set up build environment (detect and install missing dependencies)
[group('setup')]
setup: _msvc-bootstrap
    {{pecos}} setup

# Set up build environment, accepting all prompts (for CI)
[group('setup')]
setup-ci: _msvc-bootstrap
    {{pecos}} setup --yes

# Install/configure local LLVM 21.1 build environment
[group('setup')]
setup-env: ensure-local-build-env
    @echo "Development environment is configured. Run: just doctor"

# Ensure CI has a runtime-valid LLVM and export PECOS build env files
[group('setup')]
ci-env: ensure-ci-build-env
    {{pecos}} env --github-actions

# Check development environment for common problems
[group('setup')]
doctor: _msvc-bootstrap
    #!/usr/bin/env bash
    set -euo pipefail
    PROBLEMS=0
    ok()   { echo "  [OK] $1: $2"; }
    fail() { echo "  [!!] $1: $2"; PROBLEMS=$((PROBLEMS + 1)); }

    echo "LLVM 21.1:"
    if LLVM_DIR=$({{pecos}} llvm find 2>/dev/null); then
        VERSION=$("$LLVM_DIR/bin/llvm-config" --version 2>/dev/null || {{pecos}} llvm version 2>/dev/null | head -1 || echo "unknown")
        LINK_MODE=$("$LLVM_DIR/bin/llvm-config" --shared-mode 2>/dev/null || echo "unknown")
        ok "installed" "$VERSION ($LINK_MODE LLVM) at $LLVM_DIR"
    else
        fail "installed" "not found (run: just setup)"
    fi
    if [ -f .cargo/config.toml ] && grep -q "LLVM_SYS_211_PREFIX" .cargo/config.toml 2>/dev/null; then
        ok ".cargo/config.toml" "LLVM_SYS_211_PREFIX configured"
    else
        fail ".cargo/config.toml" "LLVM_SYS_211_PREFIX not set (run: pecos llvm configure)"
    fi
    echo ""

    echo "Rust:"
    if command -v rustup >/dev/null 2>&1; then
        # CI runs the latest floating stable (we deliberately do not pin the
        # toolchain), so a stale local stable can lint/build differently than CI.
        # Advisory only -- never a hard failure.
        RUST_HOST=$(rustc -vV 2>/dev/null | sed -n 's/^host: //p')
        RUST_VER=$(rustc +stable --version 2>/dev/null | awk '{print $2}') || RUST_VER=""
        # Only the host's stable line -- a machine may carry stable for several
        # targets; head -1 guards if the host triple can't be determined.
        RUST_CHECK=$(rustup check 2>/dev/null | grep -iE "^stable-${RUST_HOST:-}" | head -1 || true)
        if [ -z "$RUST_VER" ]; then
            echo "  [--] stable: could not determine version (run: rustup toolchain install stable)"
        elif [ -z "$RUST_CHECK" ]; then
            echo "  [--] stable: $RUST_VER (could not check latest -- offline?)"
        elif echo "$RUST_CHECK" | grep -qi "update available"; then
            LATEST=$(echo "$RUST_CHECK" | sed -E 's/.*-> ([0-9.]+).*/\1/')
            echo "  [--] stable: $RUST_VER installed, but ${LATEST:-a newer release} is out"
            echo "       CI runs the latest stable -- run 'rustup update stable' to match it."
        else
            ok "stable" "$RUST_VER (latest)"
        fi
    else
        fail "rustup" "not found (see https://rustup.rs)"
    fi
    echo ""

    echo "Python:"
    if command -v uv >/dev/null 2>&1; then
        ok "uv" "$(uv --version)"
    else
        fail "uv" "not found (see: https://docs.astral.sh/uv/)"
    fi
    PECOS_VER=$(uv run --frozen python -c "import pecos; print(pecos.__version__)" 2>/dev/null) \
        && ok "import pecos" "v$PECOS_VER" \
        || fail "import pecos" "failed (run: just build)"
    RSLIB_VER=$(uv run --frozen python -c "import pecos_rslib; print(pecos_rslib.__version__)" 2>/dev/null) \
        && ok "pecos_rslib" "v$RSLIB_VER" \
        || fail "pecos_rslib" "native library failed to load (run: just build)"
    echo ""

    echo "CUDA (optional):"
    NVCC=$(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
    if [ -x "$NVCC" ]; then
        CUDA_VER=$("$NVCC" --version 2>/dev/null | grep release | sed 's/.*release //' | sed 's/,.*//')
        ok "CUDA" "$CUDA_VER"
    else
        echo "  [--] CUDA: not found (optional)"
    fi
    echo ""

    echo "Optional decoders:"
    CMAKE_BIN=""
    # Prefer PECOS-managed install (mirrors find_cmake() in pecos-build).
    for d in "$HOME"/.pecos/deps/cmake-*; do
        [ -d "$d" ] || continue
        # macOS layout nests cmake inside CMake.app/Contents/bin/.
        for candidate in "$d/CMake.app/Contents/bin/cmake" "$d/bin/cmake" "$d/bin/cmake.exe"; do
            if [ -x "$candidate" ]; then
                CMAKE_BIN="$candidate"
                break 2
            fi
        done
    done
    if [ -z "$CMAKE_BIN" ] && command -v cmake >/dev/null 2>&1; then
        CMAKE_BIN=$(command -v cmake)
    fi
    if [ -n "$CMAKE_BIN" ]; then
        CMAKE_VER=$("$CMAKE_BIN" --version 2>/dev/null | head -1 | awk '{print $3}')
        ok "cmake" "$CMAKE_VER (MWPF decoder available) at $CMAKE_BIN"
    else
        echo "  [--] cmake: not found — MWPF decoder disabled"
        echo "       Install via 'pecos setup' / 'pecos install cmake', or see:"
        echo "       https://github.com/PECOS-packages/PECOS/blob/dev/docs/user-guide/cmake-setup.md"
    fi
    echo ""

    echo "Developer tooling:"
    if RG_VER=$(rg --version 2>/dev/null | head -1); then
        ok "ripgrep" "${RG_VER:-installed}"
    else
        fail "ripgrep" "not found (run: pecos install ripgrep)"
        echo "       Manual install options: cargo install ripgrep --locked, brew install ripgrep,"
        echo "       apt install ripgrep, or winget install BurntSushi.ripgrep"
        echo "       https://github.com/BurntSushi/ripgrep#installation"
    fi
    echo ""

    if [ "$PROBLEMS" -eq 0 ]; then
        echo "No problems found."
    else
        echo "$PROBLEMS problem(s) found. See above for fixes."
    fi

# Show system information
[group('setup')]
sys-info: _msvc-bootstrap
    {{pecos}} sys-info

# Check lockfiles, CI posture, and current package-worm indicators
[group('security')]
dependency-integrity-check:
    ./scripts/dependency-integrity-check.sh

# Run all local dependency/security policy checks
[group('security')]
security-check: dependency-integrity-check cargo-deny

# Run cargo-deny against the root Rust workspace (the only tracked lockfile)
[group('security')]
cargo-deny: cargo-deny-workspace

# Check the root Rust workspace with cargo-deny
[group('security')]
cargo-deny-workspace:
    cargo deny --locked --all-features check advisories bans sources

# List installed and cached dependencies
[group('setup')]
list-deps: _msvc-bootstrap
    {{pecos}} list -v

# =============================================================================
# Building
# =============================================================================

# Build PECOS (profile: dev/debug, release, native)
[group('build')]
build profile="debug": _msvc-bootstrap (validate-profile "build" profile) setup-quiet sync-deps (build-selene profile)
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    {{pecos}} python build --profile "$PROFILE"
    if command -v julia >/dev/null 2>&1; then
        just julia-build "$PROFILE"
    fi

# Build the bare-Wasm Frontier decoder, optionally embedding a flattened Stim DEM
[group('build')]
build-frontier-wasm dem="":
    uv run --frozen python scripts/build_frontier_wasm.py {{quote(dem)}}

# Build PECOS without dependency setup or sync (profile: dev/debug, release, native)
[group('build')]
build-lite profile="debug": _msvc-bootstrap (validate-profile "build-lite" profile) (build-selene profile)
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    {{pecos}} python build --profile "$PROFILE"

# Build PECOS with CUDA Python extras (profile: dev/debug, release, native)
[group('build')]
build-cuda profile="debug": _msvc-bootstrap (validate-profile "build-cuda" profile) setup-quiet sync-deps
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    {{pecos}} python build --profile "$PROFILE" --cuda

# Build only the Python packages needed for docs validation.
[group('build')]
python-ci-build-docs profile="debug": _msvc-bootstrap (validate-profile "python-ci-build-docs" profile) python-ci-sync-docs
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    PECOS_BUILD_MWPF=0 {{pecos}} python build --profile "$PROFILE" --no-cuda

# Build the Python packages exercised by the fast Python core test lane.
[group('build')]
python-ci-build-test profile="debug": _msvc-bootstrap (validate-profile "python-ci-build-test" profile) python-ci-sync-test
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    {{pecos}} python build --profile "$PROFILE" --no-cuda

# =============================================================================
# Testing
# =============================================================================

# Run Python tests (or: just pytest <custom args>)
[group('test')]
pytest *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "{{args}}" ]; then
        uv run --frozen pytest -n auto {{args}}
    else
        uv run --frozen pytest -n auto python/pecos-rslib/tests -m "not performance"
        uv run --frozen pytest -n auto python/quantum-pecos/tests -m "not slow"
        uv run --frozen pytest -n auto python/selene-plugins -m "not slow"
        uv run --frozen pytest -n auto python/pecos-rslib-exp/tests
    fi

# Run the substantive Python lane, plus pecos-rslib's Rust unit tests, after building the test-only native bindings it needs.
[group('test')]
python-ci-core profile="debug": (validate-profile "python-ci-core" profile) (python-ci-build-test profile)
    just rslib-rust-test
    just pytest-ci-core

# Run pecos-rslib's own Rust unit tests. `pecos rust test` excludes this crate
# (FFI_CRATES in crates/pecos-cli/src/cli/rust_cmd.rs) for build time, so without
# this recipe they never run anywhere and a guard written there is decoration --
# ten of them were failing unnoticed before this was wired up. It lives on the
# Python lane because that lane already builds the crate, so the marginal cost is
# the test run itself. The test binary links libpython, so point the loader at the
# interpreter's library directory.
[group('test')]
rslib-rust-test:
    #!/usr/bin/env bash
    set -euo pipefail
    # Three separate things are needed, and each fails differently without it:
    #   PYO3_PYTHON (from `pecos env`) lets the link resolve -lpython;
    #   LD_LIBRARY_PATH lets the built binary load libpython at startup;
    #   PYTHONHOME lets the EMBEDDED interpreter find its stdlib -- without it the
    #     run dies with "Fatal Python error: init_fs_encoding".
    # `pecos env` overwrites LD_LIBRARY_PATH, so append after evaluating it.
    eval "$({{pecos}} env)"
    read -r LIBDIR BASE_PREFIX <<< "$(uv run --frozen python -c 'import sys, sysconfig; print(sysconfig.get_config_var("LIBDIR"), sys.base_prefix)')"
    PYTHONHOME="$BASE_PREFIX" \
      LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
      cargo test --locked -p pecos-rslib --lib

# Inspector DOM checks (install npm dependencies as described in the test README).
[group('test')]
test-inspector:
    npm test --prefix crates/pecos-quantum/tests/inspector

# Fast Python validation for PR CI. Selene plugin coverage stays in its own workflow.
[group('test')]
pytest-ci-core:
    uv run --frozen pytest -n auto python/pecos-rslib/tests -m "not performance"
    uv run --frozen pytest -n auto python/quantum-pecos/tests -m "not slow"
    uv run --frozen pytest -n auto python/pecos-rslib-exp/tests

# One shard of `pytest-ci-core`, shared by PR, trunk, and nightly CI. The four shards
# partition the lane: `qec-surface-harvest` owns one file, `qec-surface` the
# rest of that directory, `qec-guppy` the rest of qec/ plus guppy/, and `rest`
# is everything else, ignoring exactly the paths the other shards own. Keep
# the owned paths and the `--ignore` lists in step so the union stays equal to
# `pytest-ci-core`; a shard whose path disappears fails (pytest exit 4/5).
# Balance (CPU-seconds, 2026-09-02): harvest file ~1040, rest of qec/surface
# ~700, qec-rest + guppy ~1100, rest ~950. The harvest file is split out
# because its tests are compile-bound and barely parallelize: on CI the whole
# surface directory took 15 min of a 4-worker run.
[group('test')]
pytest-ci-core-shard shard:
    #!/usr/bin/env bash
    set -euo pipefail
    QP=python/quantum-pecos/tests
    CORE_MARKERS="not slow"
    HARVEST="$QP/qec/surface/test_pauli_mask_harvest.py"
    case "{{shard}}" in
      qec-surface-harvest)
        uv run --frozen pytest -n auto "$HARVEST" -m "$CORE_MARKERS"
        ;;
      qec-surface)
        uv run --frozen pytest -n auto "$QP/qec/surface" --ignore="$HARVEST" -m "$CORE_MARKERS"
        ;;
      qec-guppy)
        uv run --frozen pytest -n auto "$QP/qec" --ignore="$QP/qec/surface" "$QP/guppy" -m "$CORE_MARKERS"
        ;;
      rest)
        # pecos-rslib's own Rust unit tests ride this shard: it is a required
        # check that runs on pull requests and has already built the crate, so
        # the marginal cost is the test run. Trunk and nightly CI use this
        # same shard, so they retain these tests too.
        just rslib-rust-test
        uv run --frozen pytest -n auto python/pecos-rslib/tests -m "not performance"
        uv run --frozen pytest -n auto "$QP" --ignore="$QP/qec" --ignore="$QP/guppy" -m "$CORE_MARKERS"
        uv run --frozen pytest -n auto python/pecos-rslib-exp/tests
        ;;
      *)
        echo "unknown pytest-ci-core shard: {{shard}} (expected qec-surface-harvest, qec-surface, qec-guppy, or rest)" >&2
        exit 1
        ;;
    esac

# Run the experimental zluppy package's independent Python test project.
[group('test')]
pytest-zluppy:
    uv sync --project exp/zluppy --frozen
    uv run --project exp/zluppy --frozen pytest exp/zluppy/tests

# Run Rust tests (CUDA-aware; mode: dev/debug, release, native)
[group('test')]
rstest mode="release": _msvc-bootstrap (validate-test-mode "rstest" mode)
    #!/usr/bin/env bash
    set -euo pipefail
    MODE="{{mode}}"
    {{pecos}} rust test --profile "$MODE"

# Run the Linux/macOS LRAT proof lane with PECOS_CADICAL and PECOS_CAKE_LPR set.
# This crate's default test build uses the system C++ compiler and needs neither build bootstrap.
[group('test')]
[linux]
[macos]
proof-tools-test:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${PECOS_CADICAL:?Set PECOS_CADICAL to the absolute path to cadical}"
    : "${PECOS_CAKE_LPR:?Set PECOS_CAKE_LPR to the absolute path to cake_lpr}"
    report=$(mktemp)
    trap 'unlink "$report"' EXIT
    cargo test --locked -p pecos-qec --lib -- --ignored proof_checked 2>&1 | tee "$report"
    # Six ignored proof-tool tests run on Linux and macOS. A zero-match filter exits zero.
    minimum_tests=6
    if ! awk -v minimum="$minimum_tests" '/^test result: ok[.] [0-9]+ passed;/ && $4 >= minimum { passed = 1 } END { exit !passed }' "$report"; then
        echo "Expected at least $minimum_tests passing proof-tool tests." >&2
        exit 1
    fi

# Run all tests (Rust + Python + Julia if available; mode: dev/debug, release, native)
[group('test')]
test mode="release": (validate-test-mode "test" mode) (rstest mode) pytest
    #!/usr/bin/env bash
    set -euo pipefail
    MODE="{{mode}}"
    if command -v julia >/dev/null 2>&1; then
        echo "Julia detected, running Julia tests..."
        just julia-test "$MODE"
    else
        echo "Julia not detected, skipping Julia tests"
    fi

# =============================================================================
# Linting / Formatting
# =============================================================================

# Fix formatting and linting issues (or: just lint check)
[group('lint')]
lint mode="fix": _msvc-bootstrap (validate-lint-mode mode) ensure-local-build-env python-workspace-check rust-workspace-check julia-version-check
    #!/usr/bin/env bash
    set -euo pipefail
    eval "$({{pecos}} env)"
    MODE="{{mode}}"
    # Detect CUDA: only use --all-features when CUDA toolkit is available
    if command -v nvcc >/dev/null 2>&1 || [ -n "${CUDA_PATH:-}" ] || [ -d /usr/local/cuda ]; then
        CLIPPY_FEATURES="--all-features"
        echo "(CUDA detected -- linting with all features)"
    else
        CLIPPY_FEATURES=""
        echo "(No CUDA -- linting with default features only)"
    fi

    if [ "$MODE" = "check" ]; then
        echo "==> Checking Rust formatting..."
        cargo fmt --all -- --check
        echo "==> Running clippy..."
        cargo clippy --locked --workspace --all-targets $CLIPPY_FEATURES -- -D warnings
        echo "==> Running pre-commit..."
        uv run --frozen pre-commit run --all-files
        if command -v julia >/dev/null 2>&1; then
            echo "==> Checking Julia formatting..."
            just julia-fmt-check
            just julia-lint
        fi
    else
        echo "==> Fixing Rust formatting and clippy..."
        cargo fmt --all
        cargo clippy --locked --workspace --all-targets $CLIPPY_FEATURES --fix --allow-staged --allow-dirty -- -D warnings
        echo "==> Running pre-commit..."
        uv run --frozen pre-commit run --all-files || true
        if command -v julia >/dev/null 2>&1; then
            echo "==> Fixing Julia formatting..."
            just julia-fmt
        fi
    fi

# Fast lint lane for Python PR CI. Keep this scoped to Rust + Python checks so
# the Python critical path does not opportunistically pick up Julia tools.
[group('lint')]
python-ci-lint: _msvc-bootstrap ensure-local-build-env python-workspace-check
    #!/usr/bin/env bash
    set -euo pipefail
    eval "$({{pecos}} env)"
    if command -v nvcc >/dev/null 2>&1 || [ -n "${CUDA_PATH:-}" ] || [ -d /usr/local/cuda ]; then
        CLIPPY_FEATURES="--all-features"
        echo "(CUDA detected -- linting with all features)"
    else
        CLIPPY_FEATURES=""
        echo "(No CUDA -- linting with default features only)"
    fi

    echo "==> Checking Python lockfiles..."
    uv lock --check --project .
    uv lock --check --project exp/zluppy
    echo "==> Checking Rust formatting..."
    cargo fmt --all -- --check
    echo "==> Running clippy..."
    cargo clippy --locked --workspace --all-targets $CLIPPY_FEATURES -- -D warnings

# Run cargo check
[group('lint')]
check: _msvc-bootstrap ensure-local-build-env
    #!/usr/bin/env bash
    set -euo pipefail
    eval "$({{pecos}} env)"
    cargo check --locked --workspace --all-targets

# Check Python workspace metadata
[group('lint')]
python-workspace-check:
    @uv run --frozen python scripts/check_python_workspace.py

# Check Rust workspace crate versions
[group('lint')]
rust-workspace-check:
    @uv run --frozen python scripts/check_rust_workspace.py

# Check the Julia binding's version train
[group('lint')]
julia-version-check:
    @uv run --frozen python scripts/check_julia_versions.py

# Run cargo clippy (CUDA-aware: uses --all-features only when CUDA is available)
[group('lint')]
clippy: _msvc-bootstrap ensure-local-build-env
    #!/usr/bin/env bash
    set -euo pipefail
    eval "$({{pecos}} env)"
    if command -v nvcc >/dev/null 2>&1 || [ -n "${CUDA_PATH:-}" ] || [ -d /usr/local/cuda ]; then
        echo "(CUDA detected -- clippy with all features)"
        cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
    else
        echo "(No CUDA -- clippy with default features)"
        cargo clippy --locked --workspace --all-targets -- -D warnings
    fi

# Check Rust formatting
[group('lint')]
fmt:
    #!/usr/bin/env bash
    set -euo pipefail
    cargo fmt --all -- --check

# Run benchmarks (profile: release/native; features: optional; pattern: filter)
[group('test')]
bench profile="release" features="" pattern="": _msvc-bootstrap (validate-bench-profile "bench" profile)
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    FEATURES="{{features}}"
    PATTERN="{{pattern}}"
    # A named-looking argument can land in any slot, so each slot rejects every
    # parameter name -- otherwise 'just bench release pattern=foo' would reach
    # cargo as '--features pattern=foo'.
    case "$FEATURES" in
        features=*)
            VALUE="${FEATURES#features=}"
            echo "Invalid features argument: $FEATURES"
            echo "Just recipe parameters are positional. Use: just bench $PROFILE '$VALUE'"
            exit 2
            ;;
        pattern=*)
            VALUE="${FEATURES#pattern=}"
            echo "Invalid features argument: $FEATURES"
            echo "Just recipe parameters are positional. Use: just bench $PROFILE '' '$VALUE'"
            exit 2
            ;;
    esac
    case "$PATTERN" in
        pattern=*)
            VALUE="${PATTERN#pattern=}"
            echo "Invalid pattern argument: $PATTERN"
            echo "Just recipe parameters are positional. Use: just bench $PROFILE '$FEATURES' '$VALUE'"
            exit 2
            ;;
        features=*)
            VALUE="${PATTERN#features=}"
            echo "Invalid pattern argument: $PATTERN"
            echo "Just recipe parameters are positional. Use: just bench $PROFILE '$VALUE'"
            exit 2
            ;;
    esac
    ARGS=(bench -p benchmarks --bench benchmarks)
    if [ "$PROFILE" = "native" ]; then
        ARGS+=(--profile=native)
        export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
    fi
    if [ -n "$FEATURES" ]; then ARGS+=(--features "$FEATURES"); fi
    if [ -n "$PATTERN" ]; then ARGS+=(-- "$PATTERN"); fi
    cargo "${ARGS[@]}"

# Run every benchmark once, untimed, to catch setups that panic or fail validation
[group('test')]
bench-smoke: _msvc-bootstrap
    cargo bench -p benchmarks --bench benchmarks -- --test

# Miri and rust-src must come from the same nightly.
miri-toolchain := "nightly-2026-12-13"

# Install the pinned nightly and build Miri's sysroot
[group('test')]
miri-setup:
    rustup toolchain install {{miri-toolchain}} --profile minimal --component miri,rust-src --no-self-update
    cargo +{{miri-toolchain}} miri setup

# Exercise dense gates, measurements, syndrome extraction and input guards under Miri
[group('test')]
miri:
    cargo +{{miri-toolchain}} miri test --locked -p pecos-simulators --test dense_measurement --test dense_circuit --test caller_input_errors
    cargo +{{miri-toolchain}} miri test --locked -p pecos-simulators --lib -- test_disjoint_xor_ranges dense_gate_word_boundaries dense_reset_clears_every_plane
    cargo +{{miri-toolchain}} miri test --locked -p pecos-simulators --test dense_born -- --exact \
        noisy::hook_spreads_only_to_later_targets_and_readout_does_not_corrupt_reset \
        noisy::identity_reads_and_empty_rounds_consume_no_randomness \
        noisy::validation_is_atomic_for_all_fault_rows \
        noisy::unrepresentable_fault_register_returns_an_error

# Verify production kernels (Verus version in .github/workflows/verus.yml)
[group('test')]
verus:
    verus --crate-type=lib --no-cheating crates/pecos-quantum/verification/packed.rs
    # Specialize the public Clifford bodies and verify them with the dense kernels.
    python3 crates/pecos-simulators/verification/verify_circuit.py --no-cheating
    verus --crate-type=lib --no-cheating crates/pecos-core/verification/basis_action.rs
    verus --crate-type=lib --no-cheating crates/pecos-core/verification/product_phase.rs
    verus --crate-type=lib --no-cheating crates/pecos-quantum/verification/elimination.rs

# Without -j/--jobs or --output-format, runs as many proofs in parallel as fit in
# half the currently available memory at KANI_MEM_PER_JOB_GB (default 4) each,
# capped at half the CPUs; at least one proof always runs. With -j and no
# --output-format, adds the terse output Kani requires for parallel runs.
# Model-check the Kani proof harnesses in pecos-core (or: just kani <cargo kani args>, e.g. --harness <name>)
[group('test')]
[positional-arguments]
kani *args:
    #!/usr/bin/env bash
    set -euo pipefail
    if ! [[ "{{kani-pin}}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        echo "Could not read one Kani version from .github/workflows/kani.yml (got '{{kani-pin}}');"
        echo "the kani-pin variable in this Justfile must match its install step."
        exit 2
    fi
    if ! INSTALLED=$(cargo kani --version 2>/dev/null); then
        echo "cargo-kani not found. Install the version CI uses:"
        echo "  cargo install --locked --version {{kani-pin}} kani-verifier && cargo kani setup"
        exit 1
    fi
    case "$INSTALLED" in
        *" {{kani-pin}} "*) ;;
        *) echo "Warning: CI uses Kani {{kani-pin}}; installed: $INSTALLED" ;;
    esac
    # Inspect whole arguments, so option-looking text inside a value (a harness
    # filter such as 'foo -jbar') is not mistaken for an option.
    JOBS_CHOSEN=false
    FORMAT_CHOSEN=false
    for ARG in ${1+"$@"}; do
        case "$ARG" in
            --jobs|--jobs=*) JOBS_CHOSEN=true ;;
            --output-format|--output-format=*) FORMAT_CHOSEN=true ;;
            --*) ;;
            -?*)
                # A short-option cluster such as -qj4: walk it the way Kani's
                # parser does. -Z, -e, -F and -p take the rest as their value
                # (so -Fjson names a feature), and -j ends the cluster with its
                # optional job count.
                I=1
                while [ "$I" -lt "${#ARG}" ]; do
                    case "${ARG:I:1}" in
                        j) JOBS_CHOSEN=true; break ;;
                        Z|e|F|p) break ;;
                    esac
                    I=$((I + 1))
                done
                ;;
        esac
    done
    EXTRA=()
    if [ "$JOBS_CHOSEN" = true ]; then
        # Kani accepts --jobs only together with terse output.
        if [ "$FORMAT_CHOSEN" = false ]; then EXTRA=(--output-format terse); fi
    elif [ "$FORMAT_CHOSEN" = false ]; then
        BUDGET_GB="${KANI_MEM_PER_JOB_GB:-4}"
        if ! [[ "$BUDGET_GB" =~ ^[1-9][0-9]{0,5}$ ]]; then
            echo "KANI_MEM_PER_JOB_GB must be a whole number of GB from 1 to 999999, got '$BUDGET_GB'"
            exit 2
        fi
        # Each proof is a separate CBMC process; the largest current one peaks
        # near 2.2 GB, so the default budget leaves about 2x headroom.
        AVAIL_KB=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || true)
        if [ -n "$AVAIL_KB" ]; then
            N=$(( AVAIL_KB / 2 / (BUDGET_GB * 1024 * 1024) ))
            MAX_N=$(( $(nproc) / 2 ))
            if [ "$N" -gt "$MAX_N" ]; then N=$MAX_N; fi
            if [ "$N" -lt 1 ]; then N=1; fi
            echo "Kani: $N proof(s) at a time ($(( AVAIL_KB / 1024 / 1024 )) GB available, $BUDGET_GB GB budget each)"
        else
            N=1
            echo "Kani: cannot read available memory; running proofs one at a time"
        fi
        # Kani accepts --jobs only together with terse output.
        if [ "$N" -gt 1 ]; then EXTRA=(-j "$N" --output-format terse); fi
    fi
    # macOS bash 3.2: ${arr[@]+"${arr[@]}"} expands to nothing when arr is
    # empty under `set -u`.
    cargo kani -p pecos-core ${EXTRA[@]+"${EXTRA[@]}"} ${1+"$@"}

# =============================================================================
# Dev Workflows
# =============================================================================

# Check local prerequisites before the longer dev workflow
[group('dev')]
dev-preflight: _msvc-bootstrap
    #!/usr/bin/env bash
    set -euo pipefail
    print_llvm_hint() {
        echo "Run: just setup-env"
        echo "Or configure your own LLVM 21.1 install:"
        echo "  cargo run --locked -p pecos-cli -- llvm configure /path/to/llvm"
    }

    if ! LLVM_CHECK_OUTPUT=$({{pecos}} llvm check 2>&1); then
        echo "$LLVM_CHECK_OUTPUT"
        echo ""
        echo "PECOS dev preflight failed: LLVM 21.1 is not ready."
        print_llvm_hint
        exit 1
    fi

    if [ ! -f .cargo/config.toml ] || ! grep -q "LLVM_SYS_211_PREFIX" .cargo/config.toml 2>/dev/null; then
        echo "PECOS dev preflight failed: .cargo/config.toml does not set LLVM_SYS_211_PREFIX."
        print_llvm_hint
        exit 1
    fi

    case "$(uname -s)" in
        MINGW*|MSYS*|CYGWIN*|Windows*) ;;
        *)
            LLVM_DIR=$({{pecos}} llvm find 2>/dev/null || true)
            if [ -n "$LLVM_DIR" ] && [ -x "$LLVM_DIR/bin/llvm-config" ]; then
                LINK_MODE=$("$LLVM_DIR/bin/llvm-config" --shared-mode 2>/dev/null || echo "unknown")
                if [ "$LINK_MODE" != "shared" ]; then
                    echo "PECOS dev preflight failed: LLVM at $LLVM_DIR reports '$LINK_MODE' link mode."
                    echo "Full workspace LLVM tests need shared LLVM 21.1 to avoid high-memory static links."
                    print_llvm_hint
                    exit 1
                fi
            fi
            ;;
    esac
    echo "PECOS dev preflight passed."

# Fast dev cycle: build + test only (lang: all, rust, python, julia)
[group('dev')]
dev lang="all": (validate-dev-lang lang) dev-preflight
    #!/usr/bin/env bash
    set -euo pipefail
    DEV_LANG="{{lang}}"
    case "$DEV_LANG" in
        all)
            just build
            just test debug
            ;;
        rust)
            just rstest debug
            ;;
        python)
            just build
            just pytest
            ;;
        julia)
            just julia-build
            just julia-test
            ;;
        *)
            echo "Unknown language: $DEV_LANG. Use: all, rust, python, julia"
            exit 1
            ;;
    esac

# Pre-PR gate: clean build + test + lint + dependency/security checks
[group('dev')]
check-all: clean (build "release") (test "release") (lint "check") security-check

# Clean build artifacts (or: just clean cache/deps/selene/all/dry-run; multiple OK, e.g. just clean selene deps)
[group('clean')]
clean *target:
    #!/usr/bin/env bash
    set -euo pipefail
    TARGETS="{{target}}"
    ARGS=()
    if [ -n "$TARGETS" ]; then
        for TARGET in $TARGETS; do
            case "$TARGET" in
                cache|deps|selene|all|dry-run) ARGS+=("--$TARGET") ;;
                target=*)
                    VALUE="${TARGET#target=}"
                    echo "Invalid clean target argument: $TARGET"
                    echo "Just variadic arguments are positional. Use: just clean $VALUE"
                    exit 2
                    ;;
                *)
                    echo "Unknown clean target: $TARGET"
                    echo "Supported targets: cache, deps, selene, all, dry-run"
                    exit 2
                    ;;
            esac
        done
    fi
    # macOS bash 3.2: ${arr[@]+"${arr[@]}"} expands to nothing when arr is empty/unset
    # under `set -u` (which otherwise trips on empty @-expansion).
    uv run --frozen python scripts/clean.py ${ARGS[@]+"${ARGS[@]}"}

# =============================================================================
# Documentation
# =============================================================================

# Serve documentation locally (port: default 8000)
[group('docs')]
docs port="8000": (validate-port port)
    uv run --frozen mkdocs serve -a "127.0.0.1:{{port}}"

# Build documentation
[group('docs')]
docs-build:
    uv run --frozen mkdocs build --clean

# Test Python code examples in documentation
[group('docs')]
docs-test:
    uv run --frozen python scripts/docs/generate_doc_tests.py
    uv run --frozen pytest -n auto python/quantum-pecos/tests/docs/generated -v -k "not rust" -m "not slow"

# =============================================================================
# Deps Management (prefer `just setup` or `pecos install <target>`)
# =============================================================================

# Install PECOS-managed LLVM 21.1 where supported
[group('deps')]
install-llvm: _msvc-bootstrap
    {{pecos}} install llvm

# Install CUDA Toolkit
[group('deps')]
install-cuda: _msvc-bootstrap
    {{pecos}} install cuda

# Configure LLVM paths in .cargo/config.toml
[group('deps')]
configure-llvm: _msvc-bootstrap
    {{pecos}} llvm configure

# Check LLVM 21.1 installation status
[group('deps')]
check-llvm: _msvc-bootstrap
    -{{pecos}} llvm check

# Check CUDA installation status
[group('deps')]
check-cuda: _msvc-bootstrap
    -{{pecos}} cuda check

# =============================================================================
# Julia Bindings
# =============================================================================

# Build Julia FFI library (profile: dev/debug, release, native; rustflags: optional)
[group('julia')]
julia-build profile="release" rustflags="": _msvc-bootstrap (validate-profile "julia-build" profile)
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    RUSTFLAGS_ARG="{{rustflags}}"
    case "$RUSTFLAGS_ARG" in
        rustflags=*)
            VALUE="${RUSTFLAGS_ARG#rustflags=}"
            echo "Invalid rustflags argument: $RUSTFLAGS_ARG"
            echo "Just recipe parameters are positional. Use: just julia-build $PROFILE '$VALUE'"
            exit 2
            ;;
    esac
    if [ -n "$RUSTFLAGS_ARG" ]; then
        export RUSTFLAGS="${RUSTFLAGS:-} $RUSTFLAGS_ARG"
    fi
    # The native profile inherits release; -C target-cpu=native is injected here
    # rather than via profile.native.rustflags (which is still unstable in cargo).
    if [ "$PROFILE" = "native" ]; then
        export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
    fi
    case "$PROFILE" in
        native)  cargo build --locked --profile native -p pecos-julia-ffi ;;
        release) cargo build --locked --release -p pecos-julia-ffi ;;
        dev|debug) cargo build --locked -p pecos-julia-ffi ;;
        *) echo "Unknown profile: $PROFILE"; exit 1 ;;
    esac

# Run Julia tests (profile: dev/debug, release, native)
[group('julia')]
julia-test profile="release": (validate-profile "julia-test" profile) (julia-build profile)
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    case "$PROFILE" in
        native) LIB_DIR="$(pwd)/target/native" ;;
        release) LIB_DIR="$(pwd)/target/release" ;;
        dev|debug) LIB_DIR="$(pwd)/target/debug" ;;
    esac
    export PECOS_JULIA_LIB_DIR="$LIB_DIR"
    cd julia/PECOS.jl && julia --project=. -e 'using Pkg; Pkg.instantiate(); include("test/runtests.jl")'

# Format Julia code
[group('julia')]
julia-fmt:
    #!/usr/bin/env bash
    set -euo pipefail
    julia -e 'using Pkg; Pkg.activate(); haskey(Pkg.project().dependencies, "JuliaFormatter") || Pkg.add("JuliaFormatter")'
    cd julia/PECOS.jl && julia -e 'using JuliaFormatter; format("."; verbose=true)'

# Check Julia code formatting
[group('julia')]
julia-fmt-check:
    #!/usr/bin/env bash
    set -euo pipefail
    julia -e 'using Pkg; Pkg.activate(); haskey(Pkg.project().dependencies, "JuliaFormatter") || Pkg.add("JuliaFormatter")'
    cd julia/PECOS.jl && julia -e 'using JuliaFormatter; format("."; verbose=false, overwrite=false) || (println("Run just julia-fmt to fix."); exit(1))'

# Run Aqua.jl quality checks
[group('julia')]
julia-lint: (julia-build "release")
    cd julia/PECOS.jl && julia --project=. test/aqua_tests.jl

# =============================================================================
# Additional Testing
# =============================================================================

# Run performance tests with release build
[group('test')]
pytest-perf: build-release
    uv run --frozen --group numpy-compat pytest -n 1 python/pecos-rslib/tests -m "performance" -v

# Performance tests against the CI test environment built in release mode (nightly CI).
[group('test')]
python-ci-perf: (python-ci-build-test "release")
    uv run --frozen --group numpy-compat pytest -n 1 python/pecos-rslib/tests -m "performance" -v

# Run the slower integration lane (excluded from the default fast lane)
[group('test')]
pytest-slow:
    uv run --frozen pytest -n auto python/quantum-pecos/tests -m "slow"

# Build first with `just build-cuda` and install the CUDA Python packages (see
# docs/user-guide/cuda-setup.md). CI has no GPU: its cuda-python-stub job covers only the
# SDK-free contracts, so run this before merging CUDA changes. It never syncs the
# environment (a manually pinned cuQuantum, as V100 needs, stays as installed), ignores
# PYTEST_ADDOPTS, runs serially, and fails when the GPU stack is unusable or any test
# skips. New CUDA test files must be added to the list in the recipe.
# Run every CUDA execution test (needs an NVIDIA GPU and the cuQuantum SDK)
[group('test')]
pytest-cuda:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run --frozen --no-sync python - <<'PY'
    import sys

    problems = []
    try:
        import pecos_rslib_cuda as cuda

        for probe in ("is_custatevec_usable", "is_cutensornet_usable", "is_cudensitymat_usable"):
            if not getattr(cuda, probe)():
                problems.append(f"pecos_rslib_cuda.{probe}() is False")
    except ImportError as error:
        problems.append(f"pecos_rslib_cuda is not installed ({error})")
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() == 0:
            problems.append("CuPy sees no CUDA device")
    except Exception as error:
        problems.append(f"CuPy is not usable ({error})")
    try:
        import pytket.extensions.cutensornet
    except ImportError as error:
        problems.append(f"pytket-cutensornet is not installed ({error})")
    if problems:
        print("The CUDA test environment is not ready:", *problems, sep="\n  - ")
        print("Run `just build-cuda` and install the CUDA Python packages (docs/user-guide/cuda-setup.md).")
        sys.exit(1)
    PY
    report="$(mktemp)"
    trap 'rm -f "$report"' EXIT
    # Serial (-p no:xdist): parallel workers contend for GPU memory. PYTEST_ADDOPTS is
    # cleared so inherited -k/-m/-n options cannot shrink or parallelize the run. The
    # missing-SDK test belongs to the stub lane and skips by design when the SDK is present.
    env -u PYTEST_ADDOPTS uv run --frozen --no-sync pytest -p no:xdist -p no:cacheprovider -rs --junitxml="$report" \
        python/pecos-rslib-cuda/tests \
        python/quantum-pecos/tests/pecos/integration/state_sim_tests/test_cuda_simulators.py \
        python/quantum-pecos/tests/pecos/integration/state_sim_tests/test_statevec.py \
        python/quantum-pecos/tests/pecos/integration/test_backend_seed_determinism.py \
        python/quantum-pecos/tests/pecos/test_native_extension_import_laziness.py \
        python/quantum-pecos/tests/pecos/unit/test_cuquantum_compat.py \
        python/quantum-pecos/tests/pecos/unit/test_custatevec_state.py \
        python/quantum-pecos/tests/pecos/unit/test_cuda_fork_guard.py \
        python/quantum-pecos/tests/pecos/unit/test_mps_cuda_fork_guard.py \
        python/quantum-pecos/tests/pecos/unit/test_mps_pytket_rxyxy2q.py \
        python/quantum-pecos/tests/pecos/unit/test_quantum_simulator.py \
        --deselect python/pecos-rslib-cuda/tests/test_basic.py::test_constructors_report_missing_sdk
    uv run --frozen --no-sync python - "$report" <<'PY'
    import sys
    import xml.etree.ElementTree as ET

    skipped = sum(int(suite.get("skipped", 0)) for suite in ET.parse(sys.argv[1]).getroot().iter("testsuite"))
    if skipped:
        print(f"{skipped} CUDA test(s) skipped; every CUDA test must run on a GPU machine (see the -rs summary above).")
        sys.exit(1)
    PY




# =============================================================================
# Private / Internal Recipes
# =============================================================================

[private]
validate-profile recipe profile:
    #!/usr/bin/env bash
    set -euo pipefail
    RECIPE="{{recipe}}"
    PROFILE="{{profile}}"
    case "$PROFILE" in
        dev|debug|release|native) ;;
        profile=*)
            VALUE="${PROFILE#profile=}"
            echo "Invalid profile argument: $PROFILE"
            echo "Just recipe parameters are positional. Use: just $RECIPE $VALUE"
            exit 2
            ;;
        *)
            echo "Unknown profile: $PROFILE"
            echo "Supported profiles: dev, debug, release, native"
            exit 2
            ;;
    esac

[private]
validate-test-mode recipe mode:
    #!/usr/bin/env bash
    set -euo pipefail
    RECIPE="{{recipe}}"
    MODE="{{mode}}"
    case "$MODE" in
        dev|debug|release|native) ;;
        mode=*)
            VALUE="${MODE#mode=}"
            echo "Invalid mode argument: $MODE"
            echo "Just recipe parameters are positional. Use: just $RECIPE $VALUE"
            exit 2
            ;;
        *)
            echo "Unknown test mode: $MODE"
            echo "Supported modes: dev, debug, release, native"
            exit 2
            ;;
    esac

[private]
validate-lint-mode mode:
    #!/usr/bin/env bash
    set -euo pipefail
    MODE="{{mode}}"
    case "$MODE" in
        fix|check) ;;
        mode=*)
            VALUE="${MODE#mode=}"
            echo "Invalid mode argument: $MODE"
            echo "Just recipe parameters are positional. Use: just lint $VALUE"
            exit 2
            ;;
        *)
            echo "Unknown lint mode: $MODE"
            echo "Supported modes: fix, check"
            exit 2
            ;;
    esac

[private]
validate-bench-profile recipe profile:
    #!/usr/bin/env bash
    set -euo pipefail
    RECIPE="{{recipe}}"
    PROFILE="{{profile}}"
    case "$PROFILE" in
        release|native) ;;
        profile=*)
            VALUE="${PROFILE#profile=}"
            echo "Invalid benchmark profile argument: $PROFILE"
            echo "Just recipe parameters are positional. Use: just $RECIPE $VALUE"
            exit 2
            ;;
        *)
            echo "Unknown benchmark profile: $PROFILE"
            echo "Supported benchmark profiles: release, native"
            exit 2
            ;;
    esac

[private]
validate-dev-lang lang:
    #!/usr/bin/env bash
    set -euo pipefail
    DEV_LANG="{{lang}}"
    case "$DEV_LANG" in
        all|rust|python|julia) ;;
        lang=*)
            VALUE="${DEV_LANG#lang=}"
            echo "Invalid language argument: $DEV_LANG"
            echo "Just recipe parameters are positional. Use: just dev $VALUE"
            exit 2
            ;;
        *)
            echo "Unknown language: $DEV_LANG"
            echo "Supported languages: all, rust, python, julia"
            exit 2
            ;;
    esac

[private]
validate-port port:
    #!/usr/bin/env bash
    set -euo pipefail
    PORT="{{port}}"
    case "$PORT" in
        port=*)
            VALUE="${PORT#port=}"
            echo "Invalid port argument: $PORT"
            echo "Just recipe parameters are positional. Use: just docs $VALUE"
            exit 2
            ;;
        *) ;;
    esac
    if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
        echo "Invalid docs port: $PORT"
        echo "Port must be an integer from 1 to 65535"
        exit 2
    fi

[private]
setup-quiet:
    #!/usr/bin/env bash
    set -euo pipefail
    {{pecos}} setup --quiet

[private]
ensure-local-build-env: _msvc-bootstrap
    #!/usr/bin/env bash
    set -euo pipefail

    has_llvm_config() {
        [ -f .cargo/config.toml ] && grep -q "LLVM_SYS_211_PREFIX" .cargo/config.toml 2>/dev/null
    }

    if {{pecos}} llvm check >/dev/null 2>&1 && has_llvm_config; then
        exit 0
    fi

    if {{pecos}} llvm find >/dev/null 2>&1; then
        {{pecos}} llvm configure
        exit 0
    fi

    just install-build-llvm

[private]
ensure-ci-build-env: install-build-llvm

[private]
install-build-llvm: _msvc-bootstrap
    #!/usr/bin/env bash
    set -euo pipefail
    LLVM_RELEASE_VERSION="${LLVM_RELEASE_VERSION:-21.1.8}"
    case "${RUNNER_OS:-$(uname -s)}" in
        Linux)
            {{pecos}} llvm ensure --managed --no-configure || bash scripts/ci/install-llvm-21-conda-linux.sh
            {{pecos}} llvm configure
            ;;
        macOS|Darwin)
            if ! command -v brew >/dev/null 2>&1; then
                echo "PECOS-managed LLVM is not available on macOS yet." >&2
                echo "Install Homebrew LLVM 21 or configure your own shared LLVM 21.1:" >&2
                echo "  brew install llvm@21" >&2
                echo "  cargo run --locked -p pecos-cli -- llvm configure /path/to/llvm" >&2
                exit 1
            fi
            HOMEBREW_NO_AUTO_UPDATE=1 brew install llvm@21
            {{pecos}} llvm configure "$(brew --prefix llvm@21)"
            ;;
        Windows*|MINGW*|MSYS*|CYGWIN*)
            LLVM_ENV_ROOT="${USERPROFILE:-$HOME}\\.pecos\\deps\\llvm-21.1"
            LLVM_PREFIX="${LLVM_ENV_ROOT}\\Library"
            powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/ci/install-llvm-21-windows.ps1 -InstallDir "$LLVM_ENV_ROOT" -Version "$LLVM_RELEASE_VERSION"
            {{pecos}} llvm configure "$LLVM_PREFIX"
            ;;
        *)
            {{pecos}} llvm ensure --managed --no-configure
            {{pecos}} llvm configure
            ;;
    esac

# Sync Python deps if incomplete; the extension crates are left to the CLI build
[private]
sync-deps:
    #!/usr/bin/env bash
    set -euo pipefail
    # The extension crates that `pecos python build` installs later in `just
    # build` are excluded here, as the python-ci-sync* recipes do: otherwise uv
    # builds a release wheel of each one that maturin develop then replaces.
    # An exact sync also removes any copy already in the venv, so a wheel from
    # an earlier sync does not survive a `just build`.
    SYNC_ARGS=(
      --project . --all-packages --locked
      --no-install-package pecos-rslib
      --no-install-package pecos-rslib-exp
      --no-install-package pecos-rslib-llvm
    )
    # Include CUDA Python packages (cupy, cuquantum, pytket-cutensornet) when
    # the toolkit is installed AND an NVIDIA GPU is present. Pure Rust users
    # and machines without a GPU skip this -- mirrors `pecos python build`.
    if {{pecos}} cuda check -q 2>/dev/null && nvidia-smi -L 2>/dev/null | grep -q "^GPU "; then
        # Pick the cuda group matching the CUDA major (default cuda13).
        CUDA_GROUP=cuda13
        if nvcc --version 2>/dev/null | grep -qE "release 12[.,]"; then CUDA_GROUP=cuda12; fi
        SYNC_ARGS+=(--group "$CUDA_GROUP")
    fi
    # Quick check: the venv matches uv.lock, which catches a requirement bump
    # that the installed workspace metadata does not list yet, and every
    # installed package has its dependencies, which `pecos python build`
    # refuses at the end. The check is inexact so the extension crates that
    # maturin installed do not count as drift, and it skips the remaining
    # `reinstall-package` entries, which uv always reports as outdated. Those
    # two are only checked for presence, one `uv pip show` each because it
    # succeeds when any one of several names is installed.
    if uv sync "${SYNC_ARGS[@]}" --inexact \
        --no-install-package pecos-rslib-cuda \
        --no-install-package pecos-selene-general-noise \
        --check >/dev/null 2>&1 \
        && uv pip show pecos-rslib-cuda >/dev/null 2>&1 \
        && uv pip show pecos-selene-general-noise >/dev/null 2>&1 \
        && uv pip check >/dev/null 2>&1; then
        exit 0
    fi
    echo "Python deps incomplete, running uv sync..."
    if [ -n "${CUDA_GROUP:-}" ]; then
        echo "CUDA toolkit + NVIDIA GPU detected -- including CUDA Python packages ($CUDA_GROUP)"
    fi
    uv sync "${SYNC_ARGS[@]}"

# The python-ci-sync* recipes install the Python packages and the small standard
# runtime plugin. The main native bindings are listed with `--package` so their dependencies
# land in the environment, but are excluded from installation with
# `--no-install-package`: otherwise uv builds release wheels of each one
# (~20 min on a 4-core runner) that the following `pecos python build`
# step immediately replaces with a debug build.
[group('setup')]
python-ci-sync-test:
    #!/usr/bin/env bash
    set -euo pipefail
    uv sync --locked \
      --group dev \
      --group test \
      --package pecos-rslib \
      --package pecos-rslib-exp \
      --package pecos-rslib-llvm \
      --package quantum-pecos \
      --package pecos-selene-wasm \
      --package pecos-selene-runtime-plugin \
      --no-install-package pecos-rslib \
      --no-install-package pecos-rslib-exp \
      --no-install-package pecos-rslib-llvm

[group('setup')]
python-ci-sync-docs:
    #!/usr/bin/env bash
    set -euo pipefail
    just python-ci-sync-test

[group('setup')]
python-ci-sync-lint:
    #!/usr/bin/env bash
    set -euo pipefail
    uv sync --locked \
      --group dev \
      --group test \
      --no-install-workspace

# Windows MSVC bootstrap: write the correct linker + LIB/INCLUDE into
# .cargo/config.toml (read by cargo *after* it spawns, so it bypasses
# git-bash's link.exe shadowing and LIB mangling). Scoped TOML merge -- it
# only owns [target.x86_64-pc-windows-msvc] and the MSVC [env] keys, leaving
# the LLVM/cuQuantum keys the Rust writers own untouched. Prereq of every
# cargo entrypoint so a fresh checkout / a VS update is picked up. The unix
# variant is a no-op so the dependency is portable. Requires PowerShell 7
# (pwsh) on Windows -- the de facto repo requirement; asserted by the script.
[private]
[windows]
_msvc-bootstrap:
    pwsh -NoProfile -File scripts/win-msvc-bootstrap.ps1

[private]
[unix]
_msvc-bootstrap:
    @true

[private]
build-selene profile="release":
    #!/usr/bin/env bash
    set -euo pipefail
    PROFILE="{{profile}}"
    case "$PROFILE" in
        native)    CARGO_PROFILE_FLAGS=(--profile native); TARGET_DIR="target/native" ;;
        release)   CARGO_PROFILE_FLAGS=(--release);        TARGET_DIR="target/release" ;;
        dev|debug) CARGO_PROFILE_FLAGS=();                 TARGET_DIR="target/debug" ;;
        *) echo "build-selene: unknown profile $PROFILE" >&2; exit 2 ;;
    esac
    # See julia-build for why -C target-cpu=native is injected here.
    if [ "$PROFILE" = "native" ]; then
        export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
    fi
    case "$(uname -s)" in
        Darwin)               LIB_PREFIX="lib"; LIB_EXT="dylib" ;;
        MINGW*|MSYS*|CYGWIN*) LIB_PREFIX="";    LIB_EXT="dll" ;;
        *)                    LIB_PREFIX="lib"; LIB_EXT="so" ;;
    esac
    PLUGIN_DIRS=()
    for DIR in python/selene-plugins/pecos-selene-*/; do
        [ -d "$DIR" ] || continue
        [ -f "$DIR/Cargo.toml" ] || continue
        [ -f "$DIR/pyproject.toml" ] || continue
        PLUGIN_DIRS+=("$DIR")
    done
    # Skip cargo if the cargo output for this profile already exists and no Rust
    # source is newer. We compare against target/<profile>/ (cargo's output) rather
    # than _dist/lib/ (the installed copy) so switching profile correctly triggers
    # a rebuild even when sources are unchanged.
    # macOS bash 3.2: ${arr[@]+"${arr[@]}"} expands to nothing when arr is
    # empty/unset under `set -u` (which otherwise trips on empty @-expansion).
    NEEDS_BUILD=false
    for DIR in ${PLUGIN_DIRS[@]+"${PLUGIN_DIRS[@]}"}; do
        PKG=$(basename "$DIR")
        LIB="$TARGET_DIR/${LIB_PREFIX}${PKG//-/_}.${LIB_EXT}"
        if [ ! -f "$LIB" ]; then
            NEEDS_BUILD=true
            break
        fi
        NEWER=$(find "crates/" "exp/pecos-stab-active/" "$DIR" -name "*.rs" -newer "$LIB" 2>/dev/null | head -1 || true)
        if [ -n "$NEWER" ]; then
            NEEDS_BUILD=true
            break
        fi
    done
    if [ "$NEEDS_BUILD" = true ]; then
        echo "Building Selene plugins ($PROFILE)..."
        CARGO_PKG_ARGS=()
        for DIR in ${PLUGIN_DIRS[@]+"${PLUGIN_DIRS[@]}"}; do
            CARGO_PKG_ARGS+=(-p "$(basename "$DIR")")
        done
        if [ ${#CARGO_PKG_ARGS[@]} -gt 0 ]; then
            cargo build --locked ${CARGO_PROFILE_FLAGS[@]+"${CARGO_PROFILE_FLAGS[@]}"} "${CARGO_PKG_ARGS[@]}"
        fi
    else
        echo "Selene plugins: cargo output up to date ($PROFILE)"
    fi
    echo "Installing Selene plugin libraries ($PROFILE)..."
    {{pecos}} selene install --profile "$PROFILE"
    echo "Selene plugins ready ($PROFILE)"


# Convenience aliases
[private]
build-debug: (build "debug")
[private]
build-release: (build "release")
[private]
build-native: (build "native")

# Move every Python distribution onto a new version, then relock and verify
[group('setup')]
bump-python-version version:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run --frozen python scripts/bump_python_version.py {{version}}
    just lock
    just python-workspace-check

# Move the Julia binding onto a new version, then verify
[group('setup')]
bump-julia-version version:
    #!/usr/bin/env bash
    set -euo pipefail
    uv run --frozen python scripts/bump_julia_version.py {{version}}
    cargo update --offline --manifest-path Cargo.toml -p pecos-julia-ffi
    just julia-version-check
    just rust-workspace-check

# Re-resolve uv lockfiles minimally (no dependency updates), e.g. after a version bump
[group('setup')]
lock:
    uvx uv@{{uv-pin}} lock --project .
    uvx uv@{{uv-pin}} lock --project exp/zlup
    uvx uv@{{uv-pin}} lock --project exp/zluppy

# Regenerate all lockfiles from scratch
[group('setup')]
updatelocks: _msvc-bootstrap
    rm -f uv.lock Cargo.lock exp/zlup/uv.lock exp/zluppy/uv.lock
    uvx uv@{{uv-pin}} lock --project .
    uvx uv@{{uv-pin}} lock --project exp/zlup
    uvx uv@{{uv-pin}} lock --project exp/zluppy
    cargo generate-lockfile

# Install CUDA Python packages (requires CUDA toolkit)
[private]
install-cuda-python: _msvc-bootstrap
    {{pecos}} cuda setup-python

# Validate CUDA installation integrity
[private]
validate-cuda: _msvc-bootstrap
    {{pecos}} cuda validate

# Run Julia examples
[private]
julia-examples: (julia-build "debug")
    #!/usr/bin/env bash
    set -euo pipefail
    if command -v julia >/dev/null 2>&1; then
        export PECOS_JULIA_LIB_DIR="$(pwd)/target/debug"
        cd julia/PECOS.jl && julia --project=. examples/demo.jl
        cd julia/PECOS.jl && julia --project=. examples/basic_usage.jl
    else
        echo "Julia not found."; exit 1
    fi
