# Copyright 2026 The PECOS Developers
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.

"""PECOS Mast plugin for Selene."""

import operator
import platform
from dataclasses import dataclass
from pathlib import Path

from selene_core import Simulator


@dataclass
class MastPlugin(Simulator):
    """PECOS Mast (stabilizer+MPS) simulator plugin for Selene.

    This plugin provides a Mast (stabilizer+MPS) simulator backend for Selene using a
    magic state injection decomposition. Clifford gates are applied efficiently,
    while bond dimension stays bounded for Clifford+T circuits.

    Cost is polynomial in qubits and Clifford gates, exponential in the number
    of RZ gates applied.

    Parameters
    ----------
    random_seed : int, optional
        Seed for the random number generator. If not provided, the seed
        will be determined by Selene's shot management.
    max_non_clifford : int, optional
        Non-negative number of magic-state injection slots per shot. The Rust
        plugin defaults to 100 when this is unset.
    """

    random_seed: int | None = None
    max_non_clifford: int | None = None

    def __post_init__(self) -> None:
        """Validate the optional per-shot injection capacity."""
        capacity = self.max_non_clifford
        if capacity is None:
            return
        msg = f"max_non_clifford must be an integer, got {capacity!r}"
        if isinstance(capacity, bool):
            raise TypeError(msg)
        try:
            # operator.index accepts int subclasses and NumPy integers, but not floats or strings.
            capacity = operator.index(capacity)
        except TypeError:
            raise TypeError(msg) from None
        if capacity < 0:
            msg = f"max_non_clifford must be non-negative, got {capacity!r}"
            raise ValueError(msg)
        self.max_non_clifford = capacity

    def get_init_args(self) -> list[str]:
        """Return the initialization arguments for the Rust plugin.

        Returns:
        -------
        list[str]
            The injection capacity as a single argument, or an empty list
            to use the plugin default of 100.
        """
        return [] if self.max_non_clifford is None else [str(self.max_non_clifford)]

    @property
    def library_file(self) -> Path:
        """Return the path to the compiled Rust library.

        Returns:
        -------
        Path
            Path to the shared library file.

        Raises:
        ------
        FileNotFoundError
            If no matching library file is found.
        """
        libdir = Path(__file__).parent / "_dist" / "lib"

        # Platform-specific library naming
        system = platform.system().lower()
        if system == "darwin":
            patterns = ["libpecos_selene_mast*.dylib"]
        elif system == "windows":
            patterns = ["pecos_selene_mast*.dll", "pecos_selene_mast*.pyd"]
        else:  # Linux and others
            patterns = ["libpecos_selene_mast*.so"]

        for pattern in patterns:
            matches = list(libdir.glob(pattern))
            if matches:
                return matches[0]

        msg = f"Could not find PECOS Mast library in {libdir}"
        raise FileNotFoundError(msg)
