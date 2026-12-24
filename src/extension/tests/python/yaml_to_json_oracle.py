#!/usr/bin/env python3
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""AST oracle of the legacy YAML front-end test (GA-3 / G-GA-2).

Prints the AST tools/yaml_to_json.py would write for a .yaml pipeline config: yaml.safe_load() -> canonical JSON on
stdout. The C++ test compares it with the AST legacy_yaml_loader produces, after normalising both the same way.

  yaml_to_json_oracle.py FIXTURE.yaml

Exit code 2 with a message on stderr means PyYAML is not installed: the caller then skips the parity test instead of
failing (the oracle is a test-only dependency, not a build requirement).
"""

import json
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - reported to the caller, which decides to skip
    print("PyYAML is not installed", file=sys.stderr)
    sys.exit(2)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: yaml_to_json_oracle.py FIXTURE.yaml", file=sys.stderr)
        return 1
    data = yaml.safe_load(Path(sys.argv[1]).read_text())
    # The same call tools/yaml_to_json.py makes, so the oracle can never drift from the migration tool.
    sys.stdout.write(json.dumps(data, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
