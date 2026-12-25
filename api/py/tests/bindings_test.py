import re
from pathlib import Path

import pytest
import tract
from tract.bindings import lib


def test_every_called_symbol_is_exported():
    package = Path(tract.__file__).parent
    called = set()
    for source in package.glob("*.py"):
        called.update(re.findall(r"\blib\.(tract_\w+)", source.read_text()))
    assert called
    missing = sorted(name for name in called if not hasattr(lib, name))
    assert missing == []


def test_panic_is_reported_as_an_error(tmp_path):
    (tmp_path / "graph.nnef").write_text(
        "version 1.0;\ngraph copy(x) -> (y) { x = external<scalar>(shape = [1]); y = copy(x); }\n"
    )
    model = tract.nnef().load(tmp_path)
    with pytest.raises(tract.TractError, match="tract panicked.*divide by zero"):
        model.parse_fact("1/0,f32")
