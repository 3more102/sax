from copy import deepcopy
from typing import Any

import pytest

from sax.netlists import rename_instances


def _netlist(*, use_nets: bool) -> dict[str, Any]:
    net = {
        "instances": {
            "a": {"component": "attenuator", "settings": {"gain": 0.5}},
            "b": {"component": "attenuator", "settings": {"gain": 0.75}},
        },
        "ports": {"in": "a,i", "out": "b,o"},
        "placements": {"a": {"x": 0}, "b": {"x": 1}},
    }
    if use_nets:
        net["nets"] = [{"p1": "a,o", "p2": "b,i", "name": "link"}]
    else:
        net["connections"] = {"a,o": "b,i"}
    return net


@pytest.mark.parametrize("use_nets", [False, True])
@pytest.mark.parametrize("mapping", [{"a": "b"}, {"b": "a"}])
def test_instance_rename_rejects_unchanged_name_collision(
    *, use_nets: bool, mapping: dict[str, str]
) -> None:
    net = _netlist(use_nets=use_nets)
    original = deepcopy(net)
    with pytest.raises(ValueError, match="Duplicate"):
        rename_instances(net, mapping)
    assert net == original


@pytest.mark.parametrize("use_nets", [False, True])
def test_instance_rename_allows_swap(*, use_nets: bool) -> None:
    net = _netlist(use_nets=use_nets)
    original = deepcopy(net)
    renamed = rename_instances(net, {"a": "b", "b": "a"})
    assert renamed["instances"]["a"] == net["instances"]["b"]
    assert renamed["instances"]["b"] == net["instances"]["a"]
    assert renamed["placements"]["a"]["x"] == 1
    assert renamed["ports"] == {"in": "b,i", "out": "a,o"}
    if use_nets:
        assert renamed["nets"][0] == {"p1": "b,o", "p2": "a,i", "name": "link"}
    else:
        assert renamed["connections"] == {"b,o": "a,i"}
    assert net == original


def test_recursive_instance_rename_rejects_collision_in_child() -> None:
    rec = {
        "top_level": {
            "instances": {"cell": {"component": "child"}},
            "ports": {"in": "cell,in", "out": "cell,out"},
        },
        "child": _netlist(use_nets=True),
    }
    original = deepcopy(rec)
    with pytest.raises(ValueError, match="Duplicate"):
        rename_instances(rec, {"a": "b"})
    assert rec == original
