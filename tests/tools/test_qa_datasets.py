"""The datasets of the quality gate and the identity check load by name and configuration or by id,
build the first ``count`` only, and keep every recorded id."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from andrey import GraphStructure
from qa import datasets as qd
from qa import identity
from qa import quality_gate as qg

#: The kind of truth each type of truth holds, as ``DatasetInfo.truth_kind`` names it.
TRUTH_KINDS = {
    "TemporalStructure": "lag_links",
    "WindowGraph": "window_graph",
    "CoefficientStack": "coefficients",
    "RegimeSeries": "regimes",
    "ndarray": "lagged_edges",
}


def _truth_kind(truth: object) -> str | None:
    if truth is None:
        return None
    if isinstance(truth, GraphStructure):
        return truth.kind
    return TRUTH_KINDS[type(truth).__name__]


def _same(a: qd.Dataset, b: qd.Dataset) -> bool:
    return identity.dataset_digest(a) == identity.dataset_digest(b) and a.seed == b.seed


def test_every_recorded_id_loads_by_id_and_by_name_and_configuration() -> None:
    recorded = {d for cells in qg.recorded()["baselines"].values() for d in cells}
    assert recorded <= set(qd.IDS)
    assert {d for spec in qg.CHECKS.values() for d in spec.datasets} == set(qd.IDS)
    for dataset_id, (name, config) in qd.IDS.items():
        assert dataset_id == (f"{name}_{config}" if config else name)
        assert config is None or config in qd.dataset_info(name).configs


def test_each_info_names_the_truth_its_datasets_hold() -> None:
    for dataset_id, (name, _) in qd.IDS.items():
        if name == "sachs":  # a download; andrey.data's tests check its info
            continue
        (first,) = qd.load_dataset(dataset_id, count=1)
        assert first.info is qd.dataset_info(name) and first.info.name == name
        assert _truth_kind(first.truth) == first.info.truth_kind, dataset_id
        assert first.seed is not None and first.info.kind in ("generated", "published_network")


def test_an_id_and_its_name_and_configuration_are_one_load() -> None:
    by_id = qd.load_dataset("linear_gauss_er_d20", count=2)
    assert qd.load_dataset("linear_gauss_er", "d20", count=2) is by_id
    assert qd.load_dataset("linear_gauss_er", count=2) is by_id  # the default configuration
    assert qd.load_dataset("linear_gauss_er", d=20, n=1000, count=2) is by_id
    assert [ds.seed for ds in by_id] == [0, 1]


@pytest.mark.parametrize(
    "dataset_id", ["asia_gauss", "camuv_paper_d14_n1000", "jpcmciplus_all_m10_t100"]
)
def test_count_builds_the_first_datasets_of_the_full_load(dataset_id) -> None:
    every = qd.load_dataset(dataset_id)
    first = qd.load_dataset(dataset_id, count=3)
    assert len(every) == len(qd.SEEDS) and len(first) == 3
    assert all(_same(a, b) for a, b in zip(first, every[:3], strict=True))


def test_a_skipped_seed_is_recorded() -> None:
    # J-PCMCI+'s builder leaves out the seeds whose datasets break the cell's assumption.
    seeds = [ds.seed for ds in qd.load_dataset("jpcmciplus_all_m10_t100")]
    assert seeds == sorted(set(seeds)) and seeds[-1] >= len(seeds) - 1


def test_parameters_set_or_override_a_configuration() -> None:
    (small,) = qd.load_dataset("linear_gauss_er", d=5, n=50, count=1)
    assert small.data.shape == (50, 5) and small.truth.n_nodes == 5
    (fewer_rows,) = qd.load_dataset("linear_gauss_er", "d20", n=30, count=1)
    assert fewer_rows.data.shape == (30, 20)
    (larger,) = identity.load("anm_er_n300_d4", 1)
    assert larger.data.shape == (300, 4)


def test_dataset_info_builds_no_dataset(monkeypatch) -> None:
    def refuse(**_params):
        raise AssertionError("built a dataset")

    entry = qd.DATASETS["linear_gauss_er"]
    monkeypatch.setitem(qd.DATASETS, "linear_gauss_er", dataclasses.replace(entry, build=refuse))
    info = qd.dataset_info("linear_gauss_er_d50")
    assert info is entry.info and list(info.configs)[:2] == ["d20", "d50"]
    assert info.configs["d50"] == {"d": 50, "n": 2500}
    assert set(qd.list_datasets()) == set(qd.DATASETS)


def test_an_unknown_name_or_configuration_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown dataset 'nope'"):
        qd.load_dataset("nope")
    with pytest.raises(ValueError, match="no configuration 'd7'"):
        qd.load_dataset("linear_gauss_er", "d7")


def test_the_dataset_digest_follows_the_content_not_the_record() -> None:
    first, second = qd.load_dataset("asia_gauss", count=2)
    bare = qd.Dataset(first.data, first.truth)
    assert identity.dataset_digest(bare) == identity.dataset_digest(first)
    assert identity.dataset_digest(first) != identity.dataset_digest(second)
    changed = dataclasses.replace(first, data=np.where(first.data > 0, first.data, 0.0))
    assert identity.dataset_digest(changed) != identity.dataset_digest(first)


def test_a_compare_fails_on_changed_data_only_when_both_manifests_record_it(capsys) -> None:
    row = {"method": "PC", "dataset": "asia_gauss", "seed": 0, "permutation": 0, "workers": 1}
    row |= {"hash": "h", "graph_hash": "g"}
    before = {"header": {}, "rows": [row], "datasets": {"asia_gauss 0": "a"}}
    after = {"header": {}, "rows": [row], "datasets": {"asia_gauss 0": "b"}}
    assert identity.compare(before, after) == 1
    assert "data or truth differs: asia_gauss 0" in capsys.readouterr().out
    assert identity.compare({k: v for k, v in before.items() if k != "datasets"}, after) == 0


def test_the_manifest_records_the_dataset_digests(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    identity.write(path, {"corpus": {}}, [], {"asia_gauss 0": "a", "asia_gauss 1": "b"})
    assert json.loads(path.read_text())["datasets"] == {"asia_gauss 0": "a", "asia_gauss 1": "b"}
    digests = identity.dataset_digests(["CALM"], 1)
    assert set(digests) == {f"{d} 0" for d in identity.datasets("CALM")}
