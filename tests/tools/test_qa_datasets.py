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
    # J-PCMCI+'s builder leaves out each seed whose dataset breaks the cell's Assumption 3, so on
    # this cell a dataset's seed is not its position.
    cell = qd.jpcmciplus_cpu.CELLS[qd.CONTEXT_CELLS["jpcmciplus_half_m10_t100"]]
    built = qd.load_dataset("jpcmciplus_half_m10_t100", count=3)
    seeds = [ds.seed for ds in built]
    assert seeds != list(range(len(built)))
    for ds in built:
        again = qd.jpcmciplus_cpu.draw(cell, ds.seed)
        assert np.array_equal(again.draw.datasets, ds.data)
        assert not again.draw.breaks_assumption_3
    skipped = set(range(seeds[-1])) - set(seeds)
    assert all(qd.jpcmciplus_cpu.draw(cell, seed).draw.breaks_assumption_3 for seed in skipped)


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


@pytest.mark.parametrize("count", [0, -1])
def test_a_count_below_one_is_refused(count) -> None:
    with pytest.raises(ValueError, match="count must be at least 1"):
        qd.load_dataset("asia_gauss", count=count)
    with pytest.raises(ValueError, match="count must be at least 1"):
        identity.load("cohorts_d14_n2000", count)  # built by the identity check, not qa.datasets


def test_the_dataset_digest_follows_the_data_truth_and_targets_not_the_record() -> None:
    first, second = qd.load_dataset("asia_gauss", count=2)
    digest = identity.dataset_digest
    assert digest(qd.Dataset(first.data, first.truth)) == digest(first)  # no seed and no info
    assert digest(first) != digest(second)
    ds = qd.Dataset(first.data, first.truth, targets=[[0], [1, 2]])
    empty = GraphStructure.from_numpy(np.zeros_like(first.truth.to_numpy()), kind="dag")
    changed = [
        dataclasses.replace(ds, data=np.where(ds.data > 0, ds.data, 0.0)),
        dataclasses.replace(ds, truth=empty),
        dataclasses.replace(ds, targets=[[0], [1, 3]]),
        dataclasses.replace(ds, targets=None),
    ]
    assert len({digest(ds), *map(digest, changed)}) == 1 + len(changed)


def test_a_graph_enters_the_digest_as_its_kind_marks_and_node_types() -> None:
    (first,) = qd.load_dataset("asia_gauss", count=1)
    truth = first.truth
    labels = tuple(f"v{i}" for i in range(truth.n_nodes))
    relabeled = GraphStructure.from_numpy(truth.to_numpy(), kind=truth.kind, labels=labels)
    assert relabeled.labels != truth.labels
    ds = qd.Dataset(first.data, truth)
    assert identity.dataset_digest(ds) == identity.dataset_digest(
        dataclasses.replace(ds, truth=relabeled)
    )


def test_another_truth_enters_the_digest_as_its_field_values() -> None:
    # A renamed class or field leaves the digest unchanged; a changed value changes it.
    @dataclasses.dataclass(frozen=True)
    class Links:
        weights: np.ndarray

    @dataclasses.dataclass(frozen=True)
    class Coefficients:
        values: np.ndarray

    x, w = np.zeros((5, 2)), np.arange(4.0).reshape(2, 2)

    def digest(truth: object) -> str:
        return identity.dataset_digest(qd.Dataset(x, truth))

    assert digest(Links(w)) == digest(Coefficients(w)) != digest(Links(w + 1))


def test_a_compare_fails_on_changed_data_only_when_both_manifests_record_it(capsys) -> None:
    row = {"method": "PC", "dataset": "asia_gauss", "seed": 0, "permutation": 0, "workers": 1}
    row |= {"hash": "h", "graph_hash": "g"}
    before = {"header": {}, "rows": [row], "datasets": {"asia_gauss 0": "a"}}
    after = {"header": {}, "rows": [row], "datasets": {"asia_gauss 0": "b"}}
    assert identity.compare(before, after) == 1
    assert "data or truth differs: asia_gauss 0" in capsys.readouterr().out
    assert identity.compare({k: v for k, v in before.items() if k != "datasets"}, after) == 0


def test_the_manifest_records_each_datasets_digest(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(identity, "run", lambda *args: ([], []))  # no fits
    path = tmp_path / "manifest.json"
    assert identity.main(["CALM", "--count", "2", "-o", str(path)]) == 0
    manifest = json.loads(path.read_text())
    assert manifest["header"]["corpus"]["count"] == 2
    assert manifest["datasets"] == {
        f"{dataset} {position}": identity.dataset_digest(ds)
        for dataset in identity.datasets("CALM")
        for position, ds in enumerate(identity.load(dataset, 2))
    }


def test_no_seeds_build_no_dataset() -> None:
    assert qd.pair_datasets("anm_pair", 50, seeds=range(0)) == ()
