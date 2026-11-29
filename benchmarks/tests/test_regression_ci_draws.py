"""The GCM, wGCM, and PCM draws: the cells, the designs, the seeds, and the tables."""

from __future__ import annotations

import json

import numpy as np
import regression_ci_draws as ci


def test_the_cells_hold_the_campaigns_power_and_level_designs():
    power = [name for name in ci.CELLS if name[:2] in ("g-", "w-")]
    assert len(power) == 8 + 12 + 1
    assert len({cell.tag for cell in ci.CELLS.values()}) == len(ci.CELLS)
    assert {ci.CELLS[n].draws for n in power if n.startswith("g-")} == {200}
    assert {ci.CELLS[n].draws for n in power if n.startswith("w-") and "null" not in n} == {100}
    assert ci.CELLS["w-10DNon-null-400"].draws == 200
    assert ci.CELLS["g-a2-alt-200"].arms == ("r_gcm", "gcm", "kci")
    assert ci.CELLS["w-1D-c1_0-400"].arms == ("r_wgcm", "est", "fix", "gcm")
    assert ci.CELLS["n62-10000"].arms == ("forest", "linear")


def test_a_draw_depends_on_its_cell_and_number_only():
    cell = ci.CELLS["g-a2-alt-200"]
    assert np.array_equal(ci.draw(cell, 3), ci.draw(cell, 3))
    assert not np.array_equal(ci.draw(cell, 3), ci.draw(cell, 4))
    assert not np.array_equal(ci.draw(cell, 3), ci.draw(ci.CELLS["g-a4-alt-200"], 3))
    shapes = {"g-a2-alt-200": (200, 3), "g-biv-alt-400": (400, 4), "w-1D-c1_0-400": (400, 3),
              "w-10DAdd-c1_0-400": (400, 12), "n61-250": (250, 9)}  # fmt: skip
    for name, shape in shapes.items():
        assert ci.draw(ci.CELLS[name], 0).shape == shape


def test_an_alternative_adds_a_fifth_of_x_to_y_on_the_null_draw():
    null = ci.generate_conditional("gcm a4 0", 50, np.random.default_rng(1))
    alt = ci.generate_conditional("gcm a4 1", 50, np.random.default_rng(1))
    assert np.array_equal(alt[:, 0], null[:, 0]) and np.array_equal(alt[:, 2:], null[:, 2:])
    assert np.allclose(alt[:, 1], null[:, 1] + 0.2 * null[:, 0])
    power = ci.generate_conditional("w 1D 0.5 0.5 1 0", 50, np.random.default_rng(1))
    level = ci.generate_conditional("w 1D 0.5 0.5", 50, np.random.default_rng(1))
    assert not np.allclose(power[:, 1], level[:, 1]) and np.array_equal(power[:, 0], level[:, 0])


def test_the_grid_cell_walks_the_sixteen_points_of_figure_3():
    cell = ci.CELLS["l-1Dg-200"]
    assert len(set(ci.GRID)) == 16
    assert not np.array_equal(ci.draw(cell, 0)[:, 1], ci.draw(cell, 1)[:, 1])
    assert ci.draw(cell, 0).shape == (200, 3)


def test_andrey_arms_answer_the_draw_and_name_their_fields():
    data = ci.draw(ci.CELLS["g-a2-alt-200"], 0)
    record = ci.andrey_arms(ci.CELLS["g-a2-alt-200"], data, 0, ("kci",))
    assert 0 <= record["a_kci"] <= 1 and record["a_kci_secs"] >= 0
    small = ci.generate_pcm("n61", 60, np.random.default_rng(0))
    record = ci.andrey_arms(ci.CELLS["n61-250"], small, 0, ("linear",))
    assert len(record["linear:T"]) == 6 and 0 <= record["linear:6"] <= 1 and "linear:secs" in record


def test_the_tables_pair_andrey_with_the_reference(tmp_path, capsys):
    rows = [{"cell": "g-a2-alt-200", "rep": r, "n": 200, "R_r_gcm": 0.01 if r < 8 else 0.5,
             "R_secs": 1.0, "a_gcm": 0.01 if r < 9 else 0.5, "a_gcm_secs": 2.0} for r in range(10)]  # fmt: skip
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ci.summarize(tmp_path)
    printed = capsys.readouterr().out
    assert "| g-a2-alt-200 | a_gcm | 10 | 0.900 | 2 |" in printed
    assert "| g-a2-alt-200 | a_gcm | R_r_gcm | 10 | +0.100 [" in printed
