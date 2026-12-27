---
name: upgrading
description: What to change in your code when you upgrade Andrey, with the common calls before and
  after each release that renames arguments or changes defaults.
meta:
  type: guide
---

# Upgrading

Andrey is in alpha, so a release may rename an argument or change a default. A call that passes a
former name fails as it does for any unknown argument, and the error gives the current name and the
release that renamed it. The [changelog](../changelog.md) lists each release's renamed arguments,
changed defaults, and changed outputs under **Breaking**. A former name that still works for one
release warns with an `andrey.DeprecatedArgumentWarning` instead, and the changelog lists it under
**Deprecated**.

## From 0.21 to 0.22

### `andrey.viz.draw` is now `andrey.viz.plot`

Replace `andrey.viz.draw` with `andrey.viz.plot`; the arguments and the SVG are unchanged. `draw`
still works in 0.22 with an `andrey.DeprecatedArgumentWarning` and is removed in 0.23.0.

```python
# 0.21
svg = andrey.viz.draw(out.structure)
# 0.22
svg = andrey.viz.plot(out.structure)
```

### The default on mixed data in nine methods

When some of your columns are categorical and some continuous, `indep_test=None` now picks
`"degen_gauss"`, not `"cond_gauss"`, in `iamb`, `inter_iamb`, `mmhc`, `rsmax2`, `igsp`, `ut_igsp`,
`pcmci`, `pcmciplus`, and `lpcmci`, and so does `score_func=None` in `mmhc` and `rsmax2`. Results on
such data can change. Name the former option to keep it, in `mmhc` and `rsmax2` as both the test and
the score:

```python
# 0.21
out = andrey.pcmci(df)  # cond_gauss when some columns are categorical
out = andrey.mmhc(df)
# 0.22
out = andrey.pcmci(df)  # degen_gauss when some columns are categorical
out = andrey.pcmci(df, indep_test="cond_gauss")
out = andrey.mmhc(df, indep_test="cond_gauss", score_func="cond_gauss")
```

In `mmhc` and `rsmax2`, `"cond_gauss"` is supported; in the others it is experimental, so a call
that names it warns once.
[Tests and scores for mixed data](../api.md#tests-and-scores-for-mixed-data) says why.

### Two unused names

`andrey.core.orient.orient_colliders` and `andrey.data.missingness.MECHANISMS` still work in 0.22
with an `andrey.DeprecatedArgumentWarning` and are removed in 0.23.0. Replace the function with
`andrey.constraint.pc.orient_colliders`, which `pc` uses; it also takes the pairs' p-values, which
decide between conflicting colliders.

### Renames in `andrey.data`

`missingness.draw` and `soft(weights="redraw")` still work in 0.22 with an
`andrey.DeprecatedArgumentWarning` and will be removed in 0.23. Custom `Noise` and `Functional`
override methods have new names. A subclass that still defines an old name raises `TypeError`
because the old name is no longer called:

```python
# 0.21
class Positive(data.functional.Linear):
    def draw_weights(self, dag, rng):
        return np.abs(super().draw_weights(dag, rng))
# 0.22
class Positive(data.functional.Linear):
    def sample_weights(self, dag, rng):
        return np.abs(super().sample_weights(dag, rng))
```

| Old name | New name |
| --- | --- |
| `andrey.data.missingness.draw` | `andrey.data.missingness.generate` |
| `soft(weights="redraw")` | `soft(weights="new")` |
| `Noise.draw`, `Noise.draw_scales` | `Noise.sample`, `Noise.sample_scales` |
| `Functional.draw_weights`, `Functional.draw_scale_weights` | `Functional.sample_weights`, `Functional.sample_scale_weights` |
| `Linear.draw_unitless` | `Linear.sample_unitless` |
| `andrey.data.temporal.draw_lag_stack`, `draw_autocorrelated_stack` | `sample_lag_stack`, `sample_autocorrelated_stack` |

## From 0.19 to 0.20

### Ensembles of datasets

`andrey.data.generate` and `andrey.data.Ensemble` are gone: they warned with
`andrey.DeprecatedArgumentWarning` from 0.15, and `andrey.data` no longer has either name. A loop
over `SCM.sample` generates the same datasets:

```python
# 0.19
datasets = data.generate(data.Ensemble(scms=scms, seeds=range(10), n=500))
# 0.20
datasets = [scm.sample(n=500, seed=seed) for scm in scms for seed in range(10)]
```

### The collider rule of PC and FCI

`pc` and `fci` decide the colliders of an unshielded triple with `collider_rule="majority"`, where
0.19 used `"sepsets"`. Their graphs can differ, and `metadata["ambiguous_triples"]` is now present.
`cdnod`, `gfci`, `boss_fci`, `grasp_fci`, and `fci_jci` keep `"sepsets"`. To get the former graphs,
pass the former value:

```python
# 0.19
out = andrey.pc(data)
# 0.20
out = andrey.pc(data, collider_rule="sepsets")
```

### The weight threshold of `calm`

`calm` keeps an edge wherever its gate reaches `gate_threshold`, with `w_threshold=0.0`, the value of
the paper and the authors' code, where 0.19 used 0.3. Its graphs can keep more edges, with
`missing="em"` and on complete data. To get the former graphs, pass the former value:

```python
# 0.19
out = andrey.calm(data)
# 0.20
out = andrey.calm(data, w_threshold=0.3)
```

### The defaults of `rsmax2`

`rsmax2` restricts with `restrict="iamb"` and maximizes with `maximize="tabu"`, where 0.19 used
`"mmpc"` and `"hc"`. Its graphs can differ. The restrict phase of `"iamb"` reads the data alone, so
`knowledge` reaches only the score search, which still honors it. To get the former graphs,
pass the former values, which are also `mmhc`:

```python
# 0.19
out = andrey.rsmax2(data)
# 0.20
out = andrey.rsmax2(data, restrict="mmpc", maximize="hc")  # the same as andrey.mmhc(data)
```

### The invariance test of `igsp` and `ut_igsp`

`igsp` and `ut_igsp` raise `ValueError` for `invariance_test="indicator"` with `indep_test="fisherz"`
or `"student_t"`: a partial-correlation test against an environment indicator sees only a shift of a
variable's mean, where `"gaussian"` also sees a change of its noise variance or of its weights. Pass
`"gaussian"`, or leave `invariance_test` out, which picks it under these two tests. `"indicator"`
stays for the categorical, mixed-data, and nonlinear tests.

```python
# 0.19
out = andrey.igsp(data, env, targets=targets, invariance_test="indicator")
# 0.20
out = andrey.igsp(data, env, targets=targets, invariance_test="gaussian")  # or leave it out
```

### Former names from 0.19

`exact_search` no longer takes `search_method="dp"`: the dynamic program returned the same DAG as
A*, the default. A call that passes `"dp"` raises `ValueError`, and the message says it was removed
in 0.20.0. Leave `search_method` out, or pass `"astar"`.

| Method | Former name | Name now |
| --- | --- | --- |
| `exact_search` | `search_method="dp"` | none: A* is the only search, and it returns the same DAG |

## From 0.14 to 0.15

### Former names from 0.12 and 0.14

The former names that 0.12 and 0.14 kept with a warning stopped working in 0.15. A call that passes
one raises `TypeError`, as it does for any argument the method does not take, and the message gives
the current name and the release that renamed it:

```text
cdnod() got an unexpected keyword argument 'domain_index'; it was renamed `env` in 0.14.0
```

`collider_rule="none"` raises `ValueError`, which lists the rules that work and gives the current
one. `andrey run` and `andrey bootstrap` refuse the former `key=value` names and the
`--domain-index` and `--interventions` flags the same way. The table gives the current name of
each:

| Method | Former name | Name now |
| --- | --- | --- |
| `cdnod` | `domain_index` (`--domain-index`) | `env` (`--env`) |
| `gies` | `interventions` (`--interventions`) | `targets` (`--env` with `targets=`) |
| `grasp` | `depth` | `grasp_depth` |
| `pcmci` | `pc_alpha` | `pc1_alpha` |
| `pcmciplus` | `collider_rule="none"` | `collider_rule="sepsets"` |
| `granger` | `cv` | none: `alpha` sets the level of the test of each link |
| `pc`, `fci`, `gfci`, `cdnod`, `iamb`, `inter_iamb`, `mmpc`, `mmhc`, `rsmax2`, `ges`, `gies`, `xges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp`, `pcmci`, `pcmciplus`, `lpcmci` | `max_categories` | none: declare the categorical columns with `categorical` or a column type |

The other former names are gone too:

- `gies` raises `ValueError` for a 0/1 matrix as its second argument, `env`: pass the matrix as
  `targets`.
- `andrey.bootstrap` raises `TypeError` for `n_boot`, and `andrey bootstrap` refuses `--n-boot`:
  pass `n_resamples` (`--n-resamples`), and read a result's `n_resamples`, not `n_boot`.
- `andrey.config` refuses `num_workers`, as an argument and as a setting: use `n_jobs`.
- Andrey no longer reads `ANDREY_NUM_WORKERS`: set `ANDREY_N_JOBS`.

## From 0.13 to 0.14

Andrey 0.14.0 names each row's environment `env` in both `cdnod` and `gies`, and `gies` takes the
variables intervened on in each environment as `targets`. A former name in the table worked in
0.14, with an `andrey.DeprecatedArgumentWarning`, and stopped working in 0.15:

| Method | Former name | Name now |
| --- | --- | --- |
| `cdnod` | `domain_index` (`--domain-index`) | `env` (`--env`) |
| `gies` | `interventions` (`--interventions`), or the 0/1 matrix as the second argument | `targets`, with `env` (`--env` and `targets=`) |

```python
# 0.13
out = andrey.cdnod(data, domain_index=index)
out = andrey.gies(data, intervened)  # a 0/1 matrix shaped like data
out = andrey.gies(data, interventions=intervened)

# 0.14
out = andrey.cdnod(data, env=index)
out = andrey.gies(data, targets=intervened)  # the same matrix, now one form of targets
out = andrey.gies(data, env, targets={"observed": [], "knockout": ["x"]})
```

`env` holds one label per row, text or numbers, or names a column of a DataFrame `data`, which is
then not a variable. `targets` maps each label of `env` to its intervened variables, `[]` for an
observational environment, or names a column that gives each row's variables. On the command
line, `--env` names a column of `--data` or a file, and `targets=` takes a JSON object, inline or
as a file, such as `targets='{"0": [], "1": ["x"]}'`.

## From 0.11 to 0.12

Andrey 0.12.0 renames the arguments below, reads a column's type only from what you declare, and
removes the former names that 0.11 kept for one release. A former name in the table worked in 0.12
to 0.14, with an `andrey.DeprecatedArgumentWarning`, and stopped working in 0.15:

| Method | Former name | Name now |
| --- | --- | --- |
| `grasp` | `depth` | `grasp_depth` |
| `pcmci` | `pc_alpha` | `pc1_alpha` |
| `pcmciplus` | `collider_rule="none"` | `collider_rule="sepsets"` |
| `andrey.bootstrap` | `n_boot` (`--n-boot`) | `n_resamples` (`--n-resamples`) |
| `andrey.config` | `num_workers` | `n_jobs` |
| environment | `ANDREY_NUM_WORKERS` | `ANDREY_N_JOBS` |
| every method with `categorical` | `max_categories` | none: ignored; declare the column types |
| `granger` | `cv` | none: ignored; `alpha` sets the level of the test of each link |

```python
# 0.11
out = andrey.grasp(data, depth=2)
out = andrey.pcmci(series, pc_alpha=0.1)
with andrey.config(num_workers=8):
    boot = andrey.bootstrap(andrey.pc, data, n_boot=200)

# 0.12
out = andrey.grasp(data, grasp_depth=2)
out = andrey.pcmci(series, pc1_alpha=0.1)
with andrey.config(n_jobs=8):
    boot = andrey.bootstrap(andrey.pc, data, n_resamples=200)
```

`granger` no longer fits a cross-validated lasso. It fits each variable on the past `tau_max` steps
of every variable by least squares and returns the lagged links whose coefficient has a
Benjamini-Hochberg adjusted p-value of at most `alpha`, 0.05 by default, over all the links
(`fdr_method="fdr_bh"`; `"none"` tests each link at `alpha`); `metadata["p_values"]` holds the
adjusted p-values. `cv` was ignored, with the warning, until 0.15.

`pcmci` keeps a link when its Benjamini-Hochberg adjusted p-value over all the links is at most
`alpha` (`fdr_method="fdr_bh"`, the default), so it returns fewer links than in 0.11, mostly the
false ones. `fdr_method="none"` returns the links of 0.11.

A bootstrap result counts its fits as `n_resamples` too: `BootstrapOutput.n_boot` worked, with the
warning, until 0.15, and the key `bootstrap.n_boot` of `andrey bootstrap --json` became
`bootstrap.n_resamples`, with no former name.

### Former names from 0.10

The former names that 0.11 kept for one release stopped working in 0.12. A call that passes one
raises `TypeError`, as it does for any argument the method does not take, such as
`andrey.ges(data, lambda_value=2.0)`, and the message gives the current name:

```text
pcmciplus() got an unexpected keyword argument 'pc_alpha'; it was renamed `alpha` in 0.11.0
```

A former score name, such as `"local_score_BIC"`, raises `ValueError`, which lists the scores that
work and gives the current one. `andrey run` and `andrey bootstrap` refuse the former
`--data-groups` and `--data-list` flags, which are `--data` now, and the former `key=value` names
the same way. The table gives the current name of each, and the section From 0.10 to 0.11 below
shows the common calls:

| Method | Former name | Name now |
| --- | --- | --- |
| `ica_lingam` | `random_state` | `seed` |
| `direct_lingam`, `multi_group_direct_lingam` | `random_state` | none: it set nothing |
| `pcmci` | `alpha_level` | `alpha` |
| `pcmciplus`, `lpcmci` | `pc_alpha` | `alpha` |
| `rcd` | `ind_alpha` | `alpha` |
| `calm` | `alpha` | `screen_alpha` |
| `gfci`, `ges`, `gies`, `xges`, `hc`, `tabu`, `boss`, `grasp` | `lambda_value` | `penalty_discount` |
| `gfci`, `ges`, `xges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp` | `score_func="local_score_BIC"` | `score_func="bic"` |
| `gfci`, `ges`, `xges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp` | `score_func="local_score_BIC_from_cov"` | `score_func="bic"` |
| `gfci`, `ges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp` | `score_func="local_score_BIC_categorical"` | `score_func="discrete_bic"` |
| `gfci`, `ges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp` | `score_func="local_score_BDeu"` | `score_func="bdeu"` |
| `gfci`, `ges`, `hc`, `exact_search`, `boss`, `grasp` | `score_func="local_score_cond_gauss"` | `score_func="cond_gauss"` |
| `gfci`, `ges`, `hc`, `exact_search`, `boss`, `grasp` | `score_func="local_score_degen_gauss"` | `score_func="degen_gauss"` |
| `granger` | `maxlag` | `tau_max` |
| `longitudinal_lingam` | `n_lags` | `tau_max` |
| `rcd` | `max_explanatory_vars` | `max_depth` |
| `calm` | `max_outer` | `max_iter` |
| `multi_group_direct_lingam` | `data_groups` (`--data-groups`) | `data` (`--data`, once per dataset) |
| `longitudinal_lingam` | `data_list` (`--data-list`) | `data` (`--data`, once per dataset) |
| `gin`, `calm` | `labels` | none: the labels come from a DataFrame's columns |

### The bootstrap's averaged graph

`andrey.bootstrap` builds its averaged graph from each pair's most frequent state, no edge counted
as one, and then makes it a valid graph of the method's kind, so `structure` can differ from 0.11's.
`threshold` takes values from 0.5 to 1: a pair must be adjacent in more than that share of the
fits, or in all of them. When no valid graph of the kind holds the vote, `structure` is the resample
graph nearest the others among the resamples that are valid graphs of the kind, with a warning, and
`metadata["averaged_graph"]` is `"nearest_resample"` (`"nearest_resample_invalid"` when no resample
is valid either); `strict=True` raises instead. `frequency` and `table` do not change, so read the
weaker edges there:

```python
# 0.11
boot = andrey.bootstrap(andrey.pc, data, threshold=0.3)

# 0.12
boot = andrey.bootstrap(andrey.pc, data)
weak = [row for row in boot.table() if row["frequency"] > 0.3]
```

### Column types

A mixed-data test or score you name, such as `indep_test="cond_gauss"`, read every column of at
most `max_categories` distinct whole numbers as categorical. It now reads only the columns you
declare, with `categorical` or a DataFrame's `category`, `bool`, or text type, as `None` does, and
warns about the others that they may hold category codes. Name such columns to keep the former
result:

```python
# 0.11: column "smoker" holds 0 and 1, read as categorical from its values
out = andrey.pc(df, indep_test="cond_gauss")

# 0.12
out = andrey.pc(df, indep_test="cond_gauss", categorical=["smoker"])
out = andrey.pc(df.astype({"smoker": "category"}))  # None picks cond_gauss from the type
```

A test or score for continuous data, such as `"fisherz"` or `"bic"`, raises `ValueError` on a
column you declare categorical, by its type as well as by `categorical`. Leave the setting as `None`
to pick one that reads categories, or pass `categorical=[]` to read every column as numbers.

`ebic_gamma` takes values from 0 to 1 and only with `score_func="bic"`; drop it from a call with
another score.

### Markov-blanket methods

Without a `target`, `iamb` and `inter_iamb` return a CPDAG, kind `cpdag`, where they returned the
moral graph, an undirected graph. Pass `structure="moral"` for the 0.11 graph. `mmpc` returns the
skeleton, as before, and a CPDAG with `structure="cpdag"`. A call with a `target` does not change:

```python
# 0.11
moral = andrey.iamb(data)  # also inter_iamb
skeleton = andrey.mmpc(data)

# 0.12
moral = andrey.iamb(data, structure="moral")
skeleton = andrey.mmpc(data)  # unchanged
cpdag = andrey.iamb(data)  # the default: spouse links pruned, colliders and Meek's rules
cpdag = andrey.mmpc(data, structure="cpdag")
```

## From 0.10 to 0.11

Andrey 0.11.0 gives each setting one name in every method, such as `seed`, `alpha`,
`penalty_discount`, and `tau_max`, and gives the scores short names. The tables in the changelog's
0.11.0 section list every renamed argument and value, changed default, and changed output; the
common calls are below. The 0.10 names kept working in 0.11 with a warning and stopped working in
0.12, so a call that upgrades from 0.10 to 0.12 uses the 0.11 names.

### Significance level and test

`pc` keeps `alpha`, and `pcmci`, `pcmciplus`, `lpcmci`, and `rcd` take it too. `indep_test=None`,
the default, picks the test from the column types you declare, with `categorical` or a DataFrame's
`category`, `bool`, or text columns, and `metadata["indep_test"]` names the test the fit used:

```python
# 0.10
out = andrey.pc(df, alpha=0.01)  # fisherz, whatever the column types
out = andrey.pcmci(series, alpha_level=0.05)

# 0.11
out = andrey.pc(df, alpha=0.01)  # gsq when every column is categorical, cond_gauss when some are
out = andrey.pc(df, alpha=0.01, indep_test="fisherz")  # the test of 0.10
out.metadata["indep_test"]
out = andrey.pcmci(series, alpha=0.05)
```

`pcmciplus` and `lpcmci` take `alpha` for `pc_alpha`, and `rcd` for `ind_alpha`.

### Score searches

`lambda_value` is `penalty_discount`, and each score has a short name: `"bic"`, `"discrete_bic"`,
`"bdeu"`, `"cond_gauss"`, and `"degen_gauss"`. On continuous data, the score searches add the
extended-BIC term, `ebic_gamma=1.0`, so their graphs keep fewer false edges; `ebic_gamma=0.0` gives
the graphs of 0.10:

```python
# 0.10
out = andrey.ges(data, score_func="local_score_BIC", lambda_value=2.0)

# 0.11
out = andrey.ges(data, score_func="bic", penalty_discount=2.0)
out = andrey.ges(data, score_func="bic", penalty_discount=2.0, ebic_gamma=0.0)  # as in 0.10
```

### Seeds

```python
# 0.10
out = andrey.ica_lingam(data, random_state=0)

# 0.11
out = andrey.ica_lingam(data, seed=0)
```

`direct_lingam` and `multi_group_direct_lingam` ignored their `random_state`, and now refuse it;
drop it.

### Lags

`granger` and `longitudinal_lingam` take `tau_max`, the largest lag, as `pcmci`, `pcmciplus`, and
`lpcmci` do, and `granger`'s default is 1, as theirs is, where `maxlag` defaulted to 2:

```python
# 0.10
out = andrey.granger(series, maxlag=2)

# 0.11
out = andrey.granger(series, tau_max=2)
```

`longitudinal_lingam` and `multi_group_direct_lingam` take their list of datasets as `data`, for
`data_list` and `data_groups`.

### Workers

`andrey.bootstrap` runs its fits on the workers `andrey.config` sets, as every method does, and
takes no `num_workers`; the variable `ANDREY_NUM_WORKERS` sets them too:

```python
# 0.11 pre-release builds
boot = andrey.bootstrap(andrey.pc, data, num_workers=8)

# 0.11
with andrey.config(num_workers=8):
    boot = andrey.bootstrap(andrey.pc, data)
```
