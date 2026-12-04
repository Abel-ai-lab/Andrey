"""Published data and the method registry drive the README and the launch post."""

from __future__ import annotations

import datetime
import json
import re
import runpy
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import andrey
import andrey.viz

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
IMAGES = ".github/readme"
SUMMARY = ROOT / "benchmarks/published/0.1.0/summary.json"
POSTS = ROOT / "docs" / "blog"
CARDS = ROOT / "docs" / "docs" / "benchmarks"
AI_USE = {"none", "edited", "drafted"}
CONF = (ROOT / "docs" / "conf.py").read_text(encoding="utf-8")


def front_matter(path):
    """A page's front matter as its top-level ``key: value`` lines."""
    head = path.read_text(encoding="utf-8").split("---\n")[1]
    return dict(re.findall(r"^(\w[\w.]*): *(.*)$", head, re.M))


def test_readme_blocks_match_summary_and_registry(monkeypatch, offline_datasets):
    monkeypatch.syspath_prepend(str(ROOT / "apps"))
    launch = runpy.run_path(str(ROOT / "apps" / "build_launch.py"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    launch["update_readme"](summary, check=True)  # raises on drift, including the quick start's run
    readme = README.read_text(encoding="utf-8")
    _, end = launch["markers"]("PITCH")
    # The claims sit above the fold, before any table or code.
    assert readme.index(end) < readme.index("```")


def readme_targets(readme):
    """Every link, image, and source address in the README."""
    return re.findall(r"\]\(([^)]+)\)", readme) + re.findall(
        r'(?:href|src|srcset)="([^"]+)"', readme
    )


def test_the_package_description_shows_the_images_at_the_release_tag():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    hook = config["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    assert [f["path"] for f in hook["fragments"]] == ["README.md"]
    readme = README.read_text(encoding="utf-8")
    for rule in hook["substitutions"]:
        replacement = rule["replacement"].replace("$HFPR_VERSION", andrey.__version__)
        readme = re.sub(rule["pattern"], replacement, readme)
    tag = f"https://raw.githubusercontent.com/Abel-ai-lab/Andrey/v{andrey.__version__}/"
    targets = readme_targets(readme)
    assert all(t.startswith("https://") for t in targets)
    images = [t.removeprefix(tag) for t in targets if t.startswith(tag)]
    assert images and all((ROOT / path).is_file() for path in images)


def test_the_readme_package_card_counts_the_registry_in_both_themes(monkeypatch):
    # The README shows both themes' cards from .github/readme/, each self-contained, with the
    # registry's supported-method count and every row in its alt text, and the release cards link
    # below.
    monkeypatch.syspath_prepend(str(ROOT / "apps"))
    launch = runpy.run_path(str(ROOT / "apps" / "build_launch.py"))
    readme = README.read_text(encoding="utf-8")
    count = sum(spec.status == "supported" for spec in andrey.spec.list_specs())
    for name, card in launch["readme_cards"]().items():
        assert f'"{IMAGES}/{name}"' in readme
        assert ET.fromstring(card).tag == "{http://www.w3.org/2000/svg}svg"
        assert not re.search(r"href=|url\(|@import", card)
        assert f">{count}</text>" in card
    alt = launch["card_alt"]()
    assert f'alt="{alt}"' in " ".join(readme.split())
    assert f"{count} supported methods" in alt
    assert all(f"{label}: {line}" in alt for label, line in launch["CARD_ROWS"])


def test_every_post_is_dated_once_and_names_its_version():
    # ABlog lists a post from its front-matter date; a post without one stays a draft. The date is
    # the day the post first appeared, which its file name starts with. A later release that updates
    # the post moves its version and adds an `update` note with the release's date, newest first;
    # the notes are the only other dates the page states.
    posts = [p for p in POSTS.glob("*.md") if front_matter(p).get("blogpost") == "true"]
    assert posts
    authors = re.search(r"blog_authors = \{(.*?)\}", CONF)[1]
    for post in posts:
        meta = front_matter(post)
        date = datetime.date.fromisoformat(meta["date"])
        assert post.name.startswith(f"{date:%Y%m%d}-"), post.name
        assert re.fullmatch(r"\d+\.\d+\.\d+", meta.get("version", "")), post.name
        for author in meta["author"].split(", "):
            assert f'"{author}"' in authors, post.name
        body = post.read_text(encoding="utf-8").split("---\n", 2)[2]
        notes = re.findall(r"^```\{update\} (\S+)$", body, re.M)
        assert notes == sorted(notes, reverse=True), post.name
        assert all(datetime.date.fromisoformat(note) > date for note in notes), post.name
        text = re.sub(r"^```\{update\} .*$", "", body, flags=re.M)
        assert not re.search(r"\b20\d\d-\d\d-\d\d\b|<time", text), post.name
        # Later builds leave it as its version rendered it: the numbers are text, and every file it
        # includes is stored under blog/<version>/.
        assert "{{" not in body, post.name
        for path in re.findall(r"(?::file:|\{literalinclude\}) (\S+)", body):
            assert path.startswith(f"{meta['version']}/") and (POSTS / path).is_file(), path


def test_every_post_and_card_states_how_ai_was_used():
    # Every post and every release card sets `ai` and, unless it is `none`, `ai_tools`. conf.py
    # writes the statement from them, so no page types its own.
    posts = [p for p in POSTS.glob("*.md") if front_matter(p).get("blogpost") == "true"]
    cards = [c for c in CARDS.glob("*.md") if re.fullmatch(r"\d+\.\d+\.\d+", c.stem)]
    assert posts and cards
    for page in posts + cards:
        meta = front_matter(page)
        assert meta.get("ai") in AI_USE, page.name
        assert bool(meta.get("ai_tools")) == (meta["ai"] != "none"), page.name
        text = page.read_text(encoding="utf-8")
        assert "ai-statement" not in text and not re.search(r"^\W*AI statement", text, re.M)


def test_the_benchmark_explorer_address_redirects_to_the_release_cards():
    template = (ROOT / "docs" / "_templates" / "benchmark-explorer-redirect.html").read_text(
        encoding="utf-8"
    )
    assert 'content="0; url=../benchmarks.html"' in template
    assert '"docs/demos/benchmark-explorer": "benchmark-explorer-redirect.html"' in CONF


def test_the_faq_cites_what_the_readme_cites():
    # Readers copy the entry from either page, so both carry the same BibTeX block.
    def bibtex(text):
        return re.search(r"```bibtex\n(.*?)```", text, re.S)[1]

    faq = (ROOT / "docs" / "docs" / "faq.md").read_text(encoding="utf-8")
    assert bibtex(faq) == bibtex(README.read_text(encoding="utf-8"))
