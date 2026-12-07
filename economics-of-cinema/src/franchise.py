"""franchise.py: flag which films continue an existing film property (#22).

`films_clean.csv` has no franchise column and the raw TMDB file has no collection column,
so a film is flagged from three signals in the raw TMDB file, then a person's corrections:

  1. keyword        a TMDB keyword says it continues or remakes a film: sequel, prequel,
                    spin off, reboot, remake, crossover, or a shared film universe
                    ("marvel cinematic universe (mcu)", "the conjuring universe", ...)
  2. title_number   the title ends in a sequel number ("Iron Man 2", "Rocky Balboa" is not
                    caught), or has "Part 2" / "Chapter 2"
  3. earlier_film   the part of the title before a colon or number is the exact title of
                    an earlier, popular film ("X-Men: Apocalypse" -> "X-Men")
  4. hand           data/manual/franchise_decisions.csv, applied last: films a person
                    knows the rules get wrong, in either direction

The definition is continuations only: sequels, prequels, spin-offs, reboots and remakes
of an earlier film. The first film of a series counts as original (Iron Man, 2008), and so
does a first film adapted from a book, comic, game or TV show (Twilight, Warcraft).

Usage (from economics-of-cinema/)
  python -m src.franchise
writes data/processed/franchise_flags.csv (tmdb_id, is_franchise, reason) and, on the
first run, data/processed/franchise_audit.csv: 30 films to check by hand.
"""

import argparse
import logging
import re
from pathlib import Path

import pandas as pd

from src.clean import FILMS_FILE, PROCESSED, TMDB_FILE, load_films

log = logging.getLogger(__name__)

PROJECT = Path(__file__).resolve().parents[1]   # economics-of-cinema/
DECISIONS_FILE = PROJECT / "data" / "manual" / "franchise_decisions.csv"
FLAGS_FILE = PROCESSED / "franchise_flags.csv"
AUDIT_FILE = PROCESSED / "franchise_audit.csv"

CATALOGUE_COLUMNS = ["id", "title", "status", "release_date", "vote_count", "keywords"]

# ---------- The decided rules ----------

CONTINUATION_KEYWORDS = {
    "sequel", "prequel", "spin off", "reboot",
    "remake", "remakes", "film remake", "horror remake", "live action remake",
}
# Not "franchise" (it tags films about business franchises: Moneyball, The Founder) or
# "crossover" (cameo-heavy films). Shared film universes are continuations too. "alternate universe" and the like are plot
# devices, so only these named universes count.
UNIVERSE_KEYWORDS = {
    "marvel cinematic universe (mcu)", "dc extended universe (dceu)",
    "dc animated movie universe", "the conjuring universe", "shrek cinematic universe",
    "yrf spy universe", "spy universe", "cop universe", "dark universe",
    "lokesh kanagaraj universe", "the batman saga",
}
FRANCHISE_KEYWORDS = CONTINUATION_KEYWORDS | UNIVERSE_KEYWORDS

# "Iron Man 2", "Rocky IV", "Saw 3D" is not a number: 3D is a format.
NUMERALS = r"(?:[2-9]|ii|iii|iv|v|vi|vii|viii)"
TITLE_NUMBER = re.compile(
    rf"(?:\s{NUMERALS}$)|(?:\b(?:part|chapter|vol\.?|volume)\s+(?:{NUMERALS}|two|three|four)\b)",
    re.IGNORECASE)
# Where a title's stem ends: a colon, a dash, or a number.
STEM_END = re.compile(rf"\s*(?::|\s[-–]\s|\s{NUMERALS}\b|\s(?:part|chapter)\s)", re.IGNORECASE)

MIN_EARLIER_VOTES = 50         # the earlier film must be well known, not a namesake
MIN_GAP_DAYS = 90              # and released at least three months before
MIN_STEM_LENGTH = 3            # "It", "Up" and "9" are too short to match on

DECISION_COLUMNS = ["tmdb_id", "title", "decision", "note"]
DECISIONS = {"franchise": True, "original": False}

AUDIT_SEED = 22
AUDIT_STRATA = {"keyword": 8, "title_number": 8, "earlier_film": 8, "none": 6}
AUDIT_MIN_BUDGET = 100e6       # the unflagged films checked are big ones: misses matter most


# ---------- The rules, one film at a time ----------

def keyword_list(value) -> list[str]:
    """TMDB's comma-separated keywords as a lowercase list; missing means none."""
    if not isinstance(value, str) or not value.strip():
        return []
    return [k.strip().lower() for k in value.split(",") if k.strip()]


def franchise_keyword(value) -> str | None:
    """The first franchise keyword a film has, or None."""
    return next((k for k in keyword_list(value) if k in FRANCHISE_KEYWORDS), None)


def has_title_number(title) -> bool:
    """True if the title ends in a sequel number or has "Part 2" / "Chapter 2"."""
    return isinstance(title, str) and bool(TITLE_NUMBER.search(title.strip()))


def plain_title(title) -> str:
    """A title lowercased, without a leading "The": "The Terminator" and "Terminator" match."""
    t = title.strip().lower()
    return t[4:] if t.startswith("the ") else t


def title_stem(title) -> str | None:
    """The part of a title before a colon, dash or number, as plain_title; None if there is no such break."""
    if not isinstance(title, str):
        return None
    m = STEM_END.search(title)
    if not m or m.start() == 0:
        return None
    stem = plain_title(title[:m.start()])
    return stem if len(stem) >= MIN_STEM_LENGTH else None


# ---------- The rules, on whole tables ----------

def earlier_films(films: pd.DataFrame, catalogue: pd.DataFrame) -> pd.Series:
    """For each film, the earlier popular film whose title is its stem ("X-Men (2000)"), or NA.

    `films` needs tmdb_id, title, release_date; `catalogue` needs id, title, release_date,
    vote_count (the raw TMDB file).
    """
    popular = catalogue[catalogue["vote_count"] >= MIN_EARLIER_VOTES]
    popular = popular.assign(stem=popular["title"].map(plain_title),
                             earlier_date=pd.to_datetime(popular["release_date"], errors="coerce"))
    f = films[["tmdb_id", "release_date"]].assign(
        stem=films["title"].map(title_stem),
        release_date=pd.to_datetime(films["release_date"], errors="coerce"))
    pairs = f.dropna(subset=["stem"]).merge(
        popular[["stem", "id", "title", "earlier_date"]], on="stem")
    gap = (pairs["release_date"] - pairs["earlier_date"]).dt.days
    pairs = pairs[(gap >= MIN_GAP_DAYS) & (pairs["id"] != pairs["tmdb_id"])]
    pairs = pairs.sort_values("earlier_date").drop_duplicates("tmdb_id")   # the first one
    label = pairs["title"] + " (" + pairs["earlier_date"].dt.year.astype(str) + ")"
    return label.set_axis(pairs["tmdb_id"]).reindex(films["tmdb_id"]).set_axis(films.index)


def rule_reasons(films: pd.DataFrame, catalogue: pd.DataFrame) -> pd.Series:
    """Why the rules flag each film ("keyword: sequel", "title_number", "earlier_film: X-Men (2000)"), or ""."""
    keyword = films["keywords"].map(franchise_keyword)
    numbered = films["title"].map(has_title_number)
    earlier = earlier_films(films, catalogue)
    reason = pd.Series("", index=films.index, dtype="string")
    reason = reason.mask(earlier.notna(), "earlier_film: " + earlier.fillna(""))
    reason = reason.mask(numbered, "title_number")
    return reason.mask(keyword.notna(), "keyword: " + keyword.fillna(""))


# ---------- The hand corrections ----------

def load_decisions(path: str | Path = DECISIONS_FILE) -> pd.DataFrame:
    """Read franchise_decisions.csv. A missing file means no decisions."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=DECISION_COLUMNS)
    d = pd.read_csv(path, dtype={"title": "string", "decision": "string", "note": "string"})
    missing = [c for c in DECISION_COLUMNS if c not in d.columns]
    if missing:
        raise ValueError(f"{path.name} is missing column(s) {missing}")
    d["decision"] = d["decision"].fillna("").str.strip().str.lower()
    return d


def check_decisions(d: pd.DataFrame, films: pd.DataFrame) -> None:
    """Fail, naming the line, on a decision that is misspelt, repeated or about an unknown film."""
    errors = []
    known = set(films["tmdb_id"])
    for line, r in enumerate(d.itertuples(index=False), start=2):
        if r.decision not in DECISIONS:
            errors.append(f"line {line} ({r.title}): decision {r.decision!r} is not one of {sorted(DECISIONS)}")
        if r.tmdb_id not in known:
            errors.append(f"line {line} ({r.title}): tmdb_id {r.tmdb_id} is not in films_clean")
    for tmdb_id in d.loc[d["tmdb_id"].duplicated(), "tmdb_id"]:
        errors.append(f"tmdb_id {tmdb_id} has more than one decision")
    if errors:
        raise ValueError("Bad franchise decision(s) in franchise_decisions.csv:\n  " + "\n  ".join(errors))


def flag_films(films: pd.DataFrame, catalogue: pd.DataFrame,
               decisions: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per film: tmdb_id, title, release_year, is_franchise, rule, reason.

    `films` needs tmdb_id, title, release_year, release_date, keywords. `rule` is what the
    rules said ("keyword", "title_number", "earlier_film" or "none"); `reason` is the final
    word, including a person's correction ("hand: ...").
    """
    reason = rule_reasons(films, catalogue)
    out = pd.DataFrame({
        "tmdb_id": films["tmdb_id"].to_numpy(),
        "title": films["title"].to_numpy(),
        "release_year": films["release_year"].to_numpy(),
        "rule": reason.str.split(":").str[0].replace("", "none").to_numpy(),
        "reason": reason.to_numpy(),
    })
    out["is_franchise"] = out["rule"] != "none"
    if decisions is not None and len(decisions):
        check_decisions(decisions, films)
        hand = decisions.set_index("tmdb_id")
        row = out["tmdb_id"].isin(hand.index)
        ids = out.loc[row, "tmdb_id"]
        out.loc[row, "is_franchise"] = ids.map(hand["decision"].map(DECISIONS)).to_numpy()
        out.loc[row, "reason"] = ("hand: " + ids.map(hand["note"]).fillna("")).to_numpy()
    out["reason"] = out["reason"].replace("", "none")
    return out[["tmdb_id", "title", "release_year", "is_franchise", "rule", "reason"]]


# ---------- The hand-check sample ----------

def audit_sample(flags: pd.DataFrame, films: pd.DataFrame, seed: int = AUDIT_SEED) -> pd.DataFrame:
    """30 films to check by hand: 8 from each rule, 6 big films ($100M+) no rule flagged.

    Sampled on the rule that fired, showing the final flag (after hand corrections), so
    the audit checks what the analysis uses.
    """
    f = flags.merge(films[["tmdb_id", "budget"]], on="tmdb_id")
    parts = []
    for rule, n in AUDIT_STRATA.items():
        pool = f[f["rule"] == rule]
        if rule == "none":
            pool = pool[pool["budget"] >= AUDIT_MIN_BUDGET]
        if len(pool) < n:
            raise ValueError(f"Only {len(pool)} films for the '{rule}' audit stratum; it needs {n}")
        parts.append(pool.sample(n=n, random_state=seed))
    sample = pd.concat(parts, ignore_index=True)
    return sample[["tmdb_id", "title", "release_year", "budget", "rule", "reason", "is_franchise"]].assign(
        verdict="", note="")


# ---------- Run it ----------

def load_catalogue(path: Path = TMDB_FILE) -> pd.DataFrame:
    """The raw TMDB file, with only the columns the rules use, one row per film id."""
    df = pd.read_csv(path, usecols=CATALOGUE_COLUMNS, low_memory=False)
    return df.drop_duplicates("id")


def films_with_keywords(films: pd.DataFrame, catalogue: pd.DataFrame) -> pd.DataFrame:
    """films_clean plus each film's TMDB release date and keywords."""
    extra = catalogue[["id", "release_date", "keywords"]].rename(columns={"id": "tmdb_id"})
    return films.merge(extra, on="tmdb_id", how="left", validate="one_to_one")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tmdb", default=str(TMDB_FILE))
    ap.add_argument("--films", default=str(FILMS_FILE))
    ap.add_argument("--decisions", default=str(DECISIONS_FILE))
    ap.add_argument("--new-audit", action="store_true",
                    help="write franchise_audit.csv even if it exists (overwrites the checks)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    catalogue = load_catalogue(Path(a.tmdb))
    films = films_with_keywords(load_films(Path(a.films)), catalogue)
    flags = flag_films(films, catalogue, load_decisions(a.decisions))
    flags[["tmdb_id", "is_franchise", "reason"]].to_csv(FLAGS_FILE, index=False)
    log.info("Franchise films: %s of %s (%.1f%%) -> %s", f"{flags['is_franchise'].sum():,}",
             f"{len(flags):,}", 100 * flags["is_franchise"].mean(), FLAGS_FILE.name)
    if a.new_audit or not AUDIT_FILE.exists():
        audit_sample(flags, films).to_csv(AUDIT_FILE, index=False)
        log.info("Audit sample: 30 films -> %s", AUDIT_FILE.name)


if __name__ == "__main__":
    main()
