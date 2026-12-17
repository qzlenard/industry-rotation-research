"""Audit the staged Git snapshot or all reachable commits without printing matches."""

import argparse
from hashlib import sha256
import re
from pathlib import Path
from subprocess import check_output
import sys

ROOT = Path(__file__).resolve().parents[1]
# Pin each reviewed export. Other binaries remain blocked, even under docs/figures.
FIGURES = {
    "docs/figures/performance.png": "3f6df7273f6e4853749c26f90894f44f6ea0f5a2eab126a39f3ea1db8dc54cc1",
    "docs/figures/selection.png": "7be55b0d1f4819afd664c2e8242d353e8f1091187bee6400829639ddec1eb628",
    "docs/figures/lineage.png": "8e2f1a204f897613312ba6de6b4b6551ef423cfcd47693fcce235aa571b2c1b1",
    "docs/figures/research-tree.png": "d6e6e6a7731e63fb1a0ec6a2c7265fc56ce224f20adb5b051747acd06e6f848e",
    "docs/figures/research-atlas.pdf": "78922a32b2179cc62053f86dbec5c38d1fa6cecdfd5cbcd7d22b311fe861890b",
}
REVIEWED = {
    *FIGURES,
    "docs/HISTORICAL.md",
    "docs/figures/lineage.mmd",
    "docs/figures/research-tree.mmd",
    ".gitignore",
    ".gitattributes",
    ".github/workflows/test.yml",
    "README.md",
    "pyproject.toml",
    "requirements.lock",
    "src/general_quant/pipelines/protocol.json",
    "scripts/check_release.py",
    "experiments/style_noise_controls/expected.json",
    "experiments/style_noise_controls/README.md",
    "docs/METHODS.md",
    "docs/DATA.md",
    "docs/RESEARCH.md",
    "docs/RELEASE.md",
    "docs/CODE_MAP.md",
}
CODE = re.compile(
    r"(?:src/general_quant|tests)/(?:[a-z][a-z0-9_]*/)*(?:[a-z][a-z0-9_]*|__init__)\.py"
)
PATTERNS = {
    "email": r"(?i)(?<![\w.])[\w.+%-]+@[\w.-]+\.[a-z]{2,}(?!\w)",
    "user path": r"(?i)(?:(?<!\w)[a-z]:[/\\]|/(?:home|Users|mnt)/|\\\\[a-z0-9.-]+\\[a-z0-9.$]+\\)",
    "private key": r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    "access key": r"\b(?:A[K]IA|A[S]IA)[A-Z\d]{16}\b|(?:gh[pousr]_|github_pat_|sk-(?:proj-)?|xox[baprs]-)[A-Za-z0-9_-]{18,}",
    "embedded credentials": r"(?i)(?:https?://[^\s/@:]+:[^\s@]+@|\b(?:api[_-]?key|access[_-]?token|password|passwd|secret|credential|auth[_-]?token)\b\s*[:=]\s*[\"'][^\"'\s]{5,})",
    "private path": r"(?i)(?:[.]env[.]local|[.]codex[/\\]|[.]ssh[/\\]|file[:]/+|[.]aws[/\\])",
    "contact or ID": r"(?<!\d)(?:1[3-9]\d{9}|[1-9]\d{5}(?:19|20)\d{9}[\dXx])(?!\d)",
    "vendor identifier": r"(?i)(?<![\w])(?:\d{6}\.(?:SH|SZ|CSI|WI|BJ)|(?:SHSE|SZSE)\.\d{6})(?!\w)",
    "encoded payload": r"(?<!\w)[A-Za-z0-9+/]{196,}={0,2}",
}


def git(*args):
    return check_output(["git", *args], cwd=ROOT)


def issues(name, raw):
    if name in FIGURES:
        if sha256(raw).hexdigest() != FIGURES[name]:
            return ["unreviewed figure digest"]
        return []
    if len(raw) > 240000 or b"\0" in raw:
        return ["binary or oversized"]
    try:
        text = raw.decode("utf8")
    except UnicodeError:
        return ["invalid text"]
    problems = [key for key, regex in PATTERNS.items() if re.search(regex, text)]
    if name.endswith(".py") and re.search(
        r"(?im)^\s*(?:import|from)\s+(?:requests|httpx|socket|keyring|boto3|dotenv|tushare|akshare|gm\.api|windpy)\b",
        text,
    ):
        problems.append("forbidden import")
    return problems


def review(history):
    seen = set()
    found = []
    trees = git("rev-list", "--all").decode().splitlines() if history else [None]
    if not trees:
        raise ValueError("nothing to audit")
    for oid in trees:
        if oid:
            text = git("show", "-s", "--format=%B", oid)
            found.extend(("commit", v) for v in issues("", text))
            for addr in (
                git("show", "-s", "--format=%ae%n%ce", oid).decode().splitlines()
            ):
                if addr.rpartition("@")[-1] not in {"example.invalid","users.noreply.github.com"}:
                    found.append(("commit", "public author or committer email"))
            entries = git("ls-tree", "-r", "-z", oid)
        else:
            entries = git("ls-files", "--stage", "-z")
        for entry in entries.split(b"\0"):
            if not entry:
                continue
            hdr, rawname = entry.split(b"\t", 1)
            mode, kind, sha = hdr.decode().split()
            if not oid:
                if sha != "0":
                    raise ValueError("unresolved index")
                sha = kind
            name = rawname.decode("utf8")
            if mode != "100644" or not (name in REVIEWED or CODE.fullmatch(name)):
                found.append((name, "outside public allowlist"))
                continue
            if (name, sha) in seen:
                continue
            seen.add((name, sha))
            data = git("cat-file", "blob", sha)
            found.extend((name, v) for v in issues(name, data))
    if not seen:
        raise ValueError("no reviewed sources")
    for name, why in found:
        print(f"Blocked {name} ({why})", file=sys.stderr)
    if found:
        raise SystemExit(1)
    print(f"Checked {len(seen)} public file revisions across {len(trees)} snapshot(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history",
        action="store_true",
        help="review all reachable Git commits, including metadata",
    )
    review(parser.parse_args().history)
