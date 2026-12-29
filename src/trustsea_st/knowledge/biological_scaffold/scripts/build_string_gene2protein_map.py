from __future__ import annotations

import argparse
import gzip
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple


@dataclass
class AliasStats:
    lines_total: int
    lines_kept: int
    proteins_seen: int
    symbols_seen: int
    mappings_written: int


def _open_maybe_gzip(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _read_gene_list(path: Optional[str]) -> Optional[Set[str]]:
    if not path:
        return None
    genes: Set[str] = set()
    with open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            genes.add(s.split()[0])
    return genes


_SYMBOL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-_.]*$")


def _is_plausible_symbol(alias: str) -> bool:
    # Basic heuristic to filter out non-symbol aliases (e.g. long descriptions).
    # Keeps typical HGNC gene symbols (TP53), aliases with dashes (HLA-DRA), etc.
    if not alias or len(alias) > 30:
        return False
    if not _SYMBOL_RE.match(alias):
        return False
    return True


def iter_alias_rows(aliases_path: str) -> Iterator[Tuple[str, str, str]]:
    """Yield (protein_id, alias, source) from STRING protein.aliases file."""
    with _open_maybe_gzip(aliases_path) as f:
        header = f.readline().rstrip("\n")
        # Expect: protein_id\talias\tsource
        if header.count("\t") < 2:
            # no header; treat as data
            f.seek(0)
        else:
            # If header looks like columns, keep reading from current position.
            pass
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            yield parts[0], parts[1], parts[2]


def build_symbol_to_protein_map(
    aliases_path: str,
    gene_list: Optional[Set[str]] = None,
    allowed_sources: Optional[List[str]] = None,
    case_insensitive: bool = True,
    max_proteins_per_symbol: int = 5,
) -> Tuple[Dict[str, str], AliasStats]:
    """Build mapping gene_symbol -> STRING protein_id.

    Strategy:
      - read aliases file and filter to plausible gene symbols
      - optional: restrict to provided gene_list
      - optional: restrict to allowed_sources (substring match)
      - for each symbol, count protein_id frequency across sources
      - choose most frequent protein_id per symbol

    Note: STRING aliases file often contains many sources; restricting sources can
    improve precision but may reduce coverage.
    """

    symbol_to_pid_counts: Dict[str, Counter[str]] = defaultdict(Counter)

    lines_total = 0
    lines_kept = 0

    if gene_list is not None and case_insensitive:
        gene_list_norm = set([g.upper() for g in gene_list])
    else:
        gene_list_norm = gene_list

    for pid, alias, source in iter_alias_rows(aliases_path):
        lines_total += 1
        if allowed_sources:
            ok = False
            for s in allowed_sources:
                if s in source:
                    ok = True
                    break
            if not ok:
                continue

        symbol = alias.strip()
        if case_insensitive:
            symbol_norm = symbol.upper()
        else:
            symbol_norm = symbol

        if not _is_plausible_symbol(symbol):
            continue

        if gene_list_norm is not None and symbol_norm not in gene_list_norm:
            continue

        symbol_to_pid_counts[symbol_norm][pid] += 1
        lines_kept += 1

    symbol_to_pid: Dict[str, str] = {}
    for sym, cnt in symbol_to_pid_counts.items():
        # Keep only a small candidate set to avoid weird high-multiplicity.
        top = cnt.most_common(max_proteins_per_symbol)
        if not top:
            continue
        symbol_to_pid[sym] = top[0][0]

    stats = AliasStats(
        lines_total=lines_total,
        lines_kept=lines_kept,
        proteins_seen=len({pid for c in symbol_to_pid_counts.values() for pid in c.keys()}),
        symbols_seen=len(symbol_to_pid_counts),
        mappings_written=len(symbol_to_pid),
    )
    return symbol_to_pid, stats


def write_symbol_to_protein_tsv(symbol_to_pid: Dict[str, str], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wt", encoding="utf-8") as f:
        f.write("symbol\tprotein_id\n")
        for sym in sorted(symbol_to_pid.keys()):
            f.write(f"{sym}\t{symbol_to_pid[sym]}\n")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build gene_symbol -> STRING protein_id mapping from STRING aliases file")
    p.add_argument(
        "--aliases",
        required=True,
        help="Path to 9606.protein.aliases.*.txt or .txt.gz",
    )
    p.add_argument(
        "--gene-list",
        default=None,
        help="Optional path to a text file containing gene symbols (one per line). If provided, only these are mapped.",
    )
    p.add_argument(
        "--out",
        required=True,
        help="Output TSV path (symbol\tprotein_id).",
    )
    p.add_argument(
        "--allowed-source",
        action="append",
        default=None,
        help=(
            "Optional substring filter on source column. Can be passed multiple times. "
            "Example: --allowed-source 'Ensembl_HGNC' --allowed-source 'HGNC'"
        ),
    )
    p.add_argument(
        "--case-insensitive",
        action="store_true",
        default=True,
        help="Normalize symbols to uppercase (recommended).",
    )

    args = p.parse_args(argv)

    gene_list = _read_gene_list(args.gene_list)

    mapping, stats = build_symbol_to_protein_map(
        aliases_path=args.aliases,
        gene_list=gene_list,
        allowed_sources=args.allowed_source,
        case_insensitive=args.case_insensitive,
    )
    write_symbol_to_protein_tsv(mapping, args.out)

    print("=" * 80)
    print("STRING gene_symbol -> protein_id mapping built")
    print("aliases:", args.aliases)
    print("gene_list:", args.gene_list)
    print("out:", args.out)
    print("lines_total:", stats.lines_total)
    print("lines_kept:", stats.lines_kept)
    print("proteins_seen:", stats.proteins_seen)
    print("symbols_seen:", stats.symbols_seen)
    print("mappings_written:", stats.mappings_written)
    print("=" * 80)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
