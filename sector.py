#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sector.py — Sector-of-emitter accounting for Brightway LCA, with interactive
classification for foreground activities missing ISIC.

What stays the same (original behavior)
---------------------------------------
- Manual project selection using bw2data.projects (by *name* only).
- Will NOT create random projects or databases.
- Database discovery uses registry → Peewee → SQLite; filesystem is only shown
  for diagnostics and never used to select a DB.
- Sheets and visuals remain as in your original flow (sector tables + optional charts).

What’s added (for emission.py compatibility)
--------------------------------------------
- A complete, unfiltered activity→sector map is exposed after each run:
    • self.activity_sector_map : Dict[(db, code) -> "Sector Label"]
    • get_sector_map()         : returns that mapping
  This is built from the full activity list (no table cutoffs), *after* any
  interactive overrides, so emission.py can label everything.

Usage (module)
--------------
import sector

analyzer = sector.SectorLCA()
analyzer.select_project()
analyzer.select_database()
analyzer.select_process()
analyzer.select_methods()
# Optional:
# analyzer.enable_interactive_classification(True, min_abs_share_for_prompt=0.001)
# analyzer.set_activity_overrides_autosave_path("activity_sector_overrides.csv")
# analyzer.set_overrides_csv("sector_overrides.csv")
# analyzer.set_cutoffs(min_abs_share=0.0, top_activities=2000)
# analyzer.set_top_per_sector(20)
analyzer.run_analysis(amount=1.0)

CLI
---
python sector.py
"""

from __future__ import annotations

import re
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import bw2data as bd
    from bw2data import projects as bw_projects
    import bw2calc as bc
except Exception:
    print("Error: 'bw2data' and 'bw2calc' are required.")
    raise

# Aesthetic defaults for plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ---------------------------
# ISIC Section mapping
# ---------------------------

ISIC_SECTIONS: Dict[str, Tuple[str, range]] = {
    "A": ("Agriculture, forestry and fishing", range(1, 4)),           # 01–03
    "B": ("Mining and quarrying", range(5, 10)),                        # 05–09
    "C": ("Manufacturing", range(10, 34)),                              # 10–33
    "D": ("Electricity, gas, steam and air conditioning supply", range(35, 36)),  # 35
    "E": ("Water supply; sewerage, waste management and remediation", range(36, 40)),  # 36–39
    "F": ("Construction", range(41, 44)),                               # 41–43
    "G": ("Wholesale and retail trade; repair of motor vehicles", range(45, 48)), # 45–47
    "H": ("Transportation and storage", range(49, 54)),                 # 49–53
    "I": ("Accommodation and food service activities", range(55, 57)),  # 55–56
    "J": ("Information and communication", range(58, 64)),              # 58–63
    "K": ("Financial and insurance activities", range(64, 67)),         # 64–66
    "L": ("Real estate activities", range(68, 69)),                     # 68
    "M": ("Professional, scientific and technical activities", range(69, 76)),  # 69–75
    "N": ("Administrative and support service activities", range(77, 83)),      # 77–82
    "O": ("Public administration and defence; social security", range(84, 85)),  # 84
    "P": ("Education", range(85, 86)),                                  # 85
    "Q": ("Human health and social work activities", range(86, 89)),    # 86–88
    "R": ("Arts, entertainment and recreation", range(90, 94)),         # 90–93
    "S": ("Other service activities", range(94, 97)),                   # 94–96
    "T": ("Households as employers; undifferentiated activities", range(97, 99)),  # 97–98
    "U": ("Extraterritorial organizations and bodies", range(99, 100)), # 99
}

_NO_LT_RE = re.compile(r"\bno[\s\-_]?lt\b|\bno[\s\-_]?long[\s\-_]?term\b", re.I)
_EPD_RE = re.compile(r"\bEN\s*15804\b|\bEPD\b|\bEN15804\b", re.I)

def _collect_ef31_midpoints_only(all_methods):
    """Collect only EF v3.1 midpoint methods (excluding no-LT and EPD/EN15804 variants)."""
    picked = []
    for m in all_methods:
        if not m:
            continue
        if str(m[0]) != "EF v3.1":
            continue
        label = " / ".join(map(str, m))
        if _NO_LT_RE.search(label):
            continue
        if _EPD_RE.search(label):
            continue
        picked.append(m)
    return sorted(set(picked))

def isic_division_from_text(text: str) -> Optional[int]:
    """Extract a 1–2 digit ISIC division number (1..99) from a free-form text."""
    if not text:
        return None
    s = str(text).strip()
    m = re.search(r"^(\d{2})\d{2}:", s)
    if m:
        div = int(m.group(1))
        if 1 <= div <= 99:
            return div
    m = re.search(r"^0(\d)\d{2}:", s)
    if m:
        div = int(m.group(1))
        if 1 <= div <= 9:
            return div
    m = re.search(r"^(\d{1,2}):", s)
    if m:
        div = int(m.group(1))
        if 1 <= div <= 99:
            return div
    m = re.search(r"\b(\d{1,2})\b", s)
    if m:
        div = int(m.group(1))
        if 1 <= div <= 99:
            return div
    return None

def isic_section_from_division(division: int) -> Tuple[str, str]:
    for letter, (name, rng) in ISIC_SECTIONS.items():
        if division in rng:
            return letter, name
    return "?", "Unclassified"

def isic_section_letter_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"(^|\b|\s)([A-U])(\b|\s|[—\-:;,])", str(text))
    if m:
        return m.group(2)
    return None

def _extract_isic_from_classifications(classifications) -> Tuple[Optional[int], Optional[str]]:
    """Pull ISIC division (preferred) or section letter from a Brightway classifications field."""
    if not classifications:
        return None, None
    pairs: List[Tuple[str, str]] = []
    try:
        if isinstance(classifications, (list, tuple)):
            for item in classifications:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    pairs.append((str(item[0]), str(item[1])))
        elif isinstance(classifications, dict):
            for k, v in classifications.items():
                pairs.append((str(k), str(v)))
    except Exception:
        return None, None

    # Prefer keys explicitly mentioning ISIC
    for k, v in pairs:
        nk = re.sub(r"[^a-z0-9]", "", k.lower())
        if "isic" in nk:
            div = isic_division_from_text(v)
            if div is not None:
                return div, None
            letter = isic_section_letter_from_text(v)
            if letter is not None:
                return None, letter

    # Fallback: values that look like ISIC labels
    for _, v in pairs:
        nv = v.lower()
        if "isic" in nv or "electricity, gas, steam" in nv or "manufacturing" in nv:
            div = isic_division_from_text(v)
            if div is not None:
                return div, None
            letter = isic_section_letter_from_text(v)
            if letter is not None:
                return None, letter

    return None, None

# ---------------------------
# Optional division -> custom sector rename
# ---------------------------

def load_sector_overrides(path: Optional[Path]) -> Dict[int, str]:
    """
    CSV columns: division, custom_sector
    Map ISIC division (int) -> custom sector label (str)
    """
    mapping: Dict[int, str] = {}
    if not path or not Path(path).exists():
        return mapping
    try:
        df = pd.read_csv(path)
        if not {"division", "custom_sector"}.issubset(df.columns):
            print(f"Warning: {path} missing 'division'/'custom_sector'; ignoring.")
            return mapping
        for _, row in df.iterrows():
            try:
                d = int(row["division"])
                if 1 <= d <= 99:
                    mapping[d] = str(row["custom_sector"]).strip()
            except Exception:
                continue
        if mapping:
            print(f"Loaded {len(mapping)} ISIC→custom sector overrides from {path}.")
    except Exception as e:
        print(f"Warning: couldn't read {path}: {e}")
    return mapping

# ---------------------------
# Simple interactive pickers & utilities
# ---------------------------

def _choose_from_list(prompt: str, items: List[str], allow_multi: bool = False) -> List[int]:
    print("\n" + prompt)
    for i, it in enumerate(items):
        print(f"  [{i}] {it}")
    while True:
        sel = input("\nEnter index" + ("(es) comma-separated" if allow_multi else "") + ": ").strip()
        try:
            if allow_multi:
                idxs = [int(x) for x in re.split(r"[,\s]+", sel) if x != ""]
                if idxs and all(0 <= i < len(items) for i in idxs):
                    return idxs
            else:
                i = int(sel)
                if 0 <= i < len(items):
                    return [i]
        except Exception:
            pass
        print("Invalid selection. Try again.")

def _sanitize_sheet_name(name: str, fallback: str = "Sheet") -> str:
    s = re.sub(r'[:\\/\?\*\[\]]', "-", name)
    return (s or fallback)[:31]

def _sanitize_filename(text: str, replacement: str = "_", max_len: int = 120) -> str:
    """
    Make a string safe for Windows filenames: strip illegal chars, collapse repeats,
    trim trailing dots/spaces, and shorten very long names with a hash suffix.
    """
    s = re.sub(r'[<>:"/\\|?*\x00-\x1F]', replacement, str(text))
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(". ")
    s = re.sub(rf"{re.escape(replacement)}+", replacement, s)
    if len(s) > max_len:
        h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]
        s = f"{s[:max_len-9]}{replacement}{h}"
    return s or "figure"

# ---------------------------
# In-memory override structure
# ---------------------------

@dataclass
class ActivityOverride:
    division: Optional[int] = None
    section_letter: Optional[str] = None
    custom_sector: Optional[str] = None

# ---------------------------
# ADDED: key normalizer for emission.py to consume our map
# ---------------------------
def _sx_extract_key(obj: Any) -> Optional[Tuple[str, str]]:
    """Best-effort: normalize to (db, code). Accepts tuple, Dataset-like, dict, or \"('db','code')\" string."""
    if obj is None:
        return None
    if isinstance(obj, tuple) and len(obj) == 2 and all(isinstance(t, str) for t in obj):
        return obj
    if hasattr(obj, "key"):
        try:
            k = obj.key
            if isinstance(k, tuple) and len(k) == 2:
                return (str(k[0]), str(k[1]))
        except Exception:
            pass
    if hasattr(obj, "get"):
        try:
            db = obj.get("database", None)
            code = obj.get("code", None)
            if db and code:
                return (str(db), str(code))
        except Exception:
            pass
    if isinstance(obj, str) and obj.startswith("(") and obj.endswith(")"):
        try:
            import ast
            tup = ast.literal_eval(obj)
            if isinstance(tup, tuple) and len(tup) == 2:
                return (str(tup[0]), str(tup[1]))
        except Exception:
            pass
    return None

# ---------------------------
# Core class
# ---------------------------

class SectorLCA:
    """Sector-of-emitter LCA analyzer (ISIC-based) with interactive classification."""

    def __init__(self):
        self.project: Optional[str] = None
        self.db_name: Optional[str] = None
        self.activity = None
        self.methods: List[Tuple[str, ...]] = []

        self.overrides_csv: Optional[Path] = None
        self.division_overrides: Dict[int, str] = {}

        self.interactive_enabled: bool = False
        self.prompt_abs_cutoff: float = 0.0
        self.activity_overrides_by_key: Dict[Any, ActivityOverride] = {}
        self.activity_overrides_autosave_path: Optional[Path] = None

        # Display cutoffs for tables (does not affect math)
        self.min_abs_share: float = 0.0
        self.top_activities: int = 2000

        # NEW: Top-N processes per sector
        self.top_processes_per_sector: int = 20

        # ADDED: final activity→sector map for emission.py
        self.activity_sector_map: Dict[Tuple[str, str], str] = {}

    # ---- Setup / selection ----

    def select_project(self, preselect: Optional[str] = None):
        names: List[str] = []
        try:
            if hasattr(bw_projects, "names"):
                names = sorted(list(bw_projects.names))  # type: ignore[attr-defined]
        except Exception:
            names = []
        if not names:
            try:
                names = sorted([p.name for p in bw_projects])
            except Exception:
                names = []
        if not names:
            raise RuntimeError("No Brightway projects found. Create or import one first.")

        if preselect and preselect in names:
            bw_projects.set_current(preselect)
            self.project = bw_projects.current
            print(f"\n✓ Project set to: {self.project} (preselected)")
            return

        idx = _choose_from_list("Select a Brightway project:", names)[0]
        bw_projects.set_current(names[idx])
        self.project = bw_projects.current
        print(f"\n✓ Project set to: {self.project}")

    def _discover_databases(self) -> List[str]:
        try:
            reg = sorted([str(k) for k in bd.databases])
        except Exception:
            reg = []

        peewee_list = []
        try:
            from bw2data.backends.peewee import ActivityDataset
            rows = ActivityDataset.select(ActivityDataset.database).distinct()
            peewee_list = sorted({row.database for row in rows if getattr(row, "database", None)})
        except Exception:
            pass

        sqlite_list = []
        try:
            from bw2data.backends.sqlite import SQLiteBackend
            names = SQLiteBackend._list_databases()  # type: ignore[attr-defined]
            if names:
                sqlite_list = sorted(names)
        except Exception:
            pass

        seen = set()
        merged = []
        for group in (reg, peewee_list, sqlite_list):
            for nm in group:
                if nm not in seen:
                    seen.add(nm)
                    merged.append(nm)
        return merged

    def select_database(self, preselect: Optional[str] = None):
        if not self.project:
            raise RuntimeError("No project selected. Call select_project() first.")
        bw_projects.set_current(self.project)

        candidates = self._discover_databases()
        if not candidates:
            try:
                proj_dir = Path(bw_projects.dir)
                db_dirs = []
                for sub in ("databases", "db", "sqlite", "data"):
                    p = proj_dir / sub
                    if p.exists():
                        db_dirs += [str(x) for x in p.iterdir()]
                if db_dirs:
                    print("\n(Info) Found possible database files/folders on disk:")
                    for x in db_dirs[:50]:
                        print("  -", x)
                    print("(These may not be registered with Brightway. "
                          "Use your usual import/registration to make them available.)")
            except Exception:
                pass
            raise RuntimeError(
                f"No databases found in project '{bw_projects.current}'. "
                "Verify the project and that databases are installed."
            )

        if preselect and preselect in candidates:
            self.db_name = preselect
            print(f"\n✓ Database: {self.db_name} (preselected)")
            return
        elif preselect and preselect not in candidates:
            print(f"(Info) preselect='{preselect}' not found among registered databases.")

        print("\nDatabase selection:")
        print("1. Ecoinvent databases only")
        print("2. All databases")
        print("3. Specific database by name (exact)")
        choice = input("\nEnter choice (1-3): ").strip()

        def _pick_from(lst: List[str]) -> str:
            if not lst:
                raise RuntimeError("No databases to choose from after filtering.")
            flt = input("Optional filter (substring, blank to skip): ").strip().lower()
            view = [d for d in lst if flt in d.lower()] if flt else lst
            if not view:
                print("No matches for that filter; showing full list.")
                view = lst
            for i, name in enumerate(view):
                print(f"  [{i}] {name}")
            while True:
                sel = input("Enter index: ").strip()
                try:
                    i = int(sel)
                    if 0 <= i < len(view):
                        return view[i]
                except Exception:
                    pass
                print("Invalid selection. Try again.")

        if choice == "1":
            eco = [d for d in candidates if "ecoinvent" in d.lower()]
            picked = _pick_from(eco or candidates)
        elif choice == "2":
            picked = _pick_from(candidates)
        elif choice == "3":
            name = input("Type exact database name: ").strip()
            if name and name in candidates:
                picked = name
            else:
                raise RuntimeError("Exact name not found among registered databases.")
        else:
            print("(Defaulting to All databases.)")
            picked = _pick_from(candidates)

        self.db_name = picked
        print(f"\n✓ Database: {self.db_name}")

    def select_process(self):
        if not self.db_name:
            raise RuntimeError("Call select_database() first.")
        if self.project:
            bw_projects.set_current(self.project)

        db = bd.Database(self.db_name)
        while True:
            q = input("\nSearch for activity (name/keyword). Leave blank to list some: ").strip()
            try:
                matches = db.search(q) if q else list(db)[:50]
            except Exception as e:
                raise RuntimeError(f"Could not read database '{self.db_name}': {e}")
            if not matches:
                print("No matches, try again.")
                continue
            items = [f"{a['name']} | {a.get('reference product','?')} | {a.get('location','RoW')} | unit={a.get('unit','?')}"
                     for a in matches]
            idx = _choose_from_list("Select an activity to use as FU (default amount = 1):", items)[0]
            self.activity = matches[idx]
            print(f"\n✓ Activity selected: {self.activity['name']} "
                  f"[{self.activity.get('reference product','?')}] @ {self.activity.get('location','RoW')}")
            break

    def select_methods(self):
        try:
            all_methods = list(bd.methods)
        except Exception as e:
            raise RuntimeError(f"Cannot read LCIA methods: {e}")
        if not all_methods:
            raise RuntimeError("No LCIA methods found in this project.")

        choice = input("\nMethod selection:\n  [1] Default EF v3.1 midpoints (recommended)\n  [2] Custom selection\nChoose 1 or 2: ").strip()
        if choice != "2":
            ef_mid = _collect_ef31_midpoints_only(all_methods)
            if not ef_mid:
                print("No EF v3.1 midpoint methods found. Falling back to custom selection.")
                return self._custom_method_picker(all_methods)
            self.methods = ef_mid
            print(f"✓ Selected {len(self.methods)} EF v3.1 midpoint methods (excluding no-LT and EPD variants).")
        else:
            self._custom_method_picker(all_methods)

    def _custom_method_picker(self, all_methods: List[Tuple[str, ...]]):
        flt = input("\nOptional filter (substring, e.g., 'IPCC 2013' or 'EF'): ").strip().lower()
        filtered = [m for m in all_methods if flt in ' / '.join(m).lower()] if flt else all_methods
        labels = [" / ".join(m) for m in filtered]
        idxs = _choose_from_list("Select one or more LCIA methods:", labels, allow_multi=True)
        self.methods = [filtered[i] for i in idxs]
        print(f"✓ Selected {len(self.methods)} method(s).")

    # ---- Public configuration helpers ----

    def set_overrides_csv(self, path: Optional[str]):
        """Division-level renaming (ISIC division -> custom sector label)."""
        self.overrides_csv = Path(path) if path else None
        self.division_overrides = load_sector_overrides(self.overrides_csv)

    def enable_interactive_classification(self, enabled: bool = True, min_abs_share_for_prompt: float = 0.0):
        """Enable interactive prompts to classify 'Unclassified' activities above a threshold."""
        self.interactive_enabled = bool(enabled)
        self.prompt_abs_cutoff = max(0.0, float(min_abs_share_for_prompt))

    def set_activity_overrides_autosave_path(self, path: Optional[str]):
        """Where to save interactive overrides as CSV (optional)."""
        self.activity_overrides_autosave_path = Path(path) if path else None

    def set_cutoffs(self, min_abs_share: float = 0.0, top_activities: int = 2000):
        """Cutoffs for *display* tables (does not affect math)."""
        self.min_abs_share = float(min_abs_share or 0.0)
        self.top_activities = int(top_activities or 2000)

    def set_top_per_sector(self, n: int = 20):
        """Set the number of top processes to retain per sector in the aggregated view."""
        self.top_processes_per_sector = max(1, int(n))

    # ---- Internals ----

    def _compute_direct_contributions(self, lca: bc.LCA) -> np.ndarray:
        """Direct characterized contributions per activity = (Q * B column-sum) * supply."""
        char_B = (lca.characterization_matrix * lca.biosphere_matrix).tocsr()
        per_unit_char = np.asarray(char_B.sum(axis=0)).ravel()
        return per_unit_char * lca.supply_array

    def _apply_overrides_and_isic(self, act) -> Tuple[Optional[int], str, str, Optional[str]]:
        """
        Return (division:int|None, section_letter, section_name, custom_label|None)
        Precedence:
          1) Interactive override by exact key
          2) ISIC classification on the activity
          3) Unclassified
        """
        key = act.key if hasattr(act, "key") else act.get("code") and (act.get("database"), act.get("code"))
        if key in self.activity_overrides_by_key:
            ov = self.activity_overrides_by_key[key]
            if ov.custom_sector:
                return None, "?", "Unclassified", ov.custom_sector
            if ov.division is not None:
                d = int(ov.division)
                letter, sname = isic_section_from_division(d)
                return d, letter, sname, None
            if ov.section_letter:
                letter = ov.section_letter.upper()
                sname = ISIC_SECTIONS.get(letter, ("Unclassified", range(0)))[0]
                return None, letter, sname, None

        division: Optional[int] = None
        section_letter: Optional[str] = None
        try:
            classifications = act.get("classifications", None)
            division, section_letter = _extract_isic_from_classifications(classifications)
        except Exception:
            division = None
        if division is not None:
            letter, name = isic_section_from_division(division)
            return division, letter, name, None
        if section_letter is not None:
            letter = section_letter
            name = ISIC_SECTIONS.get(letter, ("Unclassified", range(0)))[0]
            return None, letter, name, None
        return None, "?", "Unclassified", None

    def _build_activity_df(self, lca: bc.LCA, contrib: np.ndarray) -> pd.DataFrame:
        """Return table of activities with sector labels and shares (DISPLAY table: applies cutoffs)."""
        total = float(lca.score)
        abs_total = float(np.abs(contrib).sum())
        rev = {v: k for k, v in lca.activity_dict.items()}  # index -> key
        rows = []
        for j, imp in enumerate(contrib):
            if imp == 0:
                continue
            key = rev.get(j)
            if key is None:
                continue
            try:
                act = bd.get_activity(key)
            except Exception:
                continue

            division, letter, sec_name, custom_label = self._apply_overrides_and_isic(act)
            division_label_override = self.division_overrides.get(division, None) if division is not None else None

            if custom_label:
                sector_label = custom_label
            elif division_label_override:
                sector_label = division_label_override
            else:
                sector_label = f"{letter} — {sec_name}" if letter != "?" else "Unclassified"

            div_label = f"{division:02d}" if division is not None else "NA"

            rows.append({
                "activity_key": str(key),
                "database": act.get("database"),
                "name": act.get("name"),
                "reference_product": act.get("reference product"),
                "location": act.get("location"),
                "unit": act.get("unit"),
                "isic_division": div_label,
                "isic_section": sector_label,
                "direct_contribution": float(imp),
                "share_%": float((imp / total) * 100.0) if total else 0.0,
                "abs_share_%": float((abs(imp) / (abs_total or 1.0)) * 100.0),
            })
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        df.sort_values("abs_share_%", ascending=False, inplace=True)
        if self.min_abs_share > 0:
            df = df[df["abs_share_%"] >= (self.min_abs_share * 100.0)]
        if self.top_activities and len(df) > self.top_activities:
            df = df.iloc[: self.top_activities].copy()
        df["cum_abs_share_%"] = df["abs_share_%"].cumsum()
        return df

    def _build_activity_df_full_no_filters(self, lca: bc.LCA, contrib: np.ndarray) -> pd.DataFrame:
        """
        Return UNFILTERED table of activities with sector labels and shares.
        Used solely to publish a complete activity→sector mapping for emission.py.
        """
        total = float(lca.score)
        abs_total = float(np.abs(contrib).sum())
        rev = {v: k for k, v in lca.activity_dict.items()}  # index -> key
        rows = []
        for j, imp in enumerate(contrib):
            key = rev.get(j)
            if key is None:
                continue
            try:
                act = bd.get_activity(key)
            except Exception:
                continue

            division, letter, sec_name, custom_label = self._apply_overrides_and_isic(act)
            division_label_override = self.division_overrides.get(division, None) if division is not None else None

            if custom_label:
                sector_label = custom_label
            elif division_label_override:
                sector_label = division_label_override
            else:
                sector_label = f"{letter} — {sec_name}" if letter != "?" else "Unclassified"

            div_label = f"{division:02d}" if division is not None else "NA"

            rows.append({
                "activity_key": str(key),
                "database": act.get("database"),
                "isic_division": div_label,
                "isic_section": sector_label,
                "direct_contribution": float(imp),
                "share_%": float((imp / total) * 100.0) if total else 0.0,
                "abs_share_%": float((abs(imp) / (abs_total or 1.0)) * 100.0),
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df.sort_values("abs_share_%", ascending=False, inplace=True)
            df["cum_abs_share_%"] = df["abs_share_%"].cumsum()
        return df

    def _aggregate_top_processes_per_sector(self, df_act: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate activities showing only top N per sector, rest as 'Others'.
        Ensures that within each sector: sum(TopN + Others) == sum(Raw sector).
        """
        if df_act.empty:
            return df_act

        aggregated_rows = []
        sectors = list(df_act["isic_section"].unique())

        for sector in sectors:
            sector_df = df_act[df_act["isic_section"] == sector].copy()
            sector_df.sort_values("abs_share_%", ascending=False, inplace=True)

            if len(sector_df) > self.top_processes_per_sector:
                top_df = sector_df.iloc[: self.top_processes_per_sector].copy()
                others_df = sector_df.iloc[self.top_processes_per_sector:].copy()

                others_amt = others_df["direct_contribution"].sum()
                others_row = {
                    "activity_key": "Others",
                    "database": "aggregated",
                    "name": f"Others ({len(others_df)} processes)",
                    "reference_product": "aggregated",
                    "location": "aggregated",
                    "unit": "aggregated",
                    "isic_division": "NA",
                    "isic_section": sector,
                    "direct_contribution": others_amt,
                    "share_%": others_df["share_%"].sum(),
                    "abs_share_%": others_df["abs_share_%"].sum(),
                }

                aggregated_rows.extend(top_df.to_dict('records'))
                aggregated_rows.append(others_row)
            else:
                aggregated_rows.extend(sector_df.to_dict('records'))

        result_df = pd.DataFrame(aggregated_rows)
        result_df.sort_values(["isic_section", "abs_share_%"], ascending=[True, False], inplace=True)
        result_df["cum_abs_share_%"] = result_df.groupby("isic_section", dropna=False)["abs_share_%"].cumsum()

        # Integrity check
        eps = 1e-7
        for sector in sectors:
            raw_sum = df_act.loc[df_act["isic_section"] == sector, "direct_contribution"].sum()
            agg_sum = result_df.loc[result_df["isic_section"] == sector, "direct_contribution"].sum()
            if abs(raw_sum - agg_sum) > eps:
                print(f"  [WARN] Aggregation mismatch in sector '{sector}': raw={raw_sum:.6g}, agg={agg_sum:.6g}")

        return result_df

    def _aggregate_by_sector(self, df_act: pd.DataFrame, impact_unit: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Aggregate by ISIC section and division, adding shares and cumulative shares."""
        if df_act.empty:
            return df_act, df_act
        by_sec = df_act.groupby("isic_section", dropna=False)["direct_contribution"].sum().reset_index()
        by_div = df_act.groupby("isic_division", dropna=False)["direct_contribution"].sum().reset_index()
        total_signed = df_act["direct_contribution"].sum()
        total_abs = df_act["direct_contribution"].abs().sum()
        for d in (by_sec, by_div):
            d["share_%"] = d["direct_contribution"] / total_signed * 100.0 if total_signed else 0.0
            d["abs_share_%"] = d["direct_contribution"].abs() / total_abs * 100.0 if total_abs else 0.0
            d["unit"] = impact_unit
            d.sort_values("abs_share_%", ascending=False, inplace=True)
            d["cum_abs_share_%"] = d["abs_share_%"].cumsum()
        return by_sec, by_div

    def _create_sector_visualizations(self, df_sectors: pd.DataFrame, method_name: str,
                                      total_impact: float, impact_unit: str,
                                      save_path: Optional[Path] = None):
        """
        Create normalized and absolute sector contribution visualizations.

        UPDATED: No sector names printed on the bars; names appear only in the legend
        (with % and absolute contribution). Uses a clean tab20 palette and a larger legend.
        """
        if df_sectors.empty:
            return

        # Prepare data: top 15 sectors by absolute share
        df_viz = df_sectors.sort_values("abs_share_%", ascending=False).head(15).copy()
        df_viz['sector_clean'] = df_viz['isic_section'].apply(
            lambda x: x.split(' — ')[1] if ' — ' in str(x) else str(x)
        )

        # Colors: tab20 (distinct, readable); repeat safely if needed
        cmap = plt.get_cmap("tab20")
        colors = [cmap(i % 20) for i in range(len(df_viz))]

        # Figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

        # ---------------- Normalized (100%) stacked bar ----------------
        bottom = 0.0
        for i, (_, row) in enumerate(df_viz.iterrows()):
            height = row['abs_share_%']  # percentage
            ax1.bar(0, height, bottom=bottom, color=colors[i],
                    width=0.6, edgecolor='black', linewidth=0.4)
            bottom += height

        ax1.set_ylim(0, 100)
        ax1.set_xlim(-0.6, 0.6)
        ax1.set_ylabel('Contribution (%)', fontsize=12)
        ax1.set_title('Normalized sector contributions (100%)', fontsize=14, fontweight='bold')
        ax1.set_xticks([])
        ax1.grid(axis='y', alpha=0.3)

        # ---------------- Absolute stacked bar ----------------
        bottom = 0.0
        for i, (_, row) in enumerate(df_viz.iterrows()):
            height = abs(row['direct_contribution'])
            ax2.bar(0, height, bottom=bottom, color=colors[i],
                    width=0.6, edgecolor='black', linewidth=0.4)
            bottom += height

        ymax = abs(total_impact) * 1.05 if total_impact != 0 else bottom * 1.05 or 1.0
        ax2.set_ylim(0, ymax)
        ax2.set_xlim(-0.6, 0.6)
        ax2.set_ylabel(f'Impact ({impact_unit})', fontsize=12)
        ax2.set_title(f'Absolute sector contributions\nTotal: {total_impact:.3g} {impact_unit}',
                      fontsize=14, fontweight='bold')
        ax2.set_xticks([])
        ax2.grid(axis='y', alpha=0.3)

        # ---------------- Legend (only place where sector names appear) ----------------
        # Include % and absolute contributions in legend labels
        legend_labels = [
            f"{r['sector_clean']} — {r['abs_share_%']:.1f}% ({abs(r['direct_contribution']):.3g} {impact_unit})"
            for _, r in df_viz.iterrows()
        ]
        legend_handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor=colors[i], edgecolor='black', linewidth=0.4)
            for i in range(len(df_viz))
        ]
        fig.legend(
            legend_handles, legend_labels,
            loc='upper center', bbox_to_anchor=(0.5, -0.06),
            ncol=min(4, len(df_viz)),
            frameon=False, fontsize=10
        )

        fig.suptitle(f'Sector analysis — {method_name}', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()

        if save_path:
            safe_method = _sanitize_filename(method_name.replace("/", "_"))
            viz_path = save_path.parent / f"{save_path.stem}_sectors_{safe_method}.png"
            plt.savefig(str(viz_path), dpi=300, bbox_inches='tight')  # 300 DPI + safe path
            print(f"  Saved sector visualization to: {viz_path}")

        plt.show()
        plt.close()

    # ---- Interactive classification ----

    def _prompt_classify_unclassified(self, df_act: pd.DataFrame):
        if not self.interactive_enabled or df_act.empty:
            return

        candidates = df_act[
            (df_act["isic_section"] == "Unclassified") &
            (df_act["abs_share_%"] >= self.prompt_abs_cutoff * 100.0)
        ].copy()
        if candidates.empty:
            return

        print("\n--- Interactive classification for 'Unclassified' activities ---")
        print(f"(Only showing activities with abs share >= {self.prompt_abs_cutoff:.4f})")
        print("Enter one of:")
        print("  • div <01..99>        -> assign ISIC division (e.g., 'div 35')")
        print("  • sec <A..U>          -> assign ISIC section letter (e.g., 'sec D')")
        print("  • label <free text>   -> assign a custom sector label")
        print("  • skip                -> skip this activity")
        print("  • quit                -> stop prompting\n")

        for _, row in candidates.iterrows():
            key_txt = row["activity_key"]
            name = row["name"]
            loc = row["location"]
            dbn = row.get("database", "")
            abs_pct = row["abs_share_%"]
            print(f"\nUnclassified ({abs_pct:.3f}%): \"{name}\" | loc={loc} | db={dbn}")
            while True:
                ans = input("Classify [div NN | sec L | label TEXT | skip | quit]: ").strip()
                if not ans:
                    continue
                cmd, *rest = ans.split(maxsplit=1)
                cmd = cmd.lower()
                if cmd == "quit":
                    return
                if cmd == "skip":
                    break
                if cmd == "div" and rest:
                    m = re.match(r"^\s*(\d{1,2})\s*$", rest[0])
                    if m:
                        d = int(m.group(1))
                        if 1 <= d <= 99:
                            self._set_activity_override_from_key_text(key_txt, ActivityOverride(division=d))
                            print(f"  → set ISIC division {d:02d}")
                            break
                    print("  ! Invalid division. Enter 1..99, e.g., 'div 35'")
                    continue
                if cmd == "sec" and rest:
                    letter = rest[0].strip().upper()
                    if letter in ISIC_SECTIONS:
                        self._set_activity_override_from_key_text(key_txt, ActivityOverride(section_letter=letter))
                        print(f"  → set ISIC section {letter}")
                        break
                    print("  ! Invalid section. Enter a letter A..U, e.g., 'sec D'")
                    continue
                if cmd == "label" and rest:
                    label = rest[0].strip()
                    if label:
                        self._set_activity_override_from_key_text(key_txt, ActivityOverride(custom_sector=label))
                        print(f"  → set custom sector label '{label}'")
                        break
                    print("  ! Provide a non-empty label.")
                    continue
                print("  ! Invalid input. Try again.")

    def _set_activity_override_from_key_text(self, key_text: str, ov: ActivityOverride):
        """Parse a string key like '(\"db\",\"code\")' and store the override."""
        try:
            key = eval(key_text)  # ("db","code")
            self.activity_overrides_by_key[key] = ov
        except Exception:
            m = re.match(r'^\(\s*[\"\'](.+?)[\"\']\s*,\s*[\"\'](.+?)[\"\']\s*\)\s*$', key_text)
            if m:
                key = (m.group(1), m.group(2))
                self.activity_overrides_by_key[key] = ov

    def _maybe_autosave_activity_overrides(self):
        if not self.activity_overrides_by_key or not self.activity_overrides_autosave_path:
            return
        path = self.activity_overrides_autosave_path

        if path.exists():
            ans = input(f"\nAutosave: '{path}' exists. Overwrite? [y/N]: ").strip().lower()
            if ans != "y":
                print("Skipped autosave.")
                return

        rows = []
        for key, ov in self.activity_overrides_by_key.items():
            try:
                act = bd.get_activity(key)
                name = act.get("name")
                dbn = act.get("database")
                loc = act.get("location")
            except Exception:
                name = dbn = loc = ""
            rows.append({
                "activity_key": str(key),
                "isic_division": ov.division if ov.division is not None else "",
                "section_letter": ov.section_letter if ov.section_letter else "",
                "custom_sector": ov.custom_sector if ov.custom_sector else "",
                "name": name, "database": dbn, "location": loc,
            })
        df = pd.DataFrame(rows, columns=[
            "activity_key", "isic_division", "section_letter", "custom_sector", "name", "database", "location"
        ])
        df.to_csv(path, index=False)
        print(f"Autosaved {len(rows)} interactive classifications to '{path}'.")

    # ---- Public: run ----

    def run_analysis(self, amount: float = 1.0, output_path: Optional[str] = None,
                     create_visualizations: bool = True):
        """Run analysis for FU = amount * selected activity; write Excel and create visualizations."""
        if not self.project:
            raise RuntimeError("No project selected. Call select_project() first.")
        bw_projects.set_current(self.project)

        if not self.db_name or not self.activity:
            raise RuntimeError("Call select_database() and select_process() first.")
        if not self.methods:
            all_methods = list(bd.methods)
            ef_mid = _collect_ef31_midpoints_only(all_methods)
            if ef_mid:
                self.methods = ef_mid
                print(f"\n(Info) No methods selected; defaulting to {len(ef_mid)} EF v3.1 midpoint methods (excluding no-LT and EPD variants).")
            else:
                raise RuntimeError("No methods selected and no EF v3.1 midpoints found. Use select_methods().")

        self.division_overrides = load_sector_overrides(self.overrides_csv)

        if not output_path:
            from datetime import datetime
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            output_path = f"sectoral_results_{ts}.xlsx"
        output_path = Path(output_path)

        # Reset mapping for this run
        self.activity_sector_map = {}

        summary_rows = []
        all_sectors_summary = []  # Collect sector summaries across all methods

        with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
            workbook = writer.book
            fmt_pct = workbook.add_format({"num_format": "0.00"})
            fmt_num = workbook.add_format({"num_format": "0.000"})
            fmt_wide = 36

            for m in self.methods:
                method_label = " / ".join(m)
                print(f"\n- LCIA method: {method_label}")

                bw_projects.set_current(self.project)

                demand = {self.activity: float(amount)}
                lca = bc.LCA(demand, method=m)
                lca.lci()
                lca.lcia()

                # Method unit
                try:
                    method_obj = bd.Method(m)
                    method_metadata = method_obj.metadata
                    impact_unit = method_metadata.get('unit', 'units')
                except Exception:
                    impact_unit = 'units'

                total = float(lca.score)
                contrib = self._compute_direct_contributions(lca)
                total_from_parts = float(contrib.sum())
                residual = total - total_from_parts
                rel_residual = abs(residual) / (abs(total) + 1e-30)

                # Build raw activities (DISPLAY)
                df_act_raw = self._build_activity_df(lca, contrib)

                # Optional interactive classification
                self._prompt_classify_unclassified(df_act_raw)
                if self.interactive_enabled and self.activity_overrides_by_key:
                    df_act_raw = self._build_activity_df(lca, contrib)

                # Build full, UNFILTERED table to publish the sector map
                df_act_full = self._build_activity_df_full_no_filters(lca, contrib)
                try:
                    for _, r in df_act_full[["activity_key", "isic_section"]].iterrows():
                        kk = _sx_extract_key(r["activity_key"])
                        if kk is not None:
                            self.activity_sector_map[kk] = str(r["isic_section"])
                except Exception as e:
                    print(f"[SectorLCA] WARNING: could not build activity_sector_map: {e}")

                # Aggregated: Top-N per sector (+ Others)
                df_act_agg = self._aggregate_top_processes_per_sector(df_act_raw)

                # Sector & division aggregates
                by_sec, by_div = self._aggregate_by_sector(df_act_raw, impact_unit=impact_unit)

                # Collect for combined multi-method summary
                for _, row in by_sec.iterrows():
                    all_sectors_summary.append({
                        "Method": method_label,
                        "Method Unit": impact_unit,
                        "Sector": row["isic_section"],
                        "Impact": row["direct_contribution"],
                        "Share_%": row["share_%"],
                        "Abs_Share_%": row["abs_share_%"]
                    })

                # Sheet names
                base = _sanitize_sheet_name(method_label) or "Method"
                sh_sec = _sanitize_sheet_name(f"{base}-Sectors")
                sh_div = _sanitize_sheet_name(f"{base}-Divisions")
                sh_raw = _sanitize_sheet_name(f"{base}-ActivitiesRaw")
                sh_agg = _sanitize_sheet_name(f"{base}-Top{self.top_processes_per_sector}PerSector")

                # Write sheets
                by_sec.to_excel(writer, sheet_name=sh_sec, index=False)
                by_div.to_excel(writer, sheet_name=sh_div, index=False)
                df_act_raw.to_excel(writer, sheet_name=sh_raw, index=False)
                df_act_agg.to_excel(writer, sheet_name=sh_agg, index=False)

                # Format sheets (no Excel filters/tables; just widths and number formats)
                for sh, df in [(sh_sec, by_sec), (sh_div, by_div), (sh_raw, df_act_raw), (sh_agg, df_act_agg)]:
                    ws = writer.sheets[sh]
                    ws.freeze_panes(1, 0)
                    for i, col in enumerate(df.columns):
                        width = max(min(int(df[col].astype(str).str.len().quantile(0.9)) + 2, 60), 10)
                        if any(k in col.lower() for k in ["name", "reference", "sector"]):
                            width = max(width, fmt_wide)
                        ws.set_column(i, i, width)
                        if col.lower().endswith("_%"):
                            ws.set_column(i, i, width, fmt_pct)
                        if col.lower() in {"direct_contribution", "impact"}:
                            ws.set_column(i, i, width, fmt_num)
                        if col.lower() == "cum_abs_share_%":
                            ws.set_column(i, i, width, fmt_pct)

                # Visualizations
                if create_visualizations and not by_sec.empty:
                    self._create_sector_visualizations(by_sec, method_label, total, impact_unit, output_path)

                # Method-level summary / diagnostics
                summary_rows.append({
                    "Method": method_label,
                    "Unit": impact_unit,
                    "Total impact": total,
                    "Sum of direct parts": total_from_parts,
                    "Residual (Total - Parts)": residual,
                    "Residual relative": rel_residual,
                    "Interactive classifications applied": bool(self.activity_overrides_by_key),
                    "Top N per sector": self.top_processes_per_sector,
                })

            # Combined sector summary (all methods)
            if all_sectors_summary:
                df_sector_summary = pd.DataFrame(all_sectors_summary)
                df_sector_summary.sort_values(['Method', 'Abs_Share_%'],
                                              ascending=[True, False], inplace=True)
                sh_all = "All_Sectors_Summary"
                df_sector_summary.to_excel(writer, sheet_name=sh_all, index=False)
                ws = writer.sheets[sh_all]
                ws.freeze_panes(1, 0)
                for i, col in enumerate(df_sector_summary.columns):
                    width = max(min(int(df_sector_summary[col].astype(str).str.len().quantile(0.9)) + 2, 60), 10)
                    if "sector" in col.lower():
                        width = max(width, 40)
                    ws.set_column(i, i, width)
                    if col.lower().endswith("_%"):
                        ws.set_column(i, i, width, fmt_pct)
                    if col.lower() in {"impact"}:
                        ws.set_column(i, i, width, fmt_num)

            # Summary (metadata + method diagnostics)
            meta = {
                "Project": self.project,
                "Database": self.db_name,
                "Activity name": self.activity.get("name"),
                "Reference product": self.activity.get("reference product"),
                "Location": self.activity.get("location"),
                "Unit": self.activity.get("unit"),
                "Amount": float(amount),
                "Division overrides CSV": str(self.overrides_csv) if self.overrides_csv else "",
                "Interactive classification": self.interactive_enabled,
                "Prompt min abs-share": self.prompt_abs_cutoff,
                "Table min abs-share": self.min_abs_share,
                "Top activities limit": self.top_activities,
                "Top processes per sector": self.top_processes_per_sector,
                "Autosave path": str(self.activity_overrides_autosave_path) if self.activity_overrides_autosave_path else "",
            }
            df_meta = pd.DataFrame([meta]).T.reset_index()
            df_meta.columns = ["Field", "Value"]
            df_sum = pd.DataFrame(summary_rows)

            sh_summary = "Summary"
            df_meta.to_excel(writer, sheet_name=sh_summary, index=False, startrow=0)
            df_sum.to_excel(writer, sheet_name=sh_summary, index=False, startrow=len(df_meta) + 2)
            ws = writer.sheets[sh_summary]
            ws.freeze_panes(1, 0)
            ws.set_column(0, 0, 32)
            ws.set_column(1, 1, 60)
            for i, col in enumerate(df_sum.columns):
                width = max(min(int(df_sum[col].astype(str).str.len().quantile(0.9)) + 2, 60), 10)
                ws.set_column(i, i, width)
                if ("residual" in col.lower()) or ("total impact" in col.lower()) or ("sum of direct parts" in col.lower()):
                    ws.set_column(i, i, width, fmt_num)

        self._maybe_autosave_activity_overrides()

        print(f"\n✓ Done. Wrote Excel to: {output_path.resolve()}")

    # ADDED: tiny getter emission.py will call
    def get_sector_map(self) -> Dict[Tuple[str, str], str]:
        """Final activity→sector labels used in the last run."""
        return dict(self.activity_sector_map)

# ---------------------------
# CLI entrypoint
# ---------------------------

def _cli_main():
    print("\n=== Sector-of-emitter LCA (ISIC-based) ===\n")
    analyzer = SectorLCA()
    analyzer.select_project()     # ALWAYS prompts (no auto-creation)
    analyzer.select_database()
    analyzer.select_process()
    analyzer.select_methods()

    yn = input("\nEnable interactive classification for 'Unclassified' activities? [Y/n]: ").strip().lower()
    if yn != "n":
        try:
            cutoff = float(input("Minimum abs share to prompt (0..1, default 0.001): ").strip() or "0.001")
        except Exception:
            cutoff = 0.001
        analyzer.enable_interactive_classification(True, cutoff)
        ap = input("Autosave interactive classifications to CSV (path or blank to skip): ").strip()
        if ap:
            analyzer.set_activity_overrides_autosave_path(ap)

    over = input("\nLoad ISIC division→custom sector overrides CSV? [y/N]: ").strip().lower() == "y"
    if over:
        p = input("Enter CSV path (division, custom_sector): ").strip()
        if p:
            analyzer.set_overrides_csv(p)

    try:
        min_abs_share = float(input("\nMinimum abs share (0..1) to keep activities in *tables* (default 0): ").strip() or "0")
    except Exception:
        min_abs_share = 0.0
    try:
        top_acts = int(input("Limit number of top activities in table (default 2000): ").strip() or "2000")
    except Exception:
        top_acts = 2000
    analyzer.set_cutoffs(min_abs_share, top_acts)

    try:
        top_n = int(input(f"Top processes to keep *per sector* (default {analyzer.top_processes_per_sector}): ").strip() or analyzer.top_processes_per_sector)
    except Exception:
        top_n = analyzer.top_processes_per_sector
    analyzer.set_top_per_sector(top_n)

    try:
        amount = float(input("\nFunctional unit amount (default 1.0): ").strip() or "1.0")
    except Exception:
        amount = 1.0

    viz = input("\nCreate visualizations? [Y/n]: ").strip().lower()
    create_viz = viz != "n"

    outp = input("Output Excel filename (blank for auto): ").strip() or None
    analyzer.run_analysis(amount=amount, output_path=outp, create_visualizations=create_viz)

if __name__ == "__main__":
    _cli_main()
