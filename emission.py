#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
emission.py — Per-sector flow breakdown (flow-first), Excel without tables/filters.

- Class: FlowBreakdownBySector
- API:   FlowBreakdownBySector.from_analyzer(analyzer) -> instance
         instance.run(amount=1.0, output_path="emission_flow_breakdown.xlsx", create_visualizations=True)

Design choices:
- No plots.
- No Excel Tables or auto-filters (prevents "file is corrupt" issues).
- Robust activity key handling across Brightway versions.
- Sector labels: first from analyzer.get_sector_map() / analyzer.activity_sector_map,
  then fallback ISIC classification from the activity's 'classifications'.

Requires: bw2data, bw2calc, numpy, pandas, scipy, openpyxl
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import re, os
import numpy as np
import pandas as pd
import scipy.sparse as sp

import bw2data as bd
import bw2calc as bc

from openpyxl.utils import get_column_letter

Key = Tuple[str, str]

# ---------------- ISIC helpers (fallback labelling like sector.py) ----------------
ISIC_SECTIONS: Dict[str, Tuple[str, range]] = {
    "A": ("Agriculture, forestry and fishing", range(1, 4)),
    "B": ("Mining and quarrying", range(5, 10)),
    "C": ("Manufacturing", range(10, 34)),
    "D": ("Electricity, gas, steam and air conditioning supply", range(35, 36)),
    "E": ("Water supply; sewerage, waste management and remediation", range(36, 40)),
    "F": ("Construction", range(41, 44)),
    "G": ("Wholesale and retail trade; repair of motor vehicles", range(45, 48)),
    "H": ("Transportation and storage", range(49, 54)),
    "I": ("Accommodation and food service activities", range(55, 57)),
    "J": ("Information and communication", range(58, 64)),
    "K": ("Financial and insurance activities", range(64, 67)),
    "L": ("Real estate activities", range(68, 69)),
    "M": ("Professional, scientific and technical activities", range(69, 76)),
    "N": ("Administrative and support service activities", range(77, 83)),
    "O": ("Public administration and defence; social security", range(84, 85)),
    "P": ("Education", range(85, 86)),
    "Q": ("Human health and social work activities", range(86, 89)),
    "R": ("Arts, entertainment and recreation", range(90, 94)),
    "S": ("Other service activities", range(94, 97)),
    "T": ("Households as employers; undifferentiated activities", range(97, 99)),
    "U": ("Extraterritorial organizations and bodies", range(99, 100)),
}

def _isic_division_from_text(text: str) -> Optional[int]:
    if not text: return None
    s = str(text).strip()
    m = re.search(r"^(\d{2})\d{2}:", s) or re.search(r"^0(\d)\d{2}:", s) \
        or re.search(r"^(\d{1,2}):", s) or re.search(r"\b(\d{1,2})\b", s)
    if m:
        div = int(m.group(1))
        if 1 <= div <= 99: return div
    return None

def _isic_section_from_division(division: int) -> Tuple[str, str]:
    for letter, (name, rng) in ISIC_SECTIONS.items():
        if division in rng: return letter, name
    return "?", "Unclassified"

def _isic_section_letter_from_text(text: str) -> Optional[str]:
    if not text: return None
    m = re.search(r"(^|\b|\s)([A-U])(\b|\s|[—\-:;,])", str(text))
    return m.group(2) if m else None

def _extract_isic_from_classifications(classifications) -> Tuple[Optional[int], Optional[str]]:
    if not classifications: return None, None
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
    for k, v in pairs:
        if "isic" in re.sub(r"[^a-z0-9]", "", k.lower()):
            if (d := _isic_division_from_text(v)) is not None: return d, None
            if (L := _isic_section_letter_from_text(v)) is not None: return None, L
    for _, v in pairs:
        if "isic" in v.lower():
            if (d := _isic_division_from_text(v)) is not None: return d, None
            if (L := _isic_section_letter_from_text(v)) is not None: return None, L
    return None, None

# ---------------- small helpers ----------------
def _sx_extract_key(obj: Any) -> Optional[Key]:
    if obj is None: return None
    if isinstance(obj, tuple) and len(obj) == 2 and all(isinstance(t, str) for t in obj): return obj
    if hasattr(obj, "key"):
        try:
            k = obj.key
            if isinstance(k, tuple) and len(k) == 2: return (str(k[0]), str(k[1]))
        except Exception: pass
    if hasattr(obj, "get"):
        try:
            db = obj.get("database"); code = obj.get("code")
            if db and code: return (str(db), str(code))
        except Exception: pass
    if isinstance(obj, str) and obj.startswith("(") and obj.endswith(")"):
        import ast
        try:
            t = ast.literal_eval(obj)
            if isinstance(t, tuple) and len(t) == 2: return (str(t[0]), str(t[1]))
        except Exception: pass
    return None

def _index_to_key_maps(lca: bc.LCA) -> Tuple[Dict[int, Any], Dict[int, Any]]:
    # Technosphere/activity dict
    tech_map = getattr(lca, "activity_dict", None) or getattr(lca, "technosphere_dict", None) \
               or getattr(getattr(lca, "dicts", None) or {}, "technosphere", None)
    bio_map  = getattr(lca, "biosphere_dict", None) or getattr(getattr(lca, "dicts", None) or {}, "biosphere", None)
    tech_map = tech_map or {}
    bio_map  = bio_map or {}
    tech_idx_to_key = {idx: key for key, idx in tech_map.items()}
    bio_idx_to_key  = {idx: key for key, idx in bio_map.items()}
    return tech_idx_to_key, bio_idx_to_key

def _safe_sheet_name(base: str, tag: str, used: set) -> str:
    base = re.sub(r"[:\\/?*\[\]]", "_", base)
    name = f"{base} - {tag}"
    if len(name) > 31:
        keep = 31 - len(base) - 3
        tag = tag[: max(1, keep)]
        name = f"{base} - {tag}"
        if len(name) > 31: name = name[:31]
    original = name; i = 1
    while name in used:
        suffix = f"_{i}"; name = (original[: 31 - len(suffix)]) + suffix; i += 1
    used.add(name); return name

def _sanitize_tag(method: Tuple[str, ...], max_len: int = 20) -> str:
    tag = "__".join(method); tag = re.sub(r"[^A-Za-z0-9]+", "_", tag)
    return (tag[:max_len] or "Method")

def _bold_headers_and_autosize(ws):
    # Bold row 1 and autosize columns; NO filters, NO tables
    for cell in ws[1]:
        if cell.value is not None:
            cell.font = cell.font.copy(bold=True)
    ws.freeze_panes = "A2"
    # autosize
    col_widths = {}
    for row in ws.iter_rows(values_only=False):
        for j, cell in enumerate(row, start=1):
            v = "" if cell.value is None else str(cell.value)
            col_widths[j] = max(col_widths.get(j, 0), min(len(v) + 2, 60))
    for j, w in col_widths.items():
        ws.column_dimensions[get_column_letter(j)].width = max(10, w)

def _format_numbers(ws, percent_cols: List[str], number_cols: List[str]):
    headers = [c.value for c in ws[1]]
    name_to_idx = {h: i+1 for i, h in enumerate(headers)}
    pct_fmt = "0.00%"; num_fmt = "#,##0.0000"
    for h in percent_cols + number_cols:
        if h not in name_to_idx: continue
        j = name_to_idx[h]
        for cell in ws.iter_rows(min_row=2, min_col=j, max_col=j):
            for c in cell:
                c.number_format = pct_fmt if h in percent_cols else num_fmt

# ---------------- configuration ----------------
@dataclass
class EmissionConfig:
    include_resource_flows: bool = True
    min_abs_char_amount: float = 0.0     # not used unless you set it > 0
    excel_path: str = "emission_flow_breakdown.xlsx"
    top_per_sector: Optional[int] = None # not used unless you set it
    aggregate_by_flow_name: bool = False # not used unless you set it

# ---------------- engine for a single method ----------------
class _SingleMethodEngine:
    def __init__(self, fu: Dict[Key, float], method: Tuple[str, ...], sector_map: Dict[Any, str], cfg: EmissionConfig):
        self.fu = fu
        self.method = method
        self.sector_map = sector_map or {}
        self.cfg = cfg
        self.lca: Optional[bc.LCA] = None
        self.x = None; self.B = None; self.Q = None; self.QB = None
        self.tech_idx_to_key: Dict[int, Any] = {}
        self.bio_idx_to_key: Dict[int, Any] = {}

    def build(self):
        self.lca = bc.LCA(self.fu, method=self.method); self.lca.lci(); self.lca.lcia()
        self.x = self.lca.supply_array.copy()
        self.B = self.lca.biosphere_matrix.tocsr()
        self.Q = self.lca.characterization_matrix.tocsr()
        self.QB = (self.Q @ self.B).tocsr()
        self.tech_idx_to_key, self.bio_idx_to_key = _index_to_key_maps(self.lca)

    def _fallback_sector_from_activity(self, key: Any) -> str:
        """If analyzer didn't provide a label for this activity, try ISIC from classifications."""
        try:
            act = bd.get_activity(key)
        except Exception:
            return "Unclassified"
        # 1) analyzer-provided label?
        k2 = _sx_extract_key(key) or key
        if k2 in self.sector_map: return str(self.sector_map[k2])
        if isinstance(k2, tuple) and str(k2) in self.sector_map: return str(self.sector_map[str(k2)])
        # 2) dataset-based fallback
        try:
            division, section_letter = _extract_isic_from_classifications(act.get("classifications"))
        except Exception:
            division, section_letter = None, None
        if division is not None:
            L, N = _isic_section_from_division(division)
            return f"{L} — {N}"
        if section_letter is not None:
            N = ISIC_SECTIONS.get(section_letter, ("Unclassified", range(0)))[0]
            return f"{section_letter} — {N}"
        return "Unclassified"

    def _sector_label(self, j: int) -> str:
        key = self.tech_idx_to_key.get(j)
        # direct map first
        if key in self.sector_map: return str(self.sector_map[key])
        k2 = _sx_extract_key(key)
        if k2 and k2 in self.sector_map: return str(self.sector_map[k2])
        if k2 and str(k2) in self.sector_map: return str(self.sector_map[str(k2)])
        # fallback classifier
        return self._fallback_sector_from_activity(key)

    def per_process(self) -> pd.DataFrame:
        d = np.asarray(self.QB.sum(axis=0)).ravel()
        c = d * self.x
        rows = []
        for j, contrib in enumerate(c):
            key = self.tech_idx_to_key.get(j)
            try:
                act = bd.get_activity(key)
                nm = act.get("name", "<no name>")
                rp = act.get("reference product", act.get("reference_product", ""))
                loc = act.get("location", "")
                unit = act.get("unit", "")
            except Exception:
                nm = "<unknown>"; rp = loc = unit = ""
            rows.append({
                "activity_key": str(_sx_extract_key(key) or key),
                "name": nm, "reference_product": rp, "location": loc, "unit": unit,
                "sector": self._sector_label(j),
                "x": float(self.x[j]), "d_per_unit": float(d[j]), "contribution": float(contrib),
            })
        return pd.DataFrame(rows)

    def flow_by_sector(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        sec_to_J: Dict[str, List[int]] = {}
        for j in range(self.x.shape[0]):
            sec_to_J.setdefault(self._sector_label(j), []).append(j)

        rows_det, rows_tot = [], []
        fmeta_cache: Dict[Any, Tuple[str, str, str, str, str]] = {}

        for sector, J in sec_to_J.items():
            if not J: continue
            xJ = self.x[J]
            e_k = np.asarray(self.B[:, J] @ xJ).ravel()
            s_k = np.asarray(self.QB[:, J] @ xJ).ravel()
            rows_tot.append({"sector": sector, "sector_total": float(s_k.sum())})

            nz = np.flatnonzero(s_k)
            for i in nz:
                char_amt = float(s_k[i])
                if self.cfg.min_abs_char_amount and abs(char_amt) < self.cfg.min_abs_char_amount:
                    continue
                fkey = self.bio_idx_to_key.get(i)
                if fkey not in fmeta_cache:
                    try:
                        flow = bd.get_activity(fkey)
                        name = flow.get("name", "<no name>")
                        cats = flow.get("categories", ()) or ()
                        comp = cats[0] if len(cats) >= 1 else ""
                        subc = cats[1] if len(cats) >= 2 else ""
                        unit = flow.get("unit", "")
                        ftype = flow.get("type", "")
                        fmeta_cache[fkey] = (name, comp, subc, unit, ftype)
                    except Exception:
                        fmeta_cache[fkey] = ("<unknown>", "", "", "", "")
                name, comp, subc, unit, ftype = fmeta_cache[fkey]
                # include all flows by default (resource + emissions); set include_resource_flows=False to trim
                if (not self.cfg.include_resource_flows) and ((ftype and ftype.lower() != "emission") or (comp.lower().startswith("natural resource"))):
                    continue
                rows_det.append({
                    "sector": sector, "flow_key": str(fkey), "flow_name": name,
                    "compartment": comp, "subcompartment": subc, "unit": unit,
                    "unchar_amount": float(e_k[i]), "char_amount": char_amt,
                })

        df_det = pd.DataFrame(rows_det)
        df_tot = pd.DataFrame(rows_tot).groupby("sector", as_index=False)["sector_total"].sum()

        # Overall per-flow totals (traditional flow shares)
        s_all = np.asarray(self.QB @ self.x).ravel()
        e_all = np.asarray(self.B  @ self.x).ravel()
        total = float(s_all.sum())
        rows_all, fmeta_cache2 = [], {}
        nz = np.flatnonzero(s_all)
        for i in nz:
            fkey = self.bio_idx_to_key.get(i)
            if fkey not in fmeta_cache2:
                try:
                    flow = bd.get_activity(fkey)
                    name = flow.get("name", "<no name>")
                    cats = flow.get("categories", ()) or ()
                    comp = cats[0] if len(cats) >= 1 else ""
                    subc = cats[1] if len(cats) >= 2 else ""
                    unit = flow.get("unit", "")
                    ftype = flow.get("type", "")
                    fmeta_cache2[fkey] = (name, comp, subc, unit, ftype)
                except Exception:
                    fmeta_cache2[fkey] = ("<unknown>", "", "", "", "")
            name, comp, subc, unit, ftype = fmeta_cache2[fkey]
            if (not self.cfg.include_resource_flows) and ((ftype and ftype.lower() != "emission") or (comp.lower().startswith("natural resource"))):
                continue
            char_amt = float(s_all[i])
            rows_all.append({
                "flow_key": str(fkey), "flow_name": name, "compartment": comp, "subcompartment": subc,
                "unit": unit, "unchar_amount": float(e_all[i]), "char_amount": char_amt,
                "share_of_total": (char_amt / total) if total else 0.0,
            })
        df_all = pd.DataFrame(rows_all).sort_values("char_amount", ascending=False).reset_index(drop=True)
        return df_det, df_tot, df_all

    def summary(self, df_per_process: pd.DataFrame) -> pd.DataFrame:
        score = float(self.lca.score)
        sum_perproc = float(df_per_process["contribution"].sum())
        return pd.DataFrame([{
            "method": " / ".join(self.method),
            "bw_method_score": score,
            "sum_per_process": sum_perproc,
            "residual_bw_minus_per_process": score - sum_perproc,
            "relative_residual_per_process": ((score - sum_perproc) / score) if score else 0.0,
        }])

# ---------------- public API ----------------
@dataclass
class EmissionConfigPublic:
    include_resource_flows: bool = True
    min_abs_char_amount: float = 0.0
    excel_path: str = "emission_flow_breakdown.xlsx"
    top_per_sector: Optional[int] = None
    aggregate_by_flow_name: bool = False

class FlowBreakdownBySector:
    def __init__(self, fu: Dict[Key, float], methods: List[Tuple[str, ...]],
                 sector_map: Optional[Dict[Any, str]] = None,
                 config: Optional[EmissionConfigPublic] = None):
        self.fu = fu
        self.methods = methods
        self.sector_map = sector_map or {}
        self.cfg = config or EmissionConfigPublic()

    def set_top_per_sector(self, n: int):
        self.cfg.top_per_sector = int(n)

    def run(self, amount: float = 1.0, output_path: Optional[str] = None, create_visualizations: bool = True):
        del create_visualizations
        excel_path = output_path or self.cfg.excel_path
        fu_scaled = {k: v * amount for k, v in self.fu.items()}

        results = []
        for method in self.methods:
            engine = _SingleMethodEngine(
                fu_scaled, method, self.sector_map,
                EmissionConfig(
                    include_resource_flows=self.cfg.include_resource_flows,
                    min_abs_char_amount=self.cfg.min_abs_char_amount,
                    excel_path=self.cfg.excel_path,
                    top_per_sector=self.cfg.top_per_sector,
                    aggregate_by_flow_name=self.cfg.aggregate_by_flow_name,
                )
            )
            engine.build()
            df_per = engine.per_process()
            df_det, df_tot, df_all = engine.flow_by_sector()
            df_sum = engine.summary(df_per)

            # Ensure sector totals equal per-process sum (and compute shares)
            grand = float(df_per["contribution"].sum())
            abs_sum = float(df_per["contribution"].abs().sum()) or 1.0
            df_tot = df_tot.sort_values("sector_total", ascending=False).reset_index(drop=True)
            df_tot.insert(0, "rank", np.arange(1, len(df_tot) + 1))
            df_tot["share_of_total"] = df_tot["sector_total"] / grand if grand else 0.0
            df_tot["abs_share_of_total"] = df_tot["sector_total"].abs() / abs_sum

            results.append({
                "method": method, "tag": _sanitize_tag(method),
                "df_summary": df_sum, "df_per": df_per,
                "df_tot": df_tot, "df_det": df_det, "df_all": df_all
            })

        # Write Excel AFTER successful computation
        used_sheet_names = set()
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            for res in results:
                tag = res["tag"]
                sheets = [
                    ("Summary",       res["df_summary"]),
                    ("PerProcess",    res["df_per"]),
                    ("SectorTotals",  res["df_tot"]),
                ]
                if res["df_det"] is not None and not res["df_det"].empty:
                    sheets.append(("SectorFlowDetailed", res["df_det"]))
                if res["df_all"] is not None and not res["df_all"].empty:
                    sheets.append(("FlowTotalsAll", res["df_all"]))

                for base, df in sheets:
                    sname = _safe_sheet_name(base, tag, used_sheet_names)
                    df.to_excel(writer, index=False, sheet_name=sname)
                    ws = writer.sheets[sname]
                    _bold_headers_and_autosize(ws)

                    # number formats (no filters, no tables)
                    pct_cols = ["share_of_total", "abs_share_of_total", "relative_residual_per_process"]
                    num_cols = ["x","d_per_unit","contribution","sector_total","unchar_amount","char_amount","bw_method_score","sum_per_process","residual_bw_minus_per_process"]
                    _format_numbers(ws, pct_cols, num_cols)

        print(f"Wrote: {excel_path}")

    @classmethod
    def from_analyzer(cls, analyzer: Any,
                      include_resource_flows: bool = True,
                      min_abs_char_amount: float = 0.0,
                      aggregate_by_flow_name: bool = False,
                      excel_path: str = "emission_flow_breakdown.xlsx",
                      top_per_sector: Optional[int] = None):
        # FU
        fu = None
        for attr in ("fu", "functional_unit", "last_fu"):
            if hasattr(analyzer, attr):
                val = getattr(analyzer, attr)
                if isinstance(val, dict) and val:
                    fu = { _sx_extract_key(k): float(v) for k, v in val.items() if _sx_extract_key(k) is not None }
        if fu is None:
            key = None
            for attr in ("selected_activity","selected_process","activity","process","selected_activity_key","selected_process_key","process_key","activity_key"):
                if hasattr(analyzer, attr):
                    key = _sx_extract_key(getattr(analyzer, attr)) or key
            if key is not None:
                fu = {key: 1.0}
        if fu is None:
            raise ValueError("Could not infer FU from analyzer. Please set analyzer.fu or analyzer.selected_process.")

        # Methods
        methods: List[Tuple[str, ...]] = []
        for attr in ("selected_methods","methods","method_list","method"):
            if hasattr(analyzer, attr):
                val = getattr(analyzer, attr)
                if isinstance(val, (list, tuple)):
                    if len(val) > 0 and isinstance(val[0], (list, tuple)):
                        methods = [tuple(m) for m in val]
                    elif isinstance(val, tuple):
                        methods = [val]
                elif isinstance(val, tuple):
                    methods = [val]
        if not methods:
            raise ValueError("Could not infer LCIA methods from analyzer. Please set analyzer.selected_methods.")

        # Sector map harvest (preferred getter first)
        sector_map: Dict[Any, str] = {}
        if hasattr(analyzer, "get_sector_map"):
            try:
                m = analyzer.get_sector_map()
                if isinstance(m, dict):
                    for k, v in m.items():
                        kk = _sx_extract_key(k) or k
                        sector_map[kk] = str(v)
            except Exception:
                pass
        for attr in ("activity_sector_map", "sector_map", "activity_sector_overrides", "overrides"):
            if hasattr(analyzer, attr):
                raw = getattr(analyzer, attr)
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        kk = _sx_extract_key(k) or k
                        sector_map[kk] = str(v)

        cfg = EmissionConfigPublic(
            include_resource_flows=include_resource_flows,
            min_abs_char_amount=min_abs_char_amount,
            aggregate_by_flow_name=aggregate_by_flow_name,
            excel_path=excel_path,
            top_per_sector=top_per_sector,
        )
        return cls(fu=fu, methods=methods, sector_map=sector_map, config=cfg)

if __name__ == "__main__":
    print("Use: from emission import FlowBreakdownBySector; FlowBreakdownBySector.from_analyzer(analyzer).run(...)")
