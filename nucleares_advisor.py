import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

if os.name == "nt":
    import msvcrt
else:
    msvcrt = None  # type: ignore[assignment]

import requests
from rich import box
from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

try:
    from nucleares_mpc import HybridMPCController
except Exception:
    HybridMPCController = None  # type: ignore[assignment,misc]

BASE_URL = "http://localhost:8785"
DEFAULT_REFRESH_SECONDS = 1.0
MODEL_FILE = Path(__file__).with_name("nucleares_model.json")

# Capacità nominali serbatoi/STG in Nucleares (da VALVE_PANEL_JSON)
STG_MAX_VOLUME_L = 60000.0
RETENTION_TANK_MAX_L = 2000.0
CONDENSER_MAX_VOLUME_L = 360000.0

# Parole chiave per filtrare eventuali allarmi chimici da ALARMS_ACTIVE
CHEM_KEYWORDS = ("BORON", "BORO", "XENON", "IODINE", "YODO", "CHEM", "QUIM", "PH", "NAOH", "ION")

# Tutte le variabili reali (escluso modulo chimico) lette in un'unica chiamata WEBSERVER_BATCH_GET
BATCH_VARIABLES = [
    # Stato simulazione & allarmi
    "GAME_VERSION",
    "GAME_SIM_SPEED",
    "TIME",
    "TIME_DAY",
    "ALARMS_ACTIVE",
    # Core & Barre di Controllo
    "CORE_TEMP",
    "CORE_TEMP_OPERATIVE",
    "CORE_TEMP_MAX",
    "CORE_TEMP_MIN",
    "CORE_TEMP_RESIDUAL",
    "CORE_PRESSURE",
    "CORE_PRESSURE_OPERATIVE",
    "CORE_PRESSURE_MAX",
    "CORE_STATE",
    "CORE_STATE_CRITICALITY",
    "CORE_FACTOR",
    "CORE_FACTOR_CHANGE",
    "CORE_CRITICAL_MASS_REACHED",
    "CORE_STEAM_PRESENT",
    "CORE_HIGH_STEAM_PRESENT",
    "CORE_IMMINENT_FUSION",
    "CORE_INTEGRITY",
    "CORE_WEAR",
    "CORE_FUEL_AVG_FISSIONABLE",
    "CORE_OPERATION_MODE",
    "CORE_POOL_COOLANT_TANK_VOLUME",
    "CORE_PRIMARY_CIRCUIT_COOLING_TANK_VOLUME",
    "COOLANT_CORE_FLOW_SPEED",
    "FREIGHT_PUMP_INTERNAL_ACTIVE",
    "FREIGHT_PUMP_CONDENSER_ACTIVE",
    "CORE_BAY_1_HATCH_OPEN",
    "CORE_BAY_2_HATCH_OPEN",
    "CORE_BAY_3_HATCH_OPEN",
    "CORE_BAY_4_HATCH_OPEN",
    "CORE_BAY_5_HATCH_OPEN",
    "CORE_BAY_6_HATCH_OPEN",
    "CORE_BAY_7_HATCH_OPEN",
    "CORE_BAY_8_HATCH_OPEN",
    "CORE_BAY_9_HATCH_OPEN",
    "COOLANT_CORE_PRIMARY_LOOP_LEVEL",
    "RODS_POS_ACTUAL",
    "RODS_DEFORMED",
    "RODS_MOVEMENT_SPEED_DECREASED_HIGH_TEMPERATURE",
    "ROD_BANK_POS_0_ACTUAL",
    "ROD_BANK_POS_0_ORDERED",
    # Pressurizer
    "PRESSURIZER_PRESSURE",
    "PRESSURIZER_PRESSURE_OPERATIVE",
    "PRESSURIZER_PRESSURE_DEVIATION",
    "PRESSURIZER_TEMPERATURE",
    "PRESSURIZER_TEMPERATURE_OPERATIVE",
    "PRESSURIZER_FILL_LEVEL",
    "PRESSURIZER_HEATERS_ON",
    "PRESSURIZER_INTEGRITY",
    # Condensatore, Vuoto & Valvole OMSI/SMSI
    "CONDENSER_VACUUM",
    "CONDENSER_PRESSURE",
    "CONDENSER_TEMPERATURE",
    "CONDENSER_VOLUME",
    "CONDENSER_VAPOR_VOLUME",
    "CONDENSER_CONDENSATE_FLOW_RATE",
    "CONDENSER_EXTRACTION_FLOW_RATE",
    "CONDENSER_CIRCULATION_PUMP_ACTIVE",
    "CONDENSER_CIRCULATION_PUMP_SWITCH",
    "CONDENSER_CIRCULATION_PUMP_SPEED",
    "CONDENSER_CIRCULATION_PUMP_ORDERED_SPEED",
    "CONDENSER_CIRCULATION_PUMP_OVERLOAD_STATUS",
    "CONDENSER_VACUUM_PUMP_ACTIVE",
    "CONDENSER_VACUUM_PUMP_MODE",
    "CONDENSER_VACUUM_PUMP_POWER",
    "CONDENSER_VACUUM_RELIEF_VALVE_OPENING",
    "VACUUM_RETENTION_TANK_VOLUME",
    "VACUUM_RETENTION_TANK_PRESSURE",
    "STEAM_EJECTOR_MOTIVE",
    "STEAM_EJECTOR_STARTUP_MOTIVE_VALVE_ACTUAL",
    "STEAM_EJECTOR_OPERATIONAL_MOTIVE_VALVE_ACTUAL",
    "STEAM_EJECTOR_CONDENSER_RETURN_VALVE_ACTUAL",
    # Loop Primari, Secondari, STG, Valvole & Turbine (0 = Loop 1, 1 = Loop 2, 2 = Loop 3)
    "COOLANT_CORE_CIRCULATION_PUMP_0_SPEED",
    "COOLANT_CORE_CIRCULATION_PUMP_1_SPEED",
    "COOLANT_CORE_CIRCULATION_PUMP_2_SPEED",
    "COOLANT_CORE_CIRCULATION_PUMP_0_ORDERED_SPEED",
    "COOLANT_CORE_CIRCULATION_PUMP_1_ORDERED_SPEED",
    "COOLANT_CORE_CIRCULATION_PUMP_2_ORDERED_SPEED",
    "COOLANT_CORE_CIRCULATION_PUMP_0_OVERLOAD_STATUS",
    "COOLANT_CORE_CIRCULATION_PUMP_1_OVERLOAD_STATUS",
    "COOLANT_CORE_CIRCULATION_PUMP_2_OVERLOAD_STATUS",
    "COOLANT_CORE_CIRCULATION_PUMP_0_DRY_STATUS",
    "COOLANT_CORE_CIRCULATION_PUMP_1_DRY_STATUS",
    "COOLANT_CORE_CIRCULATION_PUMP_2_DRY_STATUS",
    "COOLANT_SEC_0_PRESSURE",
    "COOLANT_SEC_1_PRESSURE",
    "COOLANT_SEC_2_PRESSURE",
    "COOLANT_SEC_0_TEMPERATURE",
    "COOLANT_SEC_1_TEMPERATURE",
    "COOLANT_SEC_2_TEMPERATURE",
    "COOLANT_SEC_0_LIQUID_VOLUME",
    "COOLANT_SEC_1_LIQUID_VOLUME",
    "COOLANT_SEC_2_LIQUID_VOLUME",
    "COOLANT_SEC_0_VOLUME",
    "COOLANT_SEC_1_VOLUME",
    "COOLANT_SEC_2_VOLUME",
    "COOLANT_SEC_CIRCULATION_PUMP_0_SPEED",
    "COOLANT_SEC_CIRCULATION_PUMP_1_SPEED",
    "COOLANT_SEC_CIRCULATION_PUMP_2_SPEED",
    "COOLANT_SEC_CIRCULATION_PUMP_0_ORDERED_SPEED",
    "COOLANT_SEC_CIRCULATION_PUMP_1_ORDERED_SPEED",
    "COOLANT_SEC_CIRCULATION_PUMP_2_ORDERED_SPEED",
    "COOLANT_SEC_CIRCULATION_PUMP_0_OVERLOAD_STATUS",
    "COOLANT_SEC_CIRCULATION_PUMP_1_OVERLOAD_STATUS",
    "COOLANT_SEC_CIRCULATION_PUMP_2_OVERLOAD_STATUS",
    "COOLANT_SEC_CIRCULATION_PUMP_0_DRY_STATUS",
    "COOLANT_SEC_CIRCULATION_PUMP_1_DRY_STATUS",
    "COOLANT_SEC_CIRCULATION_PUMP_2_DRY_STATUS",
    "MSCV_0_OPENING_ACTUAL",
    "MSCV_1_OPENING_ACTUAL",
    "MSCV_2_OPENING_ACTUAL",
    "STEAM_TURBINE_0_BYPASS_ACTUAL",
    "STEAM_TURBINE_1_BYPASS_ACTUAL",
    "STEAM_TURBINE_2_BYPASS_ACTUAL",
    "STEAM_GEN_0_VENT_SWITCH",
    "STEAM_GEN_1_VENT_SWITCH",
    "STEAM_GEN_2_VENT_SWITCH",
    "STEAM_GEN_0_INLET",
    "STEAM_GEN_1_INLET",
    "STEAM_GEN_2_INLET",
    "STEAM_GEN_0_OUTLET",
    "STEAM_GEN_1_OUTLET",
    "STEAM_GEN_2_OUTLET",
    "STEAM_GEN_0_EVAPORATED",
    "STEAM_GEN_1_EVAPORATED",
    "STEAM_GEN_2_EVAPORATED",
    "STEAM_GEN_0_BOILING_POINT",
    "STEAM_GEN_1_BOILING_POINT",
    "STEAM_GEN_2_BOILING_POINT",
    "STEAM_TURBINE_0_INSTALLED",
    "STEAM_TURBINE_1_INSTALLED",
    "STEAM_TURBINE_2_INSTALLED",
    "STEAM_TURBINE_0_RPM",
    "STEAM_TURBINE_1_RPM",
    "STEAM_TURBINE_2_RPM",
    "STEAM_TURBINE_0_TORQUE",
    "STEAM_TURBINE_1_TORQUE",
    "STEAM_TURBINE_2_TORQUE",
    "STEAM_TURBINE_0_PRESSURE",
    "STEAM_TURBINE_1_PRESSURE",
    "STEAM_TURBINE_2_PRESSURE",
    "STEAM_TURBINE_0_TEMPERATURE",
    "STEAM_TURBINE_1_TEMPERATURE",
    "STEAM_TURBINE_2_TEMPERATURE",
    "GENERATOR_0_KW",
    "GENERATOR_1_KW",
    "GENERATOR_2_KW",
    "GENERATOR_0_V",
    "GENERATOR_1_V",
    "GENERATOR_2_V",
    "GENERATOR_0_HERTZ",
    "GENERATOR_1_HERTZ",
    "GENERATOR_2_HERTZ",
    "GENERATOR_0_A",
    "GENERATOR_1_A",
    "GENERATOR_2_A",
    "GENERATOR_0_BREAKER",
    "GENERATOR_1_BREAKER",
    "GENERATOR_2_BREAKER",
    # Domanda Citta & Resistor Banks
    "POWER_DEMAND_MW",
    "RES_DIVERT_SURPLUS_FROM_MW",
    "RES_EFFECTIVELY_DERIVED_ENERGY_MW",
    "RES_ABSORPTION_CAPACITY_MW",
    "RESISTOR_BANKS_MAIN_SWITCH",
    "RESISTOR_BANK_01_SWITCH",
    "RESISTOR_BANK_02_SWITCH",
    "RESISTOR_BANK_03_SWITCH",
    "RESISTOR_BANK_04_SWITCH",
    # Alimentazione Interna, Backup Generators & Batterie
    "POWER_FROM_TURBINE_KW",
    "POWER_FROM_EXTERNAL_KW",
    "EMERGENCY_GENERATOR_POWER_OUTPUT_KW",
    "EMERGENCY_BATTERIES_POWER_OUTPUT_KW",
    "EMERGENCY_BATTERIES_MODE",
    "EMERGENCY_GENERATOR_1_MODE",
    "EMERGENCY_GENERATOR_1_STATUS",
    "EMERGENCY_GENERATOR_1_FUEL",
    "EMERGENCY_GENERATOR_1_MAINTENANCE_NEEDED",
    "EMERGENCY_GENERATOR_2_MODE",
    "EMERGENCY_GENERATOR_2_STATUS",
    "EMERGENCY_GENERATOR_2_FUEL",
    "EMERGENCY_GENERATOR_2_MAINTENANCE_NEEDED",
]

session = requests.Session()


def is_invalid_response(text: str) -> bool:
    low = text.strip().lower()
    return (
        not low
        or "does not exist" in low
        or "not found" in low
        or low.startswith("<")
        or (low.startswith("error") and "{" not in low)
    )


def fetch_json_endpoint(var_name: str, timeout: float = 1.5) -> dict[str, Any]:
    try:
        r = session.get(f"{BASE_URL}/?variable={var_name}", timeout=timeout)
        text = r.text.strip()
        if is_invalid_response(text):
            return {}
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except (requests.exceptions.RequestException, json.JSONDecodeError):
        return {}


def fetch_raw_endpoint(var_name: str, timeout: float = 1.5) -> str:
    """Legge un endpoint testuale/HTML (es. MAINTENANCE_REPORT_HTML) senza scartare i tag '<'."""
    try:
        r = session.get(f"{BASE_URL}/?variable={var_name}", timeout=timeout)
        if not r.ok:
            return ""
        text = r.text.strip()
        low = text.lower()
        if not low or "does not exist" in low or "not found" in low or (low.startswith("error") and "<" not in low):
            return ""
        return text
    except requests.exceptions.RequestException:
        return ""


def is_lamp_alarm(val: Any) -> bool:
    """Ritorna True SOLO se una spia pompa è davvero accesa ('True' o codice 1/2/3; '4'/'0'/'False' = spenta)."""
    if isinstance(val, bool):
        return val
    s = str(val or "").strip().lower()
    if s in ("true", "yes", "on"):
        return True
    try:
        return int(float(s)) in (1, 2, 3)
    except ValueError:
        return False


def _parse_pct_val(raw: str) -> float | None:
    s = raw.strip().replace("%", "").replace(",", ".").strip()
    if not s or "-" in s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_maintenance_report(html: str) -> dict[str, Any]:
    """Estrae integrità e usura (%) di pompe, resistor bank ed ejector da MAINTENANCE_REPORT_HTML (esclusa chimica)."""
    out: dict[str, Any] = {
        "prim_pumps": {1: {"integrity": None, "wear": None}, 2: {"integrity": None, "wear": None}, 3: {"integrity": None, "wear": None}},
        "sec_pumps": {1: {"integrity": None, "wear": None}, 2: {"integrity": None, "wear": None}, 3: {"integrity": None, "wear": None}},
        "cooling_pump": {"integrity": None, "wear": None},
        "freight_pumps": {},
        "resistor_banks": {i: {"integrity": None, "wear": None, "blocks_ok": 0, "blocks_tot": 0} for i in range(1, 5)},
        "ejector": {"integrity": None, "wear": None},
    }
    if not html:
        return out
    txt = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    section = ""
    for raw_line in txt.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        up = line.upper()
        if up in ("REACTOR CORE", "CIRCULATION PUMPS", "PRIMARY CIRCUIT", "SECONDARY CIRCUIT", "COOLING CIRCUIT", "FREIGHT PUMPS", "RESISTOR BANKS", "STEAM JET EJECTOR"):
            section = up
            continue
        if section in ("PRIMARY CIRCUIT", "SECONDARY CIRCUIT"):
            m = re.match(r"Loop\s+(\d+)\s*:\s*Integrity:\s*([^|]+)\|\s*Wear:\s*([^|]+)", line, re.IGNORECASE)
            if m:
                ln = int(m.group(1))
                if ln in (1, 2, 3):
                    tgt = out["prim_pumps"] if section == "PRIMARY CIRCUIT" else out["sec_pumps"]
                    tgt[ln] = {"integrity": _parse_pct_val(m.group(2)), "wear": _parse_pct_val(m.group(3))}
        elif section == "COOLING CIRCUIT":
            m = re.search(r"Integrity:\s*([^|]+)\|\s*Wear:\s*([^|]+)", line, re.IGNORECASE)
            if m:
                out["cooling_pump"] = {"integrity": _parse_pct_val(m.group(1)), "wear": _parse_pct_val(m.group(2))}
        elif section == "FREIGHT PUMPS":
            m = re.match(r"([^|]+?)\s*\|\s*Integrity:\s*([^|]+)\|\s*Wear:\s*([^|]+)", line, re.IGNORECASE)
            if m:
                name = m.group(1).strip()
                if "chemical" in name.lower():
                    continue
                out["freight_pumps"][name] = {"integrity": _parse_pct_val(m.group(2)), "wear": _parse_pct_val(m.group(3))}
        elif section == "RESISTOR BANKS":
            m = re.match(r"Bank\s+(\d+)\s*:\s*Integrity:\s*([^|]+)\|\s*Wear:\s*([^|]+)(?:\|\s*Blocks:\s*(\d+)\s*/\s*(\d+))?", line, re.IGNORECASE)
            if m:
                bi = int(m.group(1))
                if bi in (1, 2, 3, 4):
                    out["resistor_banks"][bi] = {
                        "integrity": _parse_pct_val(m.group(2)),
                        "wear": _parse_pct_val(m.group(3)),
                        "blocks_ok": int(m.group(4)) if m.group(4) else 0,
                        "blocks_tot": int(m.group(5)) if m.group(5) else 0,
                    }
        elif section == "STEAM JET EJECTOR":
            m = re.search(r"Integrity:\s*([^|]+)\|\s*Wear:\s*([^|]+)", line, re.IGNORECASE)
            if m:
                out["ejector"] = {"integrity": _parse_pct_val(m.group(1)), "wear": _parse_pct_val(m.group(2))}
    return out


def fetch_plant_state() -> tuple[dict[str, Any], list[str], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Legge lo stato completo via WEBSERVER_BATCH_GET + endpoint JSON dedicati."""
    data: dict[str, Any] = {}
    missing: list[str] = []

    # 1. Tentativo veloce con WEBSERVER_BATCH_GET (1 sola chiamata HTTP)
    batch_query = ",".join(BATCH_VARIABLES)
    r = session.get(
        f"{BASE_URL}/?variable=WEBSERVER_BATCH_GET&value={batch_query}",
        timeout=2.0,
    )
    text = r.text.strip()
    batch_ok = False
    if not is_invalid_response(text):
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and isinstance(payload.get("values"), dict):
                values = payload["values"]
                errors = payload.get("errors", {}) or {}
                for var in BATCH_VARIABLES:
                    if var in values and values[var] is not None:
                        data[var] = values[var]
                    elif var in errors:
                        missing.append(var)
                batch_ok = True
        except json.JSONDecodeError:
            batch_ok = False

    # Fallback a singole richieste GET solo se WEBSERVER_BATCH_GET non risponde in JSON
    if not batch_ok:
        for var in BATCH_VARIABLES:
            rv = session.get(f"{BASE_URL}/?variable={var}", timeout=1.5)
            vtext = rv.text.strip()
            if is_invalid_response(vtext):
                missing.append(var)
            else:
                data[var] = vtext

    # 2. Endpoint JSON ausiliari + report manutenzione HTML
    resistors_json = fetch_json_endpoint("RESISTOR_BANKS_JSON")
    loops_json = fetch_json_endpoint("INSTALLED_LOOPS_JSON")
    valves_json = fetch_json_endpoint("VALVE_PANEL_JSON")
    maint_html = fetch_raw_endpoint("MAINTENANCE_REPORT_HTML")
    if maint_html:
        data["MAINTENANCE_REPORT_HTML"] = maint_html

    return data, missing, resistors_json, loops_json, valves_json


def get_float(data: dict[str, Any], key: str, default: float | None = None) -> float | None:
    val = data.get(key)
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        return float(str(val).replace(",", "."))
    except ValueError:
        return default


def get_bool(data: dict[str, Any], key: str, default: bool = False) -> bool:
    val = data.get(key)
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    s = str(val).strip().upper()
    if s in ("TRUE", "1", "YES", "ON", "CLOSED", "CONNECTED"):
        return True
    if s in ("FALSE", "0", "NO", "OFF", "OPEN", "DISCONNECTED"):
        return False
    return default


def get_str(data: dict[str, Any], key: str, default: str = "") -> str:
    val = data.get(key)
    if val is None:
        return default
    return str(val).strip()


def get_valve_pct(valves_json: dict[str, Any], valve_name: str) -> float:
    valves = valves_json.get("valves", {})
    v = valves.get(valve_name)
    if isinstance(v, dict):
        try:
            return float(v.get("Value", 0.0))
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def normalize_mode(mode_raw: str) -> str:
    up = mode_raw.upper()
    if "OPERAC" in up or "OPERAT" in up:
        return "OPERATIONAL"
    if "ARRAN" in up or "START" in up:
        return "STARTUP"
    if "AUTO" in up:
        return "AUTOMATIC"
    if "MAN" in up:
        return "MANUAL"
    return up or "N/D"


def normalize_core_op_mode(raw: Any) -> str:
    if raw is None or raw == "":
        return "NOMINAL"
    s = str(raw).strip().upper()
    if s in ("0", "0.0") or "SHUT" in s or "APAG" in s:
        return "SHUTDOWN"
    if s in ("2", "2.0") or "MAX" in s:
        return "MAXIMUM"
    if s in ("1", "1.0") or "NOM" in s:
        return "NOMINAL"
    return s


def water_saturation_temp(press_bar: float) -> float:
    """Temperatura di ebollizione/saturazione acqua (°C) per 0.1 - 220 bar (rif. Manuale Nucleares: ~345°C @ 155 bar, ~350°C @ 160 bar)."""
    p = max(0.1, float(press_bar))
    return 99.6 + 100.4 * (p ** 0.245 - 1.0) + 3.2 * math.sin(min(p, 160.0) / 160.0 * math.pi)


def filter_non_chem_alarms(alarms_raw: str) -> list[str]:
    if not alarms_raw:
        return []
    parts = [p.strip() for p in alarms_raw.replace(";", "|").split("|") if p.strip()]
    return [p for p in parts if not any(kw in p.upper() for kw in CHEM_KEYWORDS)]


def split_alarms_by_maintenance(
    alarms: list[str], maintenance_loops: set[int]
) -> tuple[list[str], list[str]]:
    """Separa gli allarmi attivi da quelli relativi a loop messi in manutenzione."""
    if not maintenance_loops:
        return alarms, []
    active: list[str] = []
    silenced: list[str] = []
    for alarm in alarms:
        up = alarm.upper()
        matched = False
        for lp_num in maintenance_loops:
            if re.search(
                rf"\b(TURBINE|LOOP|GENERATOR|GEN|STG|STEAM\s*GEN\w*|PUMP|CIRCUIT|EVAP\w*)\s*0?{lp_num}\b",
                up,
            ):
                matched = True
                break
        if matched:
            silenced.append(alarm)
        else:
            active.append(alarm)
    return active, silenced


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def fmt_step(
    label: str,
    current: float,
    delta: float,
    unit: str = "%",
    lo: float = 0.0,
    hi: float = 100.0,
    decimals: int = 0,
) -> tuple[str, float, float]:
    """Calcola target sicuro e formatta 'Nome: 86% -> 91% (+5%)'."""
    raw_target = clamp(current + delta, lo, hi)
    target = round(raw_target, decimals) if decimals > 0 else float(round(raw_target))
    eff_delta = target - current
    if decimals == 0:
        sign = "+" if eff_delta >= 0 else ""
        text = f"{label} {current:.0f}{unit} -> {target:.0f}{unit} ({sign}{eff_delta:.0f}{unit})"
    else:
        sign = "+" if eff_delta >= 0 else ""
        text = f"{label} {current:.{decimals}f}{unit} -> {target:.{decimals}f}{unit} ({sign}{eff_delta:.{decimals}f}{unit})"
    return text, target, eff_delta


class AdaptiveTracker:
    """Monitora se le modifiche applicate dall'utente hanno effetto e adatta passo/leva."""

    def __init__(self) -> None:
        self.channels: dict[str, dict[str, Any]] = {}
        self.target_latches: dict[str, dict[str, Any]] = {}
        self.last_wall_ts: float | None = None

    def tick_sim_dt(self, sim_speed: float) -> float:
        now = time.monotonic()
        if self.last_wall_ts is None:
            self.last_wall_ts = now
            return 0.0
        dt = max(0.0, min(5.0, now - self.last_wall_ts))
        self.last_wall_ts = now
        return dt * max(0.0, sim_speed)

    def clear(self, key: str) -> None:
        self.channels.pop(key, None)

    def reset_latches(self) -> None:
        """Sblocca subito tutti i target congelati (pulsante Ricalcola Ora)."""
        self.target_latches.clear()

    def latch_step(
        self,
        key: str,
        curr_val: float,
        raw_delta: float,
        lo: float = 0.0,
        hi: float = 100.0,
        hold_s: float = 14.0,
        settle_s: float = 12.0,
        tol: float = 1.0,
    ) -> tuple[float, str]:
        """
        Blocca il valore target consigliato per `hold_s` secondi (evita tremolio continuo)
        e, appena l'operatore esegue la manovra, attende `settle_s` secondi prima di chiedere altro.
        Ritorna (effective_delta, state) dove state ∈ {"ACTIVE", "SETTLING"}.
        """
        now = time.monotonic()
        st = self.target_latches.get(key)
        desired_dir = 1 if raw_delta > 0 else (-1 if raw_delta < 0 else 0)

        if st is not None:
            # 1. Finestra di assestamento post-manovra
            if now < st.get("settle_until", 0.0):
                rem = max(1, int(round(st["settle_until"] - now)))
                return 0.0, f"SETTLING:{rem}"

            # 2. Target bloccato ancora valido e stessa direzione
            if st.get("target") is not None and now < st.get("expires", 0.0) and st.get("dir") == desired_dir:
                tgt = float(st["target"])
                if abs(curr_val - tgt) <= tol:
                    # Manovra completata dall'operatore -> entra subito in assestamento!
                    st["target"] = None
                    st["settle_until"] = now + settle_s
                    return 0.0, f"SETTLING:{int(round(settle_s))}"
                return tgt - curr_val, "ACTIVE"

        if desired_dir == 0:
            self.target_latches.pop(key, None)
            return 0.0, "ACTIVE"

        new_tgt = float(round(clamp(curr_val + raw_delta, lo, hi)))
        if abs(new_tgt - curr_val) < 0.5:
            return 0.0, "ACTIVE"
        self.target_latches[key] = {
            "target": new_tgt,
            "dir": desired_dir,
            "expires": now + hold_s,
            "settle_until": 0.0,
        }
        return new_tgt - curr_val, "ACTIVE"

    def observe(
        self,
        key: str,
        ctrl_val: float,
        metric_val: float,
        desired_dir: int,
        sim_dt: float,
        ctrl_tol: float = 0.4,
        metric_tol: float = 0.6,
        eval_window: float = 8.0,
    ) -> tuple[float, int, str]:
        """Ritorna (step_scale, escalation_level, status_note)."""
        ch = self.channels.get(key)
        if ch is None or ch["dir"] != desired_dir:
            self.channels[key] = {
                "ctrl": ctrl_val,
                "metric_at_change": metric_val,
                "dir": desired_dir,
                "modified": False,
                "sim_elapsed": 0.0,
                "scale": 1.0,
                "escalation": 0,
                "note": "",
            }
            return 1.0, 0, ""

        # Rileva se l'utente ha modificato il controllo
        if abs(ctrl_val - ch["ctrl"]) >= ctrl_tol:
            ch["ctrl"] = ctrl_val
            ch["metric_at_change"] = metric_val
            ch["modified"] = True
            ch["sim_elapsed"] = 0.0
            ch["note"] = "[MODIFICA RILEVATA: verifica effetto...]"
            return ch["scale"], ch["escalation"], ch["note"]

        if ch["modified"]:
            ch["sim_elapsed"] += sim_dt
            progress = (metric_val - ch["metric_at_change"]) * desired_dir
            if progress >= metric_tol:
                ch["escalation"] = 0
                ch["scale"] = max(1.0, ch["scale"] * 0.85)
                ch["metric_at_change"] = metric_val
                ch["sim_elapsed"] = 0.0
                ch["note"] = "[IN EFFETTO ✓: trend ok, attendi stabilizzazione]"
                return max(0.5, ch["scale"] * 0.5), 0, ch["note"]

            if ch["sim_elapsed"] >= eval_window:
                ch["escalation"] = min(2, ch["escalation"] + 1)
                ch["scale"] = min(2.5, round(ch["scale"] * 1.5, 2))
                ch["sim_elapsed"] = 0.0
                ch["metric_at_change"] = metric_val
                if ch["escalation"] == 1:
                    ch["note"] = f"[ADATTATO x{ch['scale']:.1f}: modifica insufficiente -> passo amplificato]"
                else:
                    ch["note"] = f"[ESCALATION x{ch['scale']:.1f}: modifica inefficace -> usa anche leva secondaria!]"
                return ch["scale"], ch["escalation"], ch["note"]

            if sim_dt > 0:
                ch["note"] = ""
            return ch["scale"], ch["escalation"], ch["note"]

        return ch["scale"], ch["escalation"], ch["note"]


class PlantModel:
    """Modello non lineare adattivo con apprendimento online e previsioni a medio termine (+30s/+60s)."""

    def __init__(self, model_path: Path = MODEL_FILE) -> None:
        self.model_path = model_path
        self.params: dict[str, Any] = {
            "rods_eq": None,  # % barre di equilibrio a criticità ~0
            "rod_crit_gain": 1.2,  # variazione criticità per 1% di barre
            "temp_per_crit": 0.35,  # °C/s per unità di criticità
            "loop_mscv_k": {"1": 6.0, "2": 6.0, "3": 6.0},
            "loop_sec_flow_per_pct": {"1": 0.60, "2": 0.60, "3": 0.60},
            "loop_prim_per_mw": {"1": 0.42, "2": 0.42, "3": 0.42},
            "wear_rates": {},
            "wear_per_speed": {"prim": 0.08, "sec": 0.05, "cond_d1": 0.10},
            "samples": 0,
        }
        self._load()
        self.prev_vals: dict[str, float] = {}
        self.rates: dict[str, float] = {}  # derivate EMA per secondo simulato
        self.prev_rods: float | None = None
        self.prev_crit: float | None = None
        self._wear_prev: dict[str, tuple[float, float]] = {}
        self._wear_sim_clock: float = 0.0
        self.last_save_ts: float = time.monotonic()

    def _load(self) -> None:
        try:
            if self.model_path.exists():
                loaded = json.loads(self.model_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    for k, v in loaded.items():
                        if k in self.params:
                            if isinstance(self.params[k], dict) and isinstance(v, dict):
                                self.params[k].update(v)
                            else:
                                self.params[k] = v
        except Exception:
            pass

    def save_if_due(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self.last_save_ts) < 25.0:
            return
        try:
            self.model_path.write_text(json.dumps(self.params, indent=2), encoding="utf-8")
            self.last_save_ts = now
        except Exception:
            pass

    def _update_rate(self, key: str, value: float, sim_dt: float, alpha: float = 0.25) -> float:
        prev = self.prev_vals.get(key)
        self.prev_vals[key] = value
        if prev is None or sim_dt <= 0.05:
            return self.rates.get(key, 0.0)
        inst_rate = (value - prev) / sim_dt
        old_rate = self.rates.get(key, inst_rate)
        smoothed = old_rate * (1.0 - alpha) + inst_rate * alpha
        self.rates[key] = smoothed
        return smoothed

    def update_wear(
        self,
        sim_dt: float,
        readings: dict[str, tuple[float | None, float | None, str | None]],
    ) -> dict[str, dict[str, float | None]]:
        """Stima online il rateo di usura (%/ora simulata), le ore residue e la sensibilità alla velocità pompa."""
        self._wear_sim_clock += max(0.0, sim_dt)
        clock = self._wear_sim_clock
        wear_rates = self.params.setdefault("wear_rates", {})
        wear_per_spd = self.params.setdefault("wear_per_speed", {"prim": 0.08, "sec": 0.05, "cond_d1": 0.10})
        stats: dict[str, dict[str, float | None]] = {}

        for cid, (wear_pct, speed_pct, kind) in readings.items():
            if wear_pct is None:
                stats[cid] = {"rate_h": None, "eta_h": None}
                continue
            prev = self._wear_prev.get(cid)
            if prev is None or wear_pct < prev[1] - 1.0:
                self._wear_prev[cid] = (clock, wear_pct)
            else:
                prev_t, prev_w = prev
                dt_s = clock - prev_t
                if dt_s >= 15.0 and ((wear_pct - prev_w) >= 0.01 or dt_s >= 90.0):
                    inst_rate_h = clamp((wear_pct - prev_w) / (dt_s / 3600.0), 0.0, 80.0)
                    old_r = wear_rates.get(cid)
                    new_r = inst_rate_h if old_r is None else (0.82 * float(old_r) + 0.18 * inst_rate_h)
                    wear_rates[cid] = round(new_r, 4)
                    if kind in ("prim", "sec", "cond_d1") and speed_pct is not None and speed_pct >= 8.0 and inst_rate_h > 0.01:
                        norm_r = clamp(inst_rate_h / (speed_pct / 100.0), 0.05, 60.0)
                        old_s = float(wear_per_spd.get(kind, 0.08))
                        wear_per_spd[kind] = round(0.88 * old_s + 0.12 * norm_r, 4)
                    self._wear_prev[cid] = (clock, wear_pct)

            cur_r = float(wear_rates[cid]) if cid in wear_rates else None
            eta_h = ((100.0 - wear_pct) / cur_r) if (cur_r is not None and cur_r > 0.05 and wear_pct < 100.0) else None
            stats[cid] = {"rate_h": cur_r, "eta_h": eta_h}
        return stats

    def rate(self, key: str) -> float:
        return self.rates.get(key, 0.0)

    def predict(self, key: str, current: float, horizon_s: float, max_swing: float) -> float:
        delta = clamp(self.rate(key) * horizon_s, -max_swing, max_swing)
        return current + delta

    def update(
        self,
        sim_dt: float,
        core_temp: float,
        core_crit: float,
        core_factor_change: float,
        rods_pos: float,
        prz_press: float,
        cond_temp: float,
        ret_tank_vol: float,
        demand_mw: float,
        loops_info: list[dict[str, Any]],
    ) -> None:
        # 1. Aggiorna derivate filtrate (solo a simulazione attiva)
        dT_dt = self._update_rate("core_temp", core_temp, sim_dt, alpha=0.22)
        self._update_rate("prz_press", prz_press, sim_dt, alpha=0.25)
        self._update_rate("cond_temp", cond_temp, sim_dt, alpha=0.20)
        self._update_rate("ret_vol", ret_tank_vol, sim_dt, alpha=0.15)
        self._update_rate("demand_mw", demand_mw, sim_dt, alpha=0.15)

        learned = False

        # 2. Apprendimento online punto equilibrio barre (rods_eq) e sensibilità locale
        if core_temp > 120.0 and abs(core_crit) <= 0.35 and abs(core_factor_change) <= 0.35:
            eq = self.params["rods_eq"]
            self.params["rods_eq"] = rods_pos if eq is None else (eq * 0.92 + rods_pos * 0.08)
            learned = True

        if self.prev_rods is not None and self.prev_crit is not None:
            d_rods = rods_pos - self.prev_rods
            d_crit = core_crit - self.prev_crit
            if abs(d_rods) >= 0.8 and (d_rods * d_crit) < -0.08:
                local_gain = clamp(abs(d_crit / d_rods), 0.4, 3.0)
                self.params["rod_crit_gain"] = self.params["rod_crit_gain"] * 0.8 + local_gain * 0.2
                learned = True
        self.prev_rods = rods_pos
        self.prev_crit = core_crit

        if sim_dt > 0.1 and abs(core_crit) >= 0.4 and (core_crit * dT_dt) > 0.02:
            obs_tpc = clamp(dT_dt / core_crit, 0.10, 1.50)
            self.params["temp_per_crit"] = self.params["temp_per_crit"] * 0.9 + obs_tpc * 0.1
            learned = True

        # 3. Apprendimento non lineare per ciascun loop (MSCV->MW, Pompa Sec->L/s, Pompa Prim->MW)
        for lp in loops_info:
            k_id = str(lp["num"])
            self._update_rate(f"stg_press_{k_id}", lp["sec_press"], sim_dt, alpha=0.25)
            self._update_rate(f"stg_fill_{k_id}", lp["fill_pct"], sim_dt, alpha=0.20)

            if lp["connected"] and lp["mscv"] >= 2.0 and lp["sec_press"] >= 20.0 and lp["gen_kw"] > 500.0:
                p_factor = (lp["sec_press"] / 70.0) ** 0.75
                eff_mscv = lp["mscv"] ** 0.92
                obs_k = clamp((lp["gen_kw"] / 1000.0) / max(0.5, eff_mscv * p_factor), 1.0, 14.0)
                old_k = float(self.params["loop_mscv_k"].get(k_id, obs_k))
                self.params["loop_mscv_k"][k_id] = old_k * 0.88 + obs_k * 0.12
                learned = True

            if lp["sec_pump"] >= 5.0 and lp["inlet"] > 0.5:
                obs_flow = clamp(lp["inlet"] / lp["sec_pump"], 0.15, 2.5)
                old_f = float(self.params["loop_sec_flow_per_pct"].get(k_id, obs_flow))
                self.params["loop_sec_flow_per_pct"][k_id] = old_f * 0.88 + obs_flow * 0.12
                learned = True

            if lp["connected"] and lp["prim_pump"] >= 5.0 and 62.0 <= lp["sec_press"] <= 80.0:
                gen_mw = lp["gen_kw"] / 1000.0
                byp_mult = 1.0 + (lp["bypass"] / max(10.0, lp["mscv"] + lp["bypass"])) * 0.6
                thermal_load_mw = max(5.0, gen_mw * byp_mult)
                obs_ratio = clamp(lp["prim_pump"] / thermal_load_mw, 0.15, 1.5)
                old_r = float(self.params["loop_prim_per_mw"].get(k_id, obs_ratio))
                self.params["loop_prim_per_mw"][k_id] = old_r * 0.90 + obs_ratio * 0.10
                learned = True

        if learned and sim_dt > 0:
            self.params["samples"] = int(self.params.get("samples", 0)) + 1
            self.save_if_due()

    def predict_mscv_target(self, loop_num: int, target_mw: float, sec_press: float, curr_mscv: float, curr_mw: float) -> float:
        """Stima non lineare dell'apertura MSCV (%) di equilibrio per erogare target_mw."""
        k_id = str(loop_num)
        p_factor = max(0.3, (max(20.0, sec_press) / 70.0) ** 0.75)
        k_val = float(self.params["loop_mscv_k"].get(k_id, 6.0))
        if curr_mscv >= 2.0 and curr_mw > 1.0:
            # Ancora localmente al punto operativo reale per massima precisione
            local_k = curr_mw / max(0.5, (curr_mscv ** 0.92) * p_factor)
            k_val = k_val * 0.4 + local_k * 0.6
        raw = (max(0.0, target_mw) / max(0.5, k_val * p_factor)) ** (1.0 / 0.92)
        return clamp(raw, 1.0, 100.0)

    def balanced_sec_pump(
        self,
        loop_num: int,
        curr_pump: float,
        fill_pct: float,
        inlet: float,
        outlet: float,
        expected_outlet_scale: float = 1.0,
    ) -> tuple[float, float]:
        """Calcola Pompa Secondaria di equilibrio (inlet == outlet) + trim dolce non lineare verso 55%."""
        k_id = str(loop_num)
        flow_per_pct = float(self.params["loop_sec_flow_per_pct"].get(k_id, 0.60))
        if curr_pump >= 5.0 and inlet > 0.5:
            flow_per_pct = flow_per_pct * 0.5 + (inlet / curr_pump) * 0.5
        target_outlet = max(0.0, outlet * expected_outlet_scale)
        eq_pump = target_outlet / max(0.15, flow_per_pct)
        # Proiezione livello tra 60s combinando derivata osservata e bilancio di massa
        mass_rate_pct_s = ((inlet - outlet) / STG_MAX_VOLUME_L) * 100.0
        obs_rate = self.rate(f"stg_fill_{k_id}")
        rate_s = obs_rate if abs(obs_rate) > 0.002 else mass_rate_pct_s
        proj_60s = clamp(fill_pct + rate_s * 60.0, 0.0, 100.0)
        # Trim morbido con tangente iperbolica (mai scatti violenti!)
        lvl_trim = 6.0 * math.tanh((55.0 - proj_60s) / 22.0)
        return clamp(eq_pump + lvl_trim, 0.0, 100.0), proj_60s

    def balanced_prim_pump(self, loop_num: int, target_mw: float, curr_prim: float, sec_press: float) -> float:
        """Stima Pompa Primaria di equilibrio per sostenere target_mw a ~73 bar STG."""
        k_id = str(loop_num)
        ratio = float(self.params["loop_prim_per_mw"].get(k_id, 0.42))
        base = target_mw * ratio
        p_trim = 5.0 * math.tanh((73.0 - sec_press) / 14.0)
        return clamp(base + p_trim, 5.0, 100.0)

    def recommend_rods(
        self,
        core_temp: float,
        core_temp_op: float,
        core_crit: float,
        core_factor_change: float,
        rods_pos: float,
        extraction_will_drop: bool,
        extraction_will_rise: bool,
        adapt_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Controllore predittivo non lineare per le barre: passi dolci (±1%/±2% max), frenata anti-overshoot e accoppiamento carico."""
        dT_dt = self.rate("core_temp")
        # Se dT/dt non è ancora stimato (es. --once), usa il modello appreso da criticità + factor_change
        if abs(dT_dt) < 0.01 and (abs(core_crit) > 0.05 or abs(core_factor_change) > 0.1):
            eff_crit = core_crit if abs(core_crit) > 0.05 else core_factor_change * 0.6
            dT_dt = eff_crit * float(self.params["temp_per_crit"])

        proj_45s = clamp(core_temp + dT_dt * 45.0, 20.0, 999.0)
        err_now = core_temp_op - core_temp
        err_proj = core_temp_op - proj_45s

        rods_eq = self.params["rods_eq"]
        rod_gain = max(0.5, float(self.params["rod_crit_gain"]))

        # 1. GERARCHIA PWR (Barre per ultime!): se Core è entro ±16°C e criticità contenuta, NON toccare le barre!
        if (abs(err_now) <= 16.0 and abs(core_crit) <= 0.9) or (abs(err_proj) <= 18.0 and abs(core_crit) <= 1.2):
            return {
                "kind": "hold",
                "delta": 0.0,
                "proj_45s": proj_45s,
                "dT_dt": dT_dt,
                "rods_eq": rods_eq,
                "reason": "converging",
            }

        # 2. Accoppiamento termico: se stiamo riducendo estrazione (chiusura Bypass/surplus) e il Core è solo leggermente freddo,
        # il Core si riscalderà da solo -> NON estrarre le barre!
        if extraction_will_drop and -28.0 <= err_now <= 25.0 and core_temp >= core_temp_op - 30.0 and core_crit >= -0.4:
            return {
                "kind": "coupled_hold",
                "delta": 0.0,
                "proj_45s": proj_45s,
                "dT_dt": dT_dt,
                "rods_eq": rods_eq,
                "reason": "riducendo Bypass/surplus il Core salirà da solo: NON estrarre le barre",
            }

        # 3. Frenata preventiva anti-overshoot: ora sei sotto/sopra, ma tra 45s supereresti il target!
        if (err_now > 5.0 and err_proj < -12.0) or (err_now < -5.0 and err_proj > 12.0):
            brake_dir = 1.0 if err_proj < 0 else -1.0  # +1% inserisci per frenare salita, -1% estrai per frenare discesa
            return {
                "kind": "brake",
                "delta": brake_dir,
                "proj_45s": proj_45s,
                "dT_dt": dT_dt,
                "rods_eq": rods_eq,
                "reason": "anti-overshoot",
            }

        # 4. Controllo non lineare dolce con saturazione tanh: criticità obiettivo SEMPRE contenuta (-1.2 .. +1.2)
        # Compensa anticipatamente se il carico sta per salire (il Core tenderà a raffreddarsi)
        coupling_bias = 0.25 if extraction_will_rise else (-0.25 if extraction_will_drop else 0.0)
        desired_crit = clamp(1.15 * math.tanh(err_proj / 40.0) + coupling_bias, -1.25, 1.25)
        crit_gap = desired_crit - core_crit

        # Se la criticità attuale è già vicina a quella desiderata (e nel segno giusto), non toccare le barre!
        if abs(crit_gap) < 0.35 and (core_crit * desired_crit) > 0:
            return {
                "kind": "hold",
                "delta": 0.0,
                "proj_45s": proj_45s,
                "dT_dt": dT_dt,
                "rods_eq": rods_eq,
                "reason": "crit_already_good",
            }

        # Conversione non lineare criticità -> delta Rods %, con TETTO DI SICUREZZA RIGIDO ±1% / ±2% max!
        raw_delta = -(crit_gap / rod_gain) * min(1.5, adapt_scale)
        max_step = 2.0 if abs(err_proj) > 35.0 else 1.0
        step = clamp(round(raw_delta), -max_step, max_step)
        if step == 0:
            step = -1.0 if desired_crit > core_crit else 1.0

        return {
            "kind": "adjust",
            "delta": step,
            "proj_45s": proj_45s,
            "dT_dt": dT_dt,
            "rods_eq": rods_eq,
            "desired_crit": desired_crit,
            "reason": "nonlinear_predictive",
        }


def build_maintenance_guide(
    lp: dict[str, Any],
    all_loops: list[dict[str, Any]],
    core_temp: float,
    core_temp_op: float,
    core_crit: float,
    rods_pos: float,
    demand_mw: float,
    net_grid_mw: float,
    compliance_pct: float,
    res_derived_mw: float,
    pwr_external_kw: float,
) -> dict[str, Any]:
    """Genera checklist passo-passo di spegnimento sicuro, compensazione elettrica e ottimizzazione sugli altri loop."""
    n = lp["num"]
    other_avail = [o for o in all_loops if o["num"] != n and o["installed"] and not o["in_maintenance"]]
    other_synced = [o for o in other_avail if o["connected"]]
    other_standby = [o for o in other_avail if not o["connected"]]
    other_avail_lbl = ", ".join(f"Loop {o['num']}" for o in other_avail)
    other_synced_lbl = ", ".join(f"Loop {o['num']}" for o in other_synced)
    other_standby_lbl = ", ".join(f"Loop {o['num']}" for o in other_standby)

    # --- COMPENSAZIONE SU ALTRI CIRCUITI ---
    comp_notes: list[tuple[str, str]] = []  # (style, message)
    rem_gen_mw = sum(o["gen_kw"] for o in other_synced) / 1000.0
    target_per_synced = (demand_mw / len(other_synced)) if (other_synced and demand_mw > 0) else 0.0

    # 1) Compensazione elettrica (bilanciamento carico + eventuale avvio loop di riserva)
    if lp["connected"]:
        lp_mw = lp["gen_kw"] / 1000.0
        if not other_synced:
            comp_notes.append(
                (
                    "bold red",
                    f"RETE: Nessun altro loop sincronizzato (Loop {n} eroga {lp_mw:.1f} MW)! "
                    + (f"Avvia e sincronizza prima {other_standby_lbl} oppure " if other_standby else "")
                    + "attiva External Power prima di scollegare Loop "
                    + f"{n} per evitare blackout!",
                )
            )
        elif demand_mw > 0 and rem_gen_mw < demand_mw * 0.95:
            deficit = demand_mw - rem_gen_mw
            overloaded = [o for o in other_synced if o["torque"] > 85.0 or o["mscv"] > 80.0]
            if overloaded and other_standby:
                comp_notes.append(
                    (
                        "bold yellow",
                        f"CARICO DA TRASFERIRE (+{deficit:.1f} MW): {other_synced_lbl} è già ad alto carico — "
                        f"avvia e sincronizza anche {other_standby_lbl} prima di scollegare Loop {n}!",
                    )
                )
            else:
                comp_notes.append(
                    (
                        "bold yellow",
                        f"TRASFERIMENTO CARICO (+{deficit:.1f} MW -> target ~{target_per_synced:.1f} MW/loop su {other_synced_lbl}): "
                        f"apri MSCV (+2-5%) e alza Pompa Secondaria (+5%) su {other_synced_lbl} mentre porti MSCV {n} a 0%.",
                    )
                )
        else:
            comp_notes.append(
                (
                    "green",
                    f"Carico già coperto da {other_synced_lbl} ({rem_gen_mw:.1f} MW vs Domanda {demand_mw:.1f} MW): "
                    f"puoi scaricare MSCV {n} ({lp_mw:.1f} MW -> 0 MW) in sicurezza.",
                )
            )
    else:
        if other_synced and demand_mw > 0:
            if compliance_pct < 92.0:
                deficit = max(0.0, demand_mw - net_grid_mw)
                high_load = [o for o in other_synced if o["torque"] > 85.0 or o["mscv"] > 85.0]
                if high_load and other_standby:
                    comp_notes.append(
                        (
                            "bold yellow",
                            f"COMPENSAZIONE RETE (-{deficit:.1f} MW): {other_synced_lbl} quasi al limite — "
                            f"avvia e sincronizza {other_standby_lbl} per coprire {demand_mw:.1f} MW!",
                        )
                    )
                else:
                    comp_notes.append(
                        (
                            "bold yellow",
                            f"COMPENSAZIONE RETE: mancano {deficit:.1f} MW ({compliance_pct:.0f}% -> target {target_per_synced:.1f} MW su {other_synced_lbl}) — "
                            f"apri MSCV (+1-2 tacche), chiudi eventuale Bypass e alza Pompa Secondaria su {other_synced_lbl}.",
                        )
                    )
            elif res_derived_mw > 2.5 or any(o["bypass"] > 1.0 for o in other_synced):
                byp_loops = [f"Loop {o['num']} (Bypass {o['bypass']:.0f}%)" for o in other_synced if o["bypass"] > 1.0]
                extra = f", chiudi {', '.join(byp_loops)}" if byp_loops else ""
                comp_notes.append(
                    (
                        "cyan",
                        f"Carico coperto da {other_synced_lbl} ({compliance_pct:.0f}%), ma con surplus {res_derived_mw:.1f} MW{extra}: "
                        f"regola {other_synced_lbl} verso target {target_per_synced:.1f} MW con Bypass 0% per massima efficienza.",
                    )
                )
            else:
                comp_notes.append(
                    (
                        "green",
                        f"Carico rete coperto al {compliance_pct:.0f}% da {other_synced_lbl} "
                        f"({rem_gen_mw:.1f} MW / Domanda {demand_mw:.1f} MW, efficienza ottimale).",
                    )
                )
        elif not other_synced:
            if other_standby:
                comp_notes.append(
                    (
                        "bold yellow",
                        f"Nessun loop connesso a rete: avvia {other_standby_lbl} per riprendere la fornitura ({demand_mw:.1f} MW) o mantieni External Power.",
                    )
                )
            elif pwr_external_kw < 0.5:
                comp_notes.append(
                    (
                        "bold yellow",
                        "Nessun altro loop connesso a rete: verifica che External Power o Backup Generators sostengano l'impianto.",
                    )
                )

    # 2) Compensazione termica Core
    if lp["prim_pump"] > 0.5:
        if other_avail:
            comp_notes.append(
                (
                    "yellow",
                    f"RAFFREDDAMENTO CORE: quando porti Pompa Primaria {n} ({lp['prim_pump']:.0f}%) a 0%, "
                    f"compensa alzando Pompa Primaria su {other_avail_lbl} o inserendo leggermente le barre (Rods ora {rods_pos:.0f}%).",
                )
            )
        else:
            comp_notes.append(
                (
                    "bold red",
                    f"RAFFREDDAMENTO CORE: Loop {n} è l'unico circuito attivo! Inserisci le barre (o SCRAM) prima di spegnere Pompa Primaria {n}!",
                )
            )
    else:
        if core_temp > core_temp_op + 10.0 or core_crit > 0.25:
            comp_notes.append(
                (
                    "yellow",
                    f"CORE CALDO ({core_temp:.1f}°C, crit. {core_crit:+.1f}) con Loop {n} fermo: "
                    + (f"compensa aumentando Pompa Primaria su {other_avail_lbl} o " if other_avail else "")
                    + f"inserendo le barre (Rods ora {rods_pos:.0f}%).",
                )
            )
        else:
            comp_notes.append(
                (
                    "green",
                    f"Raffreddamento Core compensato ({core_temp:.1f}°C vs target {core_temp_op:.0f}°C).",
                )
            )

    # --- CHECKLIST MANOVRA DI SICUREZZA (7 PASSI + DRENAGGIO OPZIONALE) ---
    steps: list[tuple[bool, str]] = []

    # Step 1: MSCV a 0%
    s1_done = lp["mscv"] <= 0.5
    if s1_done:
        steps.append((True, f"MSCV {n} chiusa (0%)"))
    elif lp["connected"]:
        steps.append(
            (
                False,
                f"Riduci lentamente MSCV {n} a 0% (ora {lp['mscv']:.0f}%) trasferendo il carico sugli altri loop",
            )
        )
    else:
        steps.append((False, f"Chiudi completamente MSCV {n} allo 0% (ora {lp['mscv']:.0f}%) per isolare la turbina"))

    # Step 2: Disconnessione Circuit Breaker
    s2_done = not lp["connected"]
    if s2_done:
        steps.append((True, f"Generatore {n} sconnesso (Circuit Breaker aperto)"))
    else:
        steps.append((False, f"Apri Circuit Breaker {n} (dopo aver scaricato potenza con MSCV {n} verso 0%)"))

    # Step 3: Arresto Turbina
    s3_done = lp["rpm"] <= 5.0
    if s3_done:
        steps.append((True, f"Turbina {n} ferma (0 RPM)"))
    else:
        steps.append((False, f"Attendi arresto Turbina {n} ({lp['rpm']:.0f} RPM -> 0 RPM)"))

    # Step 4: Pompe Primaria e Secondaria a 0%
    s4_done = lp["prim_pump"] <= 0.5 and lp["sec_pump"] <= 0.5
    if s4_done:
        steps.append((True, f"Pompe Primaria e Secondaria {n} spente (0%)"))
    else:
        p_open = []
        if lp["prim_pump"] > 0.5:
            p_open.append(f"Pompa Primaria {n} ({lp['prim_pump']:.0f}%)")
        if lp["sec_pump"] > 0.5:
            p_open.append(f"Pompa Secondaria {n} ({lp['sec_pump']:.0f}%)")
        steps.append((False, f"Porta allo 0%: {', '.join(p_open)}"))

    # Step 5: Isolamento lato Primario (valvole A1/B1/C1 Inlet, A2/B2/C2 Outlet, A3/B3/C3 Primary Suction)
    pref = lp.get("scada_prefix", str(n))
    s5_done = lp["v_core_in"] <= 0.5 and lp["v_core_out"] <= 0.5 and lp["v_feed"] <= 0.5
    if s5_done:
        steps.append((True, f"Valvole Primario Loop {n} chiuse ({pref}1 Inlet / {pref}2 Outlet / {pref}3 Suction = 0%)"))
    else:
        v_open = []
        if lp["v_core_in"] > 0.5:
            v_open.append(f"{pref}1 Core In ({lp['v_core_in']:.0f}%)")
        if lp["v_core_out"] > 0.5:
            v_open.append(f"{pref}2 Core Out ({lp['v_core_out']:.0f}%)")
        if lp["v_feed"] > 0.5:
            v_open.append(f"{pref}3 Prim Suction ({lp['v_feed']:.0f}%)")
        prefix = "Chiudi valvole Primario" if s4_done else "Dopo aver fermato Pompa Primaria, chiudi valvole Primario"
        c2_hint = " (NB: su Loop 3 tieni C2 aperta se vuoi mantenere il Pressurizer collegato al Core!)" if n == 3 else ""
        steps.append((False, f"{prefix}: {', '.join(v_open)} (ferma il riscaldamento dell'STG){c2_hint}"))

    # Step 6: Depressurizzazione e raffreddamento STG/Turbina
    s6_done = lp["sec_press"] <= 1.5 and lp["sec_temp"] <= 85.0 and lp["turb_temp"] <= 85.0
    if s6_done:
        steps.append(
            (True, f"Circuito depressurizzato e freddo (STG {lp['sec_press']:.1f} bar / {lp['sec_temp']:.0f}°C, Turb {lp['turb_temp']:.0f}°C)")
        )
    elif lp["bypass"] < 95.0:
        steps.append(
            (
                False,
                f"Apri Bypass {n} al 100% (ora {lp['bypass']:.0f}%) per scaricare pressione ({lp['sec_press']:.1f} bar) "
                f"e raffreddare (STG {lp['sec_temp']:.0f}°C, Turb {lp['turb_temp']:.0f}°C)",
            )
        )
    else:
        steps.append(
            (
                False,
                f"Raffreddamento in corso con Bypass 100%: STG {lp['sec_press']:.1f} bar / {lp['sec_temp']:.0f}°C, "
                f"Turbina {lp['turb_temp']:.0f}°C (attendi < 1.5 bar e < 85°C; se lento apri STG Vent {n})",
            )
        )

    # Step 7: Isolamento Secondario / Condensatore (A5/B5/C5 Exhaust, A6/B6/C6 Feed) solo dopo depressurizzazione
    s7_valves_closed = lp["v_cond_in"] <= 0.5 and lp["v_cond_out"] <= 0.5
    s7_done = s6_done and s7_valves_closed
    if s7_done:
        steps.append((True, f"Isolamento Secondario/Condensatore Loop {n} completato ({pref}5 Exhaust / {pref}6 Feed = 0%)"))
    else:
        sec_open = []
        if lp["v_cond_in"] > 0.5:
            sec_open.append(f"{pref}5 Exhaust ({lp['v_cond_in']:.0f}%)")
        if lp["v_cond_out"] > 0.5:
            sec_open.append(f"{pref}6 Feed ({lp['v_cond_out']:.0f}%)")
        if not s6_done:
            steps.append(
                (
                    False,
                    f"Dopo la depressurizzazione (step 6), chiudi valvole Secondario/Condensatore: {', '.join(sec_open) or 'già chiuse'}",
                )
            )
        else:
            steps.append((False, f"Chiudi valvole isolamento Secondario/Condensatore: {', '.join(sec_open)}"))

    done_count = sum(1 for ok, _ in steps if ok)
    turbine_ready = s1_done and s2_done and s3_done and lp["turb_temp"] <= 85.0
    full_isolated = done_count == len(steps)

    # Nota opzionale drenaggio STG
    if lp["fill_pct"] <= 2.0:
        drain_note = f"STG {n} drenato (H2O {lp['fill_pct']:.0f}%)."
    else:
        drain_note = (
            f"Drenaggio STG opzionale (H2O {lp['fill_pct']:.0f}%, Drain {lp['drain_pct']:.0f}%): "
            f"necessario solo per riparazioni su STG/tubi, NON per la sola Turbina/Generatore."
        )

    if full_isolated:
        status_badge = "ISOLAMENTO COMPLETO - SICURO PER QUALSIASI INTERVENTO"
        badge_style = "bold green"
    elif turbine_ready:
        status_badge = f"TURBINA PRONTA PER MANUTENZIONE ({done_count}/{len(steps)} step)"
        badge_style = "bold cyan"
    else:
        status_badge = f"MANOVRA IN CORSO ({done_count}/{len(steps)} step completati)"
        badge_style = "bold magenta"

    return {
        "loop_num": n,
        "status_badge": status_badge,
        "badge_style": badge_style,
        "steps": steps,
        "comp_notes": comp_notes,
        "drain_note": drain_note,
    }


def build_loop_startup_guide(
    lp: dict[str, Any],
    prz_press: float,
    prz_press_op: float,
    cond_vac_pct: float,
    cond_press: float,
    peer_loops: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Checklist passo-passo (10 step) per riattivare e sincronizzare un loop fermo / appena uscito da manutenzione."""
    n = lp["num"]
    pref = lp.get("scada_prefix", str(n))
    steps: list[tuple[bool, str]] = []

    # Step 1: Valvole di isolamento Primario & Secondario aperte al 100%, Vent/Drain chiuse
    closed_v = []
    if lp["v_core_in"] < 95.0:
        closed_v.append(f"{pref}1 Core In ({lp['v_core_in']:.0f}%)")
    if lp["v_core_out"] < 95.0:
        closed_v.append(f"{pref}2 Core Out ({lp['v_core_out']:.0f}%)")
    if lp["v_feed"] < 95.0:
        closed_v.append(f"{pref}3 Prim Suction ({lp['v_feed']:.0f}%)")
    if lp["v_cond_in"] < 95.0:
        closed_v.append(f"{pref}5 Exhaust ({lp['v_cond_in']:.0f}%)")
    if lp["v_cond_out"] < 95.0:
        closed_v.append(f"{pref}6 Feed ({lp['v_cond_out']:.0f}%)")
    s1_done = len(closed_v) == 0 and (not lp["stg_vent"]) and lp["drain_pct"] <= 0.5
    if s1_done:
        steps.append((True, f"Valvole circuito Loop {n} ({pref}1-{pref}3, {pref}5-{pref}6) tutte al 100% e Vent/Drain chiuse"))
    else:
        extra_vd = []
        if lp["stg_vent"]:
            extra_vd.append(f"chiudi SG Vent {n}")
        if lp["drain_pct"] > 0.5:
            extra_vd.append(f"chiudi Drain {n} ({lp['drain_pct']:.0f}%)")
        msg1 = f"Apri al 100%: {', '.join(closed_v)}" if closed_v else ""
        if extra_vd:
            msg1 = (msg1 + "; " if msg1 else "") + ", ".join(extra_vd)
        steps.append((False, msg1))

    # Step 2: Pompa Primaria (A1/B1/C1) a >=15% e pressione Pressurizer 150-170 bar
    prz_ok = (prz_press_op - 12.0) <= prz_press <= (prz_press_op + 18.0)
    s2_done = lp["prim_pump"] >= 14.0 and prz_ok
    if s2_done:
        steps.append((True, f"Pompa Primaria {pref}1 attiva ({lp['prim_pump']:.0f}%) e Pressurizer OK ({prz_press:.1f} bar)"))
    else:
        parts2 = []
        if lp["prim_pump"] < 14.0:
            parts2.append(f"imposta Pompa Primaria {pref}1 ({lp['prim_pump']:.0f}% -> 15%) per far circolare acqua calda dal Core allo SG {pref}")
        if not prz_ok:
            parts2.append(f"porta Pressurizer in fascia {prz_press_op-10:.0f}-{prz_press_op+10:.0f} bar (ora {prz_press:.1f} bar)")
        steps.append((False, "; ".join(parts2)))

    # Step 3: Pompa Secondaria (A2/B2/C2) attiva (o livello SG già buono >=50%)
    s3_done = lp["sec_pump"] >= 10.0 or lp["fill_pct"] >= 50.0
    if s3_done:
        steps.append((True, f"Alimentazione secondaria pronta (Pompa {pref}2 {lp['sec_pump']:.0f}%, H2O {lp['fill_pct']:.0f}%)"))
    else:
        steps.append((False, f"Imposta Pompa Secondaria {pref}2 ({lp['sec_pump']:.0f}% -> 25-30%) finché la velocità reale si stabilizza"))

    # Step 4: Bypass chiuso (0%) e Pressione SG >= 35 bar
    s4_done = lp["sec_press"] >= 35.0 and lp["bypass"] <= 2.0
    if s4_done:
        steps.append((True, f"Pressione SG {pref} pronta ({lp['sec_press']:.1f} bar >= 35 bar, Bypass {lp['bypass']:.0f}%)"))
    else:
        b_msg = f"CHIUDI Bypass {n} ({lp['bypass']:.0f}% -> 0%) e " if lp["bypass"] > 2.0 else ""
        steps.append((False, f"{b_msg}attendi Pressione SG {pref} >= 35 bar (ora {lp['sec_press']:.1f} bar)"))

    # Step 5: Livello acqua SG tra 50% e 70%
    s5_done = 48.0 <= lp["fill_pct"] <= 72.0
    if s5_done:
        steps.append((True, f"Livello H2O SG {pref} in fascia avvio ({lp['fill_pct']:.0f}% in 50-70%)"))
    elif lp["fill_pct"] < 48.0:
        steps.append((False, f"Alza livello H2O SG {pref} verso 55-65% (ora {lp['fill_pct']:.0f}%) aumentando Pompa {pref}2"))
    else:
        steps.append((False, f"Abbassa livello H2O SG {pref} verso 55-65% (ora {lp['fill_pct']:.0f}%) riducendo Pompa {pref}2 (ora {lp['sec_pump']:.0f}%)"))

    # Step 6: Apri MSCV dolcemente da 1% per avviare rotazione turbina (coppia 3-12%, vuoto ok)
    vac_ok = cond_vac_pct >= 98.5 and cond_press <= 0.25
    s6_done = lp["mscv"] >= 1.0 and lp["rpm"] >= 150.0 and vac_ok
    if s6_done:
        steps.append((True, f"Ammissione vapore attiva (MSCV {lp['mscv']:.0f}%, Turbina {lp['rpm']:.0f} RPM, Coppia {lp['torque']:.0f}%)"))
    else:
        v_warn = f" [ATTENZIONE: verifica vuoto Condensatore {cond_vac_pct:.1f}%]" if not vac_ok else ""
        steps.append(
            (
                False,
                f"Apri MSCV {n} ({pref}4 Admission) da 1% a piccoli passi (tieni coppia 3-12%, max 12%, Bypass 0%) per avviare Turbina {pref}{v_warn}",
            )
        )

    # Step 7: Accelerazione fino a 3050-3060 RPM
    s7_done = lp["rpm"] >= 3050.0 and vac_ok
    if s7_done:
        steps.append((True, f"Turbina {pref} a velocità sincrona ({lp['rpm']:.1f} RPM, vuoto {cond_vac_pct:.1f}%)"))
    else:
        steps.append(
            (
                False,
                f"Attendi accelerazione Turbina {pref} a 3050-3060 RPM (ora {lp['rpm']:.0f} RPM, MSCV {lp['mscv']:.0f}%, vuoto {cond_vac_pct:.1f}%)",
            )
        )

    # Step 8: Sincronizzazione Frequenza (3060 RPM / 50 Hz) e Tensione (22.0 kV)
    gen_kv = lp["gen_v"] / 1000.0
    rpm_sync_ok = 3059.0 <= lp["rpm"] <= 3061.0
    kv_sync_ok = 21.5 <= gen_kv <= 22.5
    s8_done = lp["connected"] or (s7_done and rpm_sync_ok and kv_sync_ok)
    if s8_done:
        steps.append((True, f"Frequenza e Tensione sincronizzate ({lp['rpm']:.1f} RPM | {lp['gen_hz']:.1f} Hz | {gen_kv:.2f} kV)"))
    else:
        p8 = []
        if not rpm_sync_ok:
            p8.append(f"usa RPM {'Raise' if lp['rpm'] < 3060 else 'Lower'} verso 3060 RPM (ora {lp['rpm']:.1f})")
        if not kv_sync_ok:
            p8.append(f"regola Field Excitation verso 22.0 kV (ora {gen_kv:.2f} kV)")
        steps.append((False, f"Sincronizza Generatore {n}: " + " e ".join(p8) + " (controlla il Sincroscopio)"))

    # Step 9: Chiusura Circuit Breaker (fase a ore 12, LED verde)
    s9_done = lp["connected"]
    if s9_done:
        steps.append((True, f"Circuit Breaker {n} CHIUSO — Generatore {n} connesso alla rete!"))
    else:
        steps.append(
            (
                False,
                f"Con LED VERDE a ore 12 sul Sincroscopio e spia SYNC attiva: CHIUDI Circuit Breaker {n}",
            )
        )

    # Step 10: Presa di carico & allineamento ai loop attivi
    gen_mw = lp["gen_kw"] / 1000.0
    peers = [p for p in (peer_loops or []) if p.get("num") != n and p.get("connected")]
    if peers:
        t_mscv = sum(float(p["mscv"]) for p in peers) / len(peers)
        t_prim = sum(float(p["prim_pump"]) for p in peers) / len(peers)
        t_sec = sum(float(p["sec_pump"]) for p in peers) / len(peers)
        t_p = sum(float(p["sec_press"]) for p in peers) / len(peers)
        aligned_now = (
            lp["connected"]
            and abs(lp["mscv"] - t_mscv) <= 4.0
            and abs(lp["prim_pump"] - t_prim) <= 5.0
            and abs(lp["sec_pump"] - t_sec) <= 6.0
            and abs(lp["sec_press"] - t_p) <= 6.0
        )
        if aligned_now:
            steps.append((True, f"Loop {n} allineato ai peer ({gen_mw:.1f} MW, MSCV {lp['mscv']:.0f}%) — pronto per LINK LOOP"))
        else:
            steps.append(
                (
                    False,
                    f"Prendi carico e allinea Loop {n} ai peer (target: MSCV ~{t_mscv:.0f}%, "
                    f"Prim {pref}1 ~{t_prim:.0f}%, Sec {pref}2 ~{t_sec:.0f}%, STG ~{t_p:.0f} bar) prima di LINK LOOP",
                )
            )
    else:
        s10_done = lp["connected"] and gen_mw >= 5.0
        if s10_done:
            steps.append((True, f"Loop {n} in servizio a carico ({gen_mw:.1f} MW)"))
        else:
            steps.append(
                (
                    False,
                    f"Prendi carico gradualmente aprendo MSCV {n} e bilanciando Pompe {pref}1/{pref}2 (H2O ~50%, vuoto 99.9%)",
                )
            )

    done_count = sum(1 for ok, _ in steps if ok)
    badge = f"RIATTIVAZIONE LOOP {n} ({pref}) IN CORSO ({done_count}/{len(steps)} step)"
    return {
        "loop_num": n,
        "scada_prefix": pref,
        "title": f"RIATTIVAZIONE & MESSA IN SERVIZIO LOOP {n} ({pref})",
        "status_badge": badge,
        "badge_style": "bold cyan",
        "steps": steps,
    }


def compute_loop_alignment_state(
    loops_info: list[dict[str, Any]],
    linked_loops: bool,
    in_core_procedure: bool = False,
) -> dict[str, Any]:
    """Valuta stato multi-loop: STARTUP (riattivazione loop), ALIGNING (convergenza peer), LINK_READY, LINKED o SINGLE."""
    op_loops = [lp for lp in loops_info if lp["installed"] and not lp["in_maintenance"]]
    conn_loops = [lp for lp in op_loops if lp["connected"]]
    starting_loops = [lp for lp in op_loops if not lp["connected"]]

    empty_deltas = {
        "prim": 0.0,
        "sec": 0.0,
        "mscv": 0.0,
        "bypass": 0.0,
        "press": 0.0,
        "fill": 0.0,
        "mw": 0.0,
    }
    if in_core_procedure or len(op_loops) <= 1:
        return {
            "phase": "SINGLE",
            "needs_alignment": False,
            "aligned_ready_for_link": False,
            "suspend_link": False,
            "align_pct": 100.0,
            "op_nums": [lp["num"] for lp in op_loops],
            "connected_nums": [lp["num"] for lp in conn_loops],
            "starting_nums": [lp["num"] for lp in starting_loops],
            "deltas": empty_deltas,
            "peer_targets": {},
            "summary": "Regime singolo loop o procedura Core in corso",
        }

    # Se c'è almeno un loop operativo ancora non sincronizzato alla rete -> fase STARTUP
    if starting_loops:
        st_lbl = "/".join(lp.get("scada_prefix", str(lp["num"])) for lp in starting_loops)
        return {
            "phase": "STARTUP",
            "needs_alignment": False,
            "aligned_ready_for_link": False,
            "suspend_link": True,
            "align_pct": 0.0,
            "op_nums": [lp["num"] for lp in op_loops],
            "connected_nums": [lp["num"] for lp in conn_loops],
            "starting_nums": [lp["num"] for lp in starting_loops],
            "deltas": empty_deltas,
            "peer_targets": {
                "prim": round(sum(lp["prim_pump"] for lp in conn_loops) / len(conn_loops), 1),
                "sec": round(sum(lp["sec_pump"] for lp in conn_loops) / len(conn_loops), 1),
                "mscv": round(sum(lp["mscv"] for lp in conn_loops) / len(conn_loops), 1),
                "bypass": round(sum(lp["bypass"] for lp in conn_loops) / len(conn_loops), 1),
                "press": round(sum(lp["sec_press"] for lp in conn_loops) / len(conn_loops), 1),
            }
            if conn_loops
            else {},
            "summary": f"Avviamento Loop {st_lbl} fino a SYNC & Breaker chiuso (Link sospeso)",
        }

    # Tutti i loop operativi (>=2) sono connessi in parallelo: misura scostamento reciproco
    d_prim = max(lp["prim_pump"] for lp in conn_loops) - min(lp["prim_pump"] for lp in conn_loops)
    d_sec = max(lp["sec_pump"] for lp in conn_loops) - min(lp["sec_pump"] for lp in conn_loops)
    d_mscv = max(lp["mscv"] for lp in conn_loops) - min(lp["mscv"] for lp in conn_loops)
    d_byp = max(lp["bypass"] for lp in conn_loops) - min(lp["bypass"] for lp in conn_loops)
    d_press = max(lp["sec_press"] for lp in conn_loops) - min(lp["sec_press"] for lp in conn_loops)
    d_fill = max(lp["fill_pct"] for lp in conn_loops) - min(lp["fill_pct"] for lp in conn_loops)
    d_mw = max(lp["gen_kw"] / 1000.0 for lp in conn_loops) - min(lp["gen_kw"] / 1000.0 for lp in conn_loops)

    deltas = {
        "prim": round(d_prim, 1),
        "sec": round(d_sec, 1),
        "mscv": round(d_mscv, 1),
        "bypass": round(d_byp, 1),
        "press": round(d_press, 1),
        "fill": round(d_fill, 1),
        "mw": round(d_mw, 1),
    }
    avg_mw = max(10.0, sum(lp["gen_kw"] / 1000.0 for lp in conn_loops) / len(conn_loops))
    controls_identical = (d_prim <= 2.0 and d_sec <= 2.0 and d_mscv <= 2.0 and d_byp <= 2.0 and d_press <= 4.0)
    is_aligned = controls_identical or (
        d_prim <= 5.0
        and d_sec <= 6.0
        and d_mscv <= 4.0
        and d_byp <= 4.0
        and d_press <= 6.0
        and d_mw <= max(6.0, 0.15 * avg_mw)
    )
    if is_aligned:
        align_pct = 100.0
    else:
        pen = (
            max(0.0, d_prim - 2.0) / 22.0
            + max(0.0, d_sec - 2.0) / 22.0
            + max(0.0, d_mscv - 2.0) / 16.0
            + max(0.0, d_byp - 2.0) / 16.0
            + max(0.0, d_press - 3.0) / 25.0
        ) / 5.0
        align_pct = max(5.0, min(99.0, round(100.0 * (1.0 - pen), 1)))

    peer_targets = {
        "prim": round(sum(lp["prim_pump"] for lp in conn_loops) / len(conn_loops), 1),
        "sec": round(sum(lp["sec_pump"] for lp in conn_loops) / len(conn_loops), 1),
        "mscv": round(sum(lp["mscv"] for lp in conn_loops) / len(conn_loops), 1),
        "bypass": round(sum(lp["bypass"] for lp in conn_loops) / len(conn_loops), 1),
        "press": round(sum(lp["sec_press"] for lp in conn_loops) / len(conn_loops), 1),
    }

    if is_aligned:
        phase = "LINKED" if linked_loops else "LINK_READY"
        needs_alignment = False
        summary = (
            "Loop allineati al 100% e in controllo collegato (LINK LOOP ON)"
            if linked_loops
            else f"Loop allineati al 100% (ΔP {d_press:.1f} bar, ΔMSCV {d_mscv:.0f}%): pronto per LINK LOOP"
        )
    else:
        phase = "ALIGNING"
        needs_alignment = True
        summary = (
            f"Allineamento peer {align_pct:.0f}% — ΔPrim {d_prim:.0f}%, ΔSec {d_sec:.0f}%, "
            f"ΔMSCV {d_mscv:.0f}%, ΔP {d_press:.1f} bar, ΔMW {d_mw:.1f} MW"
        )

    return {
        "phase": phase,
        "needs_alignment": needs_alignment,
        "aligned_ready_for_link": is_aligned,
        "suspend_link": False,
        "align_pct": align_pct,
        "op_nums": [lp["num"] for lp in op_loops],
        "connected_nums": [lp["num"] for lp in conn_loops],
        "starting_nums": [],
        "deltas": deltas,
        "peer_targets": peer_targets,
        "summary": summary,
    }


def compute_thermal_efficiency(
    loops_info: list[dict[str, Any]],
    core_temp: float,
    core_temp_op: float,
    prz_press: float,
    prz_press_op: float,
    cond_vac_pct: float,
    cond_press: float,
    cond_temp: float,
    cond_pump_spd: float,
    total_gen_mw: float,
    demand_mw: float,
    res_derived_mw: float,
    tracker: AdaptiveTracker | None = None,
    sim_dt: float = 0.0,
    model: PlantModel | None = None,
    max_power_event: bool = False,
) -> tuple[float | None, list[str]]:
    """Calcola indice di efficienza termica (0-100%) e manovre coordinate bilanciate (passi non lineari dolci)."""
    synced_loops = [lp for lp in loops_info if lp["connected"] and not lp["in_maintenance"]]
    if not synced_loops or total_gen_mw <= 0.1:
        if tracker:
            tracker.clear("eff_resistor")
        return None, []

    tips: list[str] = []
    score = 100.0
    target_mw_each = (demand_mw / len(synced_loops)) if demand_mw > 0 else 0.0

    # 1. Perdite coordinate su Bypass + Resistor Banks (surplus disabilitato durante Evento Max Power!)
    has_res_waste = (not max_power_event) and res_derived_mw > 1.5 and total_gen_mw > 0
    if (not max_power_event) and res_derived_mw > 0.5 and total_gen_mw > 0:
        res_loss_pct = (res_derived_mw / total_gen_mw) * 100.0
        score -= min(35.0, res_loss_pct * 1.1)

    res_scale, res_esc, res_note = (
        tracker.observe(
            "eff_resistor",
            sum(lp["mscv"] + lp["bypass"] for lp in synced_loops),
            res_derived_mw,
            desired_dir=-1,
            sim_dt=sim_dt,
            ctrl_tol=0.8,
            metric_tol=1.5,
            eval_window=9.0,
        )
        if (tracker and has_res_waste)
        else (1.0, 0, "")
    )
    if tracker and not has_res_waste:
        tracker.clear("eff_resistor")

    for lp in synced_loops:
        n = lp["num"]
        lp_mw = lp["gen_kw"] / 1000.0
        has_byp = lp["bypass"] > 1.0
        if has_byp:
            denom = max(1.0, lp["mscv"] + lp["bypass"])
            score -= min(25.0, (lp["bypass"] / denom) * 45.0)

        # Calcolo assetto di equilibrio appreso (non lineare) per questo loop
        if model is not None and target_mw_each > 0:
            eq_mscv = model.predict_mscv_target(n, target_mw_each, lp["sec_press"], lp["mscv"], lp_mw)
            out_scale = clamp(target_mw_each / max(1.0, lp_mw), 0.5, 1.4) if has_res_waste else 1.0
            eq_sec, _ = model.balanced_sec_pump(n, lp["sec_pump"], lp["fill_pct"], lp["inlet"], lp["outlet"], out_scale)
            eq_prim = model.balanced_prim_pump(n, target_mw_each, lp["prim_pump"], lp["sec_press"])
        else:
            eq_mscv = clamp(lp["mscv"] - 1.0, 1.0, 100.0)
            eq_sec = lp["sec_pump"]
            eq_prim = lp["prim_pump"]

        # Manovra coordinata Bypass + Resistor Surplus (con target bloccati 15s per evitare sfarfallio)
        if has_byp and lp["sec_press"] < 80.0 and lp["torque"] < 90.0:
            step_b = -min(lp["bypass"], clamp(round(4.0 + lp["bypass"] * 0.25), 4.0, 8.0))
            d_prim = clamp(round((eq_prim - lp["prim_pump"]) * 0.5), -4.0, -1.0) if lp["prim_pump"] > eq_prim + 1.0 else -2.0
            if tracker is not None:
                step_b, st_b = tracker.latch_step(f"eff_byp_{n}", lp["bypass"], step_b, 0.0, 100.0, hold_s=16.0, settle_s=14.0, tol=2.0)
                d_prim, st_p = tracker.latch_step(f"eff_prim_{n}", lp["prim_pump"], d_prim, 5.0, 100.0, hold_s=16.0, settle_s=14.0, tol=1.2)
                if st_b.startswith("SETTLING:") and st_p.startswith("SETTLING:"):
                    continue
            byp_txt, _, _ = fmt_step(f"Bypass {n}", lp["bypass"], step_b)
            prim_txt, _, _ = fmt_step(f"Pompa Prim {n}", lp["prim_pump"], d_prim, "%", 5.0, 100.0)
            extra_mscv = ""
            if has_res_waste:
                d_mscv = clamp(round((eq_mscv - lp["mscv"]) * 0.6 * min(1.4, res_scale)), -2.0, -1.0)
                d_sec = clamp(round((eq_sec - lp["sec_pump"]) * 0.6), -5.0, 5.0)
                if tracker is not None:
                    d_mscv, _ = tracker.latch_step(f"eff_mscv_{n}", lp["mscv"], d_mscv, 1.0, 100.0, hold_s=16.0, settle_s=14.0, tol=0.6)
                    d_sec, _ = tracker.latch_step(f"eff_sec_{n}", lp["sec_pump"], d_sec, 0.0, 100.0, hold_s=16.0, settle_s=14.0, tol=1.2)
                m_txt, _, _ = fmt_step(f"MSCV {n}", lp["mscv"], d_mscv, "%", 1.0, 100.0)
                s_txt, _, _ = fmt_step(f"Pompa Sec {n}", lp["sec_pump"], d_sec)
                extra_mscv = f" + {m_txt} + {s_txt}"
            tips.append(
                f"Manovra bilanciata Loop {n} (spreco Bypass {lp['bypass']:.0f}% / Resistor {res_derived_mw:.1f} MW): "
                f"{byp_txt} + {prim_txt}{extra_mscv} (target ~{target_mw_each:.1f} MW, Bypass 0%)."
            )
        elif has_res_waste:
            d_mscv = clamp(round((eq_mscv - lp["mscv"]) * 0.7 * min(1.5, res_scale)), -3.0, -1.0)
            d_sec = clamp(round((eq_sec - lp["sec_pump"]) * 0.7), -5.0, 5.0)
            d_prim = clamp(round((eq_prim - lp["prim_pump"]) * 0.5), -4.0, -1.0) if (res_esc >= 2 or lp["prim_pump"] > eq_prim + 3.0) else 0.0
            if tracker is not None:
                d_mscv, st_m = tracker.latch_step(f"eff_mscv_{n}", lp["mscv"], d_mscv, 1.0, 100.0, hold_s=16.0, settle_s=14.0, tol=0.6)
                d_sec, st_s = tracker.latch_step(f"eff_sec_{n}", lp["sec_pump"], d_sec, 0.0, 100.0, hold_s=16.0, settle_s=14.0, tol=1.2)
                if abs(d_prim) >= 0.5:
                    d_prim, _ = tracker.latch_step(f"eff_prim_{n}", lp["prim_pump"], d_prim, 5.0, 100.0, hold_s=16.0, settle_s=14.0, tol=1.2)
                if st_m.startswith("SETTLING:"):
                    continue
            parts_e = []
            if abs(d_mscv) >= 0.5:
                parts_e.append(fmt_step(f"MSCV {n}", lp["mscv"], d_mscv, "%", 1.0, 100.0)[0])
            if abs(d_sec) >= 1.0:
                parts_e.append(fmt_step(f"Pompa Sec {n}", lp["sec_pump"], d_sec)[0])
            if abs(d_prim) >= 1.0:
                parts_e.append(fmt_step(f"Pompa Prim {n}", lp["prim_pump"], d_prim, "%", 5.0, 100.0)[0])
            if parts_e:
                tips.append(
                    f"Azzera surplus Resistor Banks (-{res_derived_mw:.1f} MW) su Loop {n}: "
                    f"{' + '.join(parts_e)} (target ~{target_mw_each:.1f} MW, 0 MW dissipati)."
                )

    # 2. Qualità vapore STG (solo in fascia 45-62 bar: sotto 45 bar è già gestita in P1 STAB!)
    for lp in synced_loops:
        if 45.0 <= lp["sec_press"] < 62.0:
            score -= min(15.0, (62.0 - lp["sec_press"]) * 0.4)
            delta_p = clamp(round(4.0 * math.tanh((70.0 - lp["sec_press"]) / 15.0)), 1.0, 4.0)
            p_txt, _, _ = fmt_step(f"Pompa Prim {lp['num']}", lp["prim_pump"], delta_p, "%", 0.0, 100.0)
            tips.append(
                f"Pressione STG Loop {lp['num']} sub-ottimale ({lp['sec_press']:.1f} bar vs 68-76 bar): "
                f"{p_txt} gradualmente per migliorare entalpia vapore."
            )
        elif lp["sec_press"] < 45.0:
            score -= 15.0
        if abs(lp["inlet"] - lp["outlet"]) > 6.0 and (lp["fill_pct"] < 48.0 or lp["fill_pct"] > 68.0):
            score -= 3.0

    # 3. Punto operativo Core / Pressurizer
    if core_temp < core_temp_op - 12.0:
        score -= min(12.0, (core_temp_op - core_temp) * 0.25)
    if prz_press < prz_press_op - 12.0:
        score -= min(8.0, (prz_press_op - prz_press) * 0.15)

    # 4. Vuoto & Raffreddamento Condensatore (passi dolci)
    if cond_vac_pct < 99.5 or cond_press > 0.15:
        score -= min(20.0, (99.9 - cond_vac_pct) * 4.0 + max(0.0, cond_press - 0.1) * 20.0)
        tips.append(
            f"Ottimizza vuoto Condensatore ({cond_vac_pct:.1f}% / {cond_press:.2f} bar -> target 99.9% / 0.10 bar) per massima resa turbine."
        )
    elif cond_temp < 22.0 and cond_pump_spd > 15.0:
        score -= 2.0
        delta_c = -clamp(round(4.0 * math.tanh((25.0 - cond_temp) / 6.0)), 1.0, max(1.0, cond_pump_spd - 8.0))
        c_txt, _, _ = fmt_step("Condenser Cooling Pump", cond_pump_spd, delta_c, "%", 5.0, 100.0)
        tips.append(
            f"Condensatore sovra-raffreddato ({cond_temp:.1f}°C): {c_txt} (target 25-32°C a 0.10 bar) per ridurre autoconsumo."
        )

    if max_power_event:
        for lp in synced_loops:
            n = lp["num"]
            if lp["torque"] < 90.0 and lp["sec_press"] >= 60.0 and lp["bypass"] <= 2.0 and lp["mscv"] < 98.0:
                dm = 2.0
                if tracker is not None:
                    dm, st_m = tracker.latch_step(f"maxp_mscv_{n}", lp["mscv"], dm, 1.0, 100.0, hold_s=20.0, settle_s=16.0, tol=0.6)
                    if st_m.startswith("SETTLING:"):
                        continue
                if abs(dm) >= 0.5:
                    m_txt, _, _ = fmt_step(f"MSCV {n}", lp["mscv"], dm)
                    p_txt, _, _ = fmt_step(f"Pompa Prim {n}", lp["prim_pump"], 3.0, "%", 5.0, 100.0)
                    tips.append(
                        f"[EVENTO MAX POWER] Loop {n} ha margine (coppia {lp['torque']:.0f}% < 95%, STG {lp['sec_press']:.0f} bar): "
                        f"puoi salire dolcemente con {m_txt} + {p_txt} (fermati prima del 95-100% coppia per evitare danni!)."
                    )

    return max(0.0, min(100.0, score)), tips


def build_core_maintenance_guide(
    core_mode: str,
    loops_info: list[dict[str, Any]],
    core_temp: float,
    core_temp_op: float,
    core_temp_residual: bool,
    core_press: float,
    core_press_op: float,
    core_crit: float,
    rods_pos: float,
    primary_lvl: float,
    core_wear: float,
    fuel_avg: float,
    open_hatches: list[int],
    prz_press: float,
    prz_press_op: float,
    prz_fill: float,
    prz_heaters: bool,
    prz_vent_pct: float,
    prz_relief_pct: float,
    prz_spray_pct: float,
    core_vent_pct: float,
    cond_vac_pct: float,
    cond_press: float,
    cond_pump_on: bool,
    vac_mode: str,
    pwr_external_kw: float,
    pwr_batt_kw: float,
    any_connected: bool,
    gen1_mode: str,
    core_op_mode: str = "NOMINAL",
    core_pool_vol: float = 0.0,
    vac_pump_on: bool = False,
    cond_pump_spd: float = 0.0,
    smsi_pct: float = 0.0,
    omsi_pct: float = 0.0,
) -> dict[str, Any]:
    """Genera checklist dinamica passo-passo per Spegnimento Totale (Core + Loop + Ausiliari) o Accensione Core."""
    installed_loops = [lp for lp in loops_info if lp["installed"]]
    avail_loops = [lp for lp in installed_loops if not lp["in_maintenance"]]
    cool_pool = avail_loops if avail_loops else installed_loops
    cool_lbl = ", ".join(f"Loop {lp['num']}" for lp in cool_pool) or "un loop installato"
    avail_lbl = ", ".join(f"Loop {lp['num']}" for lp in avail_loops) or cool_lbl

    steps: list[tuple[bool, str]] = []

    if core_mode == "shutdown":
        # --- SPEGNIMENTO TOTALE IMPIANTO (CORE + LOOP + SG + AUSILIARI) ---
        # 1. External Power pronta (evita blackout allo scollegamento turbine)
        s1_done = (pwr_external_kw > 0.5) or (not any_connected and pwr_batt_kw < 0.5)
        if s1_done:
            steps.append((True, f"Alimentazione di supporto attiva (External {pwr_external_kw:.0f} kW, Backup G1: {gen1_mode})"))
        else:
            steps.append(
                (
                    False,
                    f"ACCENDI External Power (e imposta Backup Gen su AUTOMATIC, ora G1: {gen1_mode}) PRIMA di scaricare le turbine!",
                )
            )

        # 2. Arresto immediato fissione (Barre di Controllo 100%)
        s2_done = rods_pos >= 99.5 and core_crit <= 0.05
        if s2_done:
            steps.append((True, f"Barre di controllo inserite al 100% (crit. {core_crit:+.1f})"))
        else:
            steps.append(
                (
                    False,
                    f"INSERISCI tutte le barre di controllo al 100% (ora {rods_pos:.0f}%, crit. {core_crit:+.1f}) per arrestare subito la fissione",
                )
            )

        # 3. Scarico e disconnessione di tutte le turbine
        spinning = [lp for lp in installed_loops if lp["connected"] or lp["mscv"] > 0.5 or lp["rpm"] > 5.0]
        s3_done = len(spinning) == 0
        if s3_done:
            steps.append((True, "Tutte le turbine scollegate e ferme (MSCV 0%, Breaker aperti, 0 RPM)"))
        else:
            lbls = ", ".join(
                f"L{lp['num']} (MSCV {lp['mscv']:.0f}%, {lp['rpm']:.0f} RPM)" for lp in spinning
            )
            steps.append(
                (
                    False,
                    f"Chiudi MSCV allo 0%, apri Circuit Breaker (Field Excitation OFF) e ferma le turbine: {lbls} (apri Bypass se pressione SG sale)",
                )
            )

        # 4. Raffreddamento attivo Core mantenendo pressione (evita vapore nel primario!)
        s4_done = core_temp <= 85.0 and not core_temp_residual
        if s4_done:
            steps.append((True, f"Core raffreddato in sicurezza ({core_temp:.1f}°C <= 85°C)"))
        else:
            cooling_loops = [lp for lp in cool_pool if lp["prim_pump"] >= 15.0]
            byp_ok = any(lp["bypass"] >= 80.0 for lp in cooling_loops)
            if not cooling_loops:
                steps.append(
                    (
                        False,
                        f"Raffredda Core ({core_temp:.1f}°C -> < 85°C): tieni accesa almeno 1 Pompa Primaria/Secondaria su {cool_lbl} con Bypass 100% (NON depressurizzare sopra 95°C!)",
                    )
                )
            elif not byp_ok or not cond_pump_on:
                steps.append(
                    (
                        False,
                        f"Raffredda Core ({core_temp:.1f}°C -> < 85°C): apri Bypass al 100% su {cool_lbl} e tieni attiva Condenser Cooling Pump (mantieni pressione > 30 bar finché T > 95°C!)",
                    )
                )
            else:
                res_txt = " [calore residuo attivo]" if core_temp_residual else ""
                steps.append(
                    (
                        False,
                        f"Raffreddamento Core in corso ({core_temp:.1f}°C -> < 85°C{res_txt}): mantieni pompe e Bypass 100% su {cool_lbl} fino a < 85°C, NON aprire Vent prima di 95°C",
                    )
                )

        # 5. Spegnimento Riscaldatori Pressurizer & Depressurizzazione (SOLO sotto 95°C!)
        s5_done = (core_temp <= 95.0) and (not prz_heaters) and (core_press <= 2.5)
        if s5_done:
            steps.append((True, f"Primario depressurizzato ({core_press:.1f} bar) e Riscaldatori Pressurizer OFF"))
        elif core_temp > 95.0:
            htr_txt = "SPEGNI subito Riscaldatori Pressurizer e " if prz_heaters else ""
            steps.append(
                (
                    False,
                    f"{htr_txt}ATTENDI Core < 95°C (ora {core_temp:.1f}°C) prima di depressurizzare (ora {core_press:.1f} bar) per evitare vapore nel primario",
                )
            )
        else:
            htr_txt = "SPEGNI Riscaldatori Pressurizer e " if prz_heaters else ""
            steps.append(
                (
                    False,
                    f"{htr_txt}apri Pressurizer Vent / Core Vent fino a pressione < 2 bar (ora {core_press:.1f} bar)",
                )
            )

        # 6. Spegnimento pompe circolazione, modalità SHUTDOWN e raffreddamento finale (<= 60°C)
        running_pumps = [lp for lp in installed_loops if lp["prim_pump"] > 0.5 or lp["sec_pump"] > 0.5]
        mode_sd_ok = core_op_mode == "SHUTDOWN"
        s6_done = s5_done and len(running_pumps) == 0 and core_temp <= 60.0 and mode_sd_ok
        if s6_done:
            steps.append((True, f"Pompe spente, Core in SHUTDOWN e freddo ({core_temp:.1f}°C <= 60°C)"))
        elif not s5_done:
            steps.append((False, "Dopo la depressurizzazione (step 5), porta allo 0% tutte le Pompe Primarie/Secondarie, imposta Core su SHUTDOWN e attendi <= 60°C"))
        else:
            p_lbl = ", ".join(f"L{lp['num']} ({lp['prim_pump']:.0f}/{lp['sec_pump']:.0f}%)" for lp in running_pumps)
            parts6 = []
            if p_lbl:
                parts6.append(f"porta allo 0% le pompe: {p_lbl}")
            if not mode_sd_ok:
                parts6.append(f"imposta selettore Core Mode su SHUTDOWN (ora {core_op_mode})")
            if core_temp > 60.0:
                parts6.append(f"attendi Core <= 60°C (ora {core_temp:.1f}°C)")
            steps.append((False, "; ".join(parts6) + " prima di isolare i loop e aprire i portelli combustibile"))

        # 7. Depressurizzazione SG e isolamento totale di TUTTI i loop (SOLO dopo Step 6!)
        open_byp = [lp for lp in installed_loops if lp["bypass"] > 1.0]
        press_sg = [lp for lp in installed_loops if lp["sec_press"] > 2.5]
        open_iso = [
            lp for lp in installed_loops
            if any(lp[k] > 5.0 for k in ("v_core_in", "v_core_out", "v_feed", "v_cond_in", "v_cond_out"))
        ]
        s7_done = s6_done and len(open_byp) == 0 and len(press_sg) == 0 and len(open_iso) == 0
        if s7_done:
            steps.append((True, "Tutti i loop isolati (Bypass 0%, SG depressurizzati < 2.5 bar, valvole loop 0%)"))
        elif not s6_done:
            steps.append(
                (
                    False,
                    "Dopo lo step 6 (Core <= 60°C), chiudi Bypass 0%, depressurizza gli SG (STG Vent < 2.5 bar) e chiudi tutte le valvole di isolamento loop",
                )
            )
        else:
            parts7 = []
            if open_byp:
                parts7.append("chiudi Bypass 0% su " + ", ".join(f"L{lp['num']} ({lp['bypass']:.0f}%)" for lp in open_byp))
            if press_sg:
                parts7.append("apri STG Vent fino a < 2.5 bar su " + ", ".join(f"L{lp['num']} ({lp['sec_press']:.1f}b)" for lp in press_sg))
            if open_iso:
                parts7.append("chiudi valvole isolamento In/Out/Feed/Cond su " + ", ".join(f"L{lp['num']}" for lp in open_iso))
            steps.append((False, "; ".join(parts7)))

        # 8. Arresto ausiliari Condensatore & Vuoto (dopo isolamento loop!)
        aux_vac_off = (not vac_pump_on) and smsi_pct <= 1.0 and omsi_pct <= 1.0
        aux_d1_off = (not cond_pump_on) or cond_pump_spd <= 0.5
        s8_done = s7_done and aux_vac_off and aux_d1_off
        if s8_done:
            steps.append((True, "Ausiliari spenti (Vacuum Pump OFF, SMSI/OMSI 0%, Pump D1 OFF/0%)"))
        elif not s7_done:
            steps.append((False, "Dopo l'isolamento loop (step 7), spegni Vacuum Pump (SMSI/OMSI 0%) e Pump D1 (0% / OFF)"))
        else:
            parts8 = []
            if vac_pump_on:
                parts8.append("SPEGNI Vacuum Pump")
            if smsi_pct > 1.0 or omsi_pct > 1.0:
                parts8.append(f"chiudi SMSI ({smsi_pct:.0f}%) e OMSI ({omsi_pct:.0f}%) allo 0%")
            if not aux_d1_off:
                parts8.append(f"porta Pump D1 a 0% / OFF (ora {cond_pump_spd:.0f}%)")
            steps.append((False, "; ".join(parts8)))

        done_count = sum(1 for ok, _ in steps if ok)
        if done_count == len(steps):
            badge = "IMPIANTO FREDDO, DEPRESSURIZZATO E ISOLATO - PRONTO PER MANUTENZIONE TOTALE"
            badge_style = "bold green"
        else:
            badge = f"SPEGNIMENTO TOTALE IN CORSO ({done_count}/{len(steps)} step)"
            badge_style = "bold yellow"

        pool_note = f"Core Pool {core_pool_vol:.0f} L" + (" (<50%: pronto cambio barre)" if core_pool_vol < 50.0 else " (drena <50% se rimuovi barre usurate)")
        extra_note = (
            f"Stato Core: Usura {core_wear:.1f}%  |  Combustibile medio {fuel_avg:.1f}%  |  {pool_note}  |  "
            f"Portelli aperti: {', '.join(f'Bay {b}' for b in open_hatches) if open_hatches else 'nessuno'}. "
            "Finita la manutenzione, premi ACCENS. CORE per avviare la checklist di riavvio."
        )
        return {
            "mode": "shutdown",
            "title": "MANUTENZIONE TOTALE CORE & IMPIANTO - SPEGNIMENTO IN SICUREZZA",
            "border_style": "yellow",
            "status_badge": badge,
            "badge_style": badge_style,
            "steps": steps,
            "extra_note": extra_note,
        }

    # --- ACCENSIONE SICURA DEL CORE (POST-MANUTENZIONE -> REGIME) ---
    # 1. Portelli combustibile e valvole di sfogo chiusi
    open_vents = []
    if prz_vent_pct > 0.5:
        open_vents.append(f"Pressurizer Vent ({prz_vent_pct:.0f}%)")
    if prz_relief_pct > 0.5:
        open_vents.append(f"Pressurizer Relief ({prz_relief_pct:.0f}%)")
    if prz_spray_pct > 0.5:
        open_vents.append(f"Pressurizer Spray ({prz_spray_pct:.0f}%)")
    if core_vent_pct > 0.5:
        open_vents.append(f"Core Vent ({core_vent_pct:.0f}%)")
    s1_done = len(open_hatches) == 0 and len(open_vents) == 0 and core_op_mode == "NOMINAL"
    if s1_done:
        steps.append((True, "Core in modalità NOMINAL, portelli combustibile (Bay 1-9) e valvole di sfogo chiusi"))
    else:
        issues = []
        if core_op_mode != "NOMINAL":
            issues.append(f"imposta Core Operation Mode su NOMINAL (ora {core_op_mode}, avvio vietato in MAXIMUM)")
        if open_hatches:
            issues.append(f"chiudi portelli combustibile ({', '.join(f'Bay {b}' for b in open_hatches)})")
        if open_vents:
            issues.append(f"chiudi {', '.join(open_vents)}")
        steps.append((False, "Prima di pressurizzare: " + " e ".join(issues)))

    # 2. Livelli circuito primario & Pressurizer
    s2_done = primary_lvl >= 80.0 and 45.0 <= prz_fill <= 72.0 and pwr_batt_kw < 0.5
    if s2_done:
        steps.append((True, f"Livelli Primario OK ({primary_lvl:.1f}%) e Pressurizer OK ({prz_fill:.0f}%)"))
    else:
        parts = []
        if primary_lvl < 80.0:
            parts.append(f"riempi circuito primario >= 80% con Freight Pump Internal (ora {primary_lvl:.1f}%)")
        if prz_fill < 45.0:
            parts.append(f"alza livello Pressurizer verso 55-60% (ora {prz_fill:.0f}%)")
        elif prz_fill > 72.0:
            parts.append(f"abbassa livello Pressurizer verso 55-60% (ora {prz_fill:.0f}%)")
        if pwr_batt_kw >= 0.5:
            parts.append("attiva External Power (ora sei su batterie!)")
        steps.append((False, "Prepara Primario: " + "; ".join(parts)))

    # 3. Condensatore & Vuoto 99.9% / 0.1 bar (OPERATIONAL)
    s3_done = cond_pump_on and cond_vac_pct >= 99.0 and cond_press <= 0.20 and vac_mode == "OPERATIONAL"
    if s3_done:
        steps.append((True, f"Condensatore pronto: Vuoto {cond_vac_pct:.1f}% ({cond_press:.2f} bar, OPERATIONAL)"))
    else:
        steps.append(
            (
                False,
                f"Prepara Condensatore ({cond_vac_pct:.1f}% / {cond_press:.2f} bar, {vac_mode}): "
                "accendi Cooling Pump, porta Vacuum Pump in STARTUP (SMSI aperta) fino a 99.9% / 0.1 bar, poi passa a OPERATIONAL (chiudi SMSI, apri OMSI)",
            )
        )

    # 4. Apertura valvole e circolazione su almeno 1 loop attivo (non in manutenzione)
    ready_loops = [
        lp
        for lp in avail_loops
        if lp["v_core_in"] >= 95.0
        and lp["v_core_out"] >= 95.0
        and lp["v_feed"] >= 95.0
        and lp["v_cond_in"] >= 95.0
        and lp["v_cond_out"] >= 95.0
        and lp["prim_pump"] >= 15.0
        and lp["fill_pct"] >= 38.0
    ]
    s4_done = len(ready_loops) >= 1
    if s4_done:
        r_lbl = ", ".join(f"Loop {lp['num']}" for lp in ready_loops)
        steps.append((True, f"Circolazione attiva e valvole aperte su {r_lbl}"))
    else:
        steps.append(
            (
                False,
                f"Prepara {avail_lbl}: apri al 100% Core In/Out, Feedwater, Condenser In/Out; verifica H2O STG 45-60%; "
                "avvia Pompa Primaria (20-30%) e tieni MSCV a 0%",
            )
        )

    # 5. Pressurizzazione Primario a ~160 bar PRIMA di estrarre le barre
    s5_done = prz_press >= prz_press_op - 10.0
    if s5_done:
        steps.append((True, f"Primario pressurizzato ({prz_press:.1f} bar / target {prz_press_op:.0f} bar)"))
    else:
        htr_cmd = "ACCENDI Riscaldatori Pressurizer" if not prz_heaters else "Riscaldatori ON, attendi salita"
        steps.append(
            (
                False,
                f"Pressurizza a {prz_press_op:.0f} bar PRIMA di estrarre le barre: {htr_cmd} (ora {prz_press:.1f} bar)",
            )
        )

    # 6. Criticità e riscaldamento Core verso temperatura operativa
    s6_done = core_temp >= core_temp_op - 18.0 and prz_press >= 145.0
    if s6_done:
        steps.append((True, f"Core a temperatura operativa ({core_temp:.1f}°C / target {core_temp_op:.0f}°C, Rods {rods_pos:.0f}%)"))
    elif not s5_done:
        steps.append((False, f"Attendi pressione >= {prz_press_op - 10:.0f} bar (step 5) prima di estrarre le barre di controllo"))
    elif core_crit > 1.5:
        steps.append(
            (
                False,
                f"Riscaldamento troppo rapido (crit. {core_crit:+.1f}, {core_temp:.1f}°C): INSERISCI leggermente le barre (alza % Rods, ora {rods_pos:.0f}%)!",
            )
        )
    elif core_crit < 0.05:
        steps.append(
            (
                False,
                f"Estrai gradualmente le barre di controllo (abbassa % Rods, ora {rods_pos:.0f}%, crit. {core_crit:+.1f}) "
                f"per avere criticità positiva dolce (+0.2 / +0.5) verso {core_temp_op:.0f}°C",
            )
        )
    else:
        steps.append(
            (
                False,
                f"Riscaldamento Core in corso ({core_temp:.1f}°C -> {core_temp_op:.0f}°C, crit. {core_crit:+.1f}): "
                "avvicinandoti al target reinserisci leggermente le barre per stabilizzare crit. a 0.0",
            )
        )

    # 7. Avvio e Sincronizzazione almeno 1 Turbina
    s7_done = any_connected
    if s7_done:
        s_lbl = ", ".join(f"Loop {lp['num']} ({lp['gen_kw']/1000:.1f} MW)" for lp in avail_loops if lp["connected"])
        steps.append((True, f"Turbina sincronizzata e connessa: {s_lbl}"))
    else:
        hot_stg = [lp for lp in avail_loops if lp["sec_press"] >= 45.0]
        if hot_stg:
            lp0 = hot_stg[0]
            steps.append(
                (
                    False,
                    f"STG Loop {lp0['num']} pronto ({lp0['sec_press']:.1f} bar): apri MSCV {lp0['num']} lentamente, porta a 3052 -> 3060 RPM, "
                    "regola Field Excitation a 22.0 kV e chiudi Circuit Breaker (con Bypass -> 0%)",
                )
            )
        else:
            steps.append(
                (
                    False,
                    f"Attendi STG >= 45 bar su {avail_lbl}, poi apri gradualmente MSCV per portare la turbina a 3060 RPM / 22 kV e sincronizzare",
                )
            )

    # 8. Passaggio ad autoconsumo e ritorno a modalità NORMALE
    s8_done = any_connected and pwr_external_kw < 0.5
    if s8_done:
        steps.append((True, "Autoconsumo da Turbine attivo (External Power OFF)"))
    else:
        steps.append(
            (
                False,
                "Dopo la sincronizzazione (> 1 MW), SPEGNI External Power e imposta Backup Generators su AUTOMATIC",
            )
        )

    done_count = sum(1 for ok, _ in steps if ok)
    if done_count == len(steps):
        badge = "ACCENSIONE COMPLETATA - PREMI [A] PER TORNARE IN MODALITÀ NORMALE"
        badge_style = "bold green"
    else:
        badge = f"ACCENSIONE CORE IN CORSO ({done_count}/{len(steps)} step)"
        badge_style = "bold cyan"

    return {
        "mode": "startup",
        "title": "ACCENSIONE CORE - PROCEDURA DI AVVIO SICURO A REGIME",
        "border_style": "cyan",
        "status_badge": badge,
        "badge_style": badge_style,
        "steps": steps,
        "extra_note": "Premi [A] per uscire dalla guida di accensione quando l'impianto è a regime.",
    }


def analyze_plant(
    data: dict[str, Any],
    resistors_json: dict[str, Any],
    loops_json: dict[str, Any],
    valves_json: dict[str, Any],
    maintenance_loops: set[int] | None = None,
    core_mode: str = "normal",
    tracker: AdaptiveTracker | None = None,
    model: PlantModel | None = None,
    mpc: Any | None = None,
    max_power_event: bool = False,
    linked_loops: bool = False,
) -> dict[str, Any]:
    maint_set = set(maintenance_loops or ())
    in_core_shutdown = core_mode == "shutdown"
    in_core_startup = core_mode == "startup"
    in_core_procedure = in_core_shutdown or in_core_startup

    sim_speed = get_float(data, "GAME_SIM_SPEED", 1.0) or 0.0
    sim_dt = tracker.tick_sim_dt(sim_speed) if tracker is not None else 0.0
    plant_model = model if model is not None else PlantModel()

    emergencies: list[str] = []
    actions: list[str] = []
    ok_notes: list[str] = []

    # =========================================================================
    # 0. LETTURA TELEMETRIA COMPLETA & AGGIORNAMENTO MODELLO PREDITTIVO
    # =========================================================================
    core_temp = get_float(data, "CORE_TEMP", 0.0) or 0.0
    core_temp_op = get_float(data, "CORE_TEMP_OPERATIVE", 350.0) or 350.0
    core_temp_max = get_float(data, "CORE_TEMP_MAX", 550.0) or 550.0
    core_temp_residual = get_bool(data, "CORE_TEMP_RESIDUAL", False)
    core_press = get_float(data, "CORE_PRESSURE", 0.0) or 0.0
    core_press_op = get_float(data, "CORE_PRESSURE_OPERATIVE", 160.0) or 160.0
    core_press_max = get_float(data, "CORE_PRESSURE_MAX", 320.0) or 320.0
    core_crit = get_float(data, "CORE_STATE_CRITICALITY", 0.0) or 0.0
    core_factor_change = get_float(data, "CORE_FACTOR_CHANGE", 0.0) or 0.0
    core_wear = get_float(data, "CORE_WEAR", 0.0) or 0.0
    core_integrity = get_float(data, "CORE_INTEGRITY", 100.0) or 100.0
    fuel_avg = get_float(data, "CORE_FUEL_AVG_FISSIONABLE", 0.0) or 0.0
    core_op_mode = normalize_core_op_mode(data.get("CORE_OPERATION_MODE"))
    core_pool_vol = get_float(data, "CORE_POOL_COOLANT_TANK_VOLUME", 0.0) or 0.0
    internal_tank_vol = get_float(data, "CORE_PRIMARY_CIRCUIT_COOLING_TANK_VOLUME", 0.0) or 0.0
    internal_tank_pct = (internal_tank_vol / 150000.0) * 100.0
    prim_charging_on = get_bool(data, "FREIGHT_PUMP_INTERNAL_ACTIVE", False)
    cond_charging_on = get_bool(data, "FREIGHT_PUMP_CONDENSER_ACTIVE", False)
    prim_letdown_pct = get_valve_pct(valves_json, "Core_Valve_01")
    prim_drain_pct = get_valve_pct(valves_json, "Valvula_Purgar_Coolant")
    oceano_v = (valves_json.get("vessels") or {}).get("OCEANO", {})
    cooling_tower_temp = float(oceano_v.get("Temperature", 20.0) or 20.0) if isinstance(oceano_v, dict) else 20.0
    t_sat_core = water_saturation_temp(core_press)
    subcooling = t_sat_core - core_temp
    open_hatches = [
        b for b in range(1, 10) if get_bool(data, f"CORE_BAY_{b}_HATCH_OPEN", False)
    ]
    primary_lvl = get_float(data, "COOLANT_CORE_PRIMARY_LOOP_LEVEL", 100.0) or 0.0
    rods_pos = get_float(data, "RODS_POS_ACTUAL")
    if rods_pos is None:
        rods_pos = get_float(data, "ROD_BANK_POS_0_ACTUAL", 100.0) or 100.0
    rods_deformed = get_bool(data, "RODS_DEFORMED", False)

    steam_present = get_bool(data, "CORE_STEAM_PRESENT", False)
    high_steam = get_bool(data, "CORE_HIGH_STEAM_PRESENT", False)
    imminent_fusion = get_bool(data, "CORE_IMMINENT_FUSION", False)

    prz_press = get_float(data, "PRESSURIZER_PRESSURE", core_press) or core_press
    prz_press_op = get_float(data, "PRESSURIZER_PRESSURE_OPERATIVE", core_press_op) or core_press_op
    prz_temp = get_float(data, "PRESSURIZER_TEMPERATURE", 0.0) or 0.0
    prz_temp_op = get_float(data, "PRESSURIZER_TEMPERATURE_OPERATIVE", 350.0) or 350.0
    prz_fill = get_float(data, "PRESSURIZER_FILL_LEVEL", 50.0) or 0.0
    prz_heaters = get_bool(data, "PRESSURIZER_HEATERS_ON", False)
    prz_integrity = get_float(data, "PRESSURIZER_INTEGRITY", 100.0) or 100.0

    prz_vent_pct = get_valve_pct(valves_json, "Valvula_Pressurizer_Vent")
    prz_relief_pct = get_valve_pct(valves_json, "Valvula_Pressurizer_Relief_Vent")
    prz_spray_pct = get_valve_pct(valves_json, "Valvula_Pressurizer_Spray")
    core_vent_pct = get_valve_pct(valves_json, "Valvula_Core_Vent")

    cond_temp_pre = get_float(data, "CONDENSER_TEMPERATURE", 0.0) or 0.0
    ret_tank_vol_pre = get_float(data, "VACUUM_RETENTION_TANK_VOLUME", 0.0) or 0.0
    demand_mw_pre = get_float(data, "POWER_DEMAND_MW", 0.0) or 0.0
    res_derived_pre = get_float(data, "RES_EFFECTIVELY_DERIVED_ENERGY_MW", 0.0) or 0.0

    maint_rep = parse_maintenance_report(str(data.get("MAINTENANCE_REPORT_HTML", "")))

    # Pre-raccolta loop per aggiornare il modello accoppiato PRIMA di calcolare le regolazioni del Core
    total_gen_kw = 0.0
    any_connected = False
    loops_info: list[dict[str, Any]] = []
    for i in range(3):
        loop_num = i + 1
        loop_meta = loops_json.get(f"Loop_{i}", {})
        installed = bool(loop_meta.get("Steam_Generator", False)) or get_bool(
            data, f"STEAM_TURBINE_{i}_INSTALLED", False
        )
        turbine_installed = bool(loop_meta.get("Turbine", False)) or get_bool(
            data, f"STEAM_TURBINE_{i}_INSTALLED", False
        )
        prim_pump = get_float(data, f"COOLANT_CORE_CIRCULATION_PUMP_{i}_SPEED", 0.0) or 0.0
        sec_pump = get_float(data, f"COOLANT_SEC_CIRCULATION_PUMP_{i}_SPEED", 0.0) or 0.0
        prim_rep = maint_rep["prim_pumps"].get(loop_num, {})
        sec_rep = maint_rep["sec_pumps"].get(loop_num, {})
        prim_wear = prim_rep.get("wear")
        prim_integrity = prim_rep.get("integrity")
        sec_wear = sec_rep.get("wear")
        sec_integrity = sec_rep.get("integrity")
        prim_overload = is_lamp_alarm(data.get(f"COOLANT_CORE_CIRCULATION_PUMP_{i}_OVERLOAD_STATUS"))
        prim_dry = is_lamp_alarm(data.get(f"COOLANT_CORE_CIRCULATION_PUMP_{i}_DRY_STATUS"))
        sec_overload = is_lamp_alarm(data.get(f"COOLANT_SEC_CIRCULATION_PUMP_{i}_OVERLOAD_STATUS"))
        sec_dry = is_lamp_alarm(data.get(f"COOLANT_SEC_CIRCULATION_PUMP_{i}_DRY_STATUS"))
        sec_press = get_float(data, f"COOLANT_SEC_{i}_PRESSURE", 0.0) or 0.0
        sec_temp = get_float(data, f"COOLANT_SEC_{i}_TEMPERATURE", 0.0) or 0.0
        sec_liq = get_float(data, f"COOLANT_SEC_{i}_LIQUID_VOLUME", 0.0) or 0.0
        fill_pct = (sec_liq / STG_MAX_VOLUME_L) * 100.0
        mscv = get_float(data, f"MSCV_{i}_OPENING_ACTUAL", 0.0) or 0.0
        bypass = get_float(data, f"STEAM_TURBINE_{i}_BYPASS_ACTUAL", 0.0) or 0.0
        stg_vent = get_bool(data, f"STEAM_GEN_{i}_VENT_SWITCH", False)
        drain_pct = get_valve_pct(valves_json, f"VALVULA_DRAIN_EVA0{loop_num}")
        stg_inlet = get_float(data, f"STEAM_GEN_{i}_INLET", 0.0) or 0.0
        stg_outlet = get_float(data, f"STEAM_GEN_{i}_OUTLET", 0.0) or 0.0
        stg_evap = get_float(data, f"STEAM_GEN_{i}_EVAPORATED", 0.0) or 0.0
        stg_boiling = get_float(data, f"STEAM_GEN_{i}_BOILING_POINT", 0.0) or 0.0
        rpm = get_float(data, f"STEAM_TURBINE_{i}_RPM", 0.0) or 0.0
        torque = get_float(data, f"STEAM_TURBINE_{i}_TORQUE", 0.0) or 0.0
        turb_temp = get_float(data, f"STEAM_TURBINE_{i}_TEMPERATURE", 0.0) or 0.0
        gen_kw = get_float(data, f"GENERATOR_{i}_KW", 0.0) or 0.0
        gen_v = get_float(data, f"GENERATOR_{i}_V", 0.0) or 0.0
        gen_a = get_float(data, f"GENERATOR_{i}_A", 0.0) or 0.0
        gen_hz = get_float(data, f"GENERATOR_{i}_HERTZ", 0.0) or 0.0
        breaker_open = get_bool(data, f"GENERATOR_{i}_BREAKER", True)
        connected = turbine_installed and (not breaker_open) and (rpm > 100 or gen_kw > 0.1 or gen_v > 100)
        v_core_in = get_valve_pct(valves_json, f"VALVULA_ENTRADA_NUCLEO_0{loop_num}")
        v_core_out = get_valve_pct(valves_json, f"VALVULA_SALIDA_NUCLEO_0{loop_num}")
        v_feed = get_valve_pct(valves_json, f"VALVULA_ENTRE_BC_Y_EVA_0{loop_num}")
        v_cond_in = get_valve_pct(valves_json, f"VALVULA_ENTRADA_CONDENSADOR_0{loop_num}")
        v_cond_out = get_valve_pct(valves_json, f"VALVULA_SALIDA_CONDENSADOR_0{loop_num}")
        v_byp_panel = get_valve_pct(valves_json, f"VALVULA_REF_BYPASS_TUR_CS_0{loop_num}")
        v_turb_vent = get_valve_pct(valves_json, f"VALVULA_VENT_TURBINA_0{loop_num}")
        scada_prefix = ("A", "B", "C")[i]
        in_maint = installed and (loop_num in maint_set)
        if connected:
            any_connected = True
        total_gen_kw += gen_kw
        loop_active = installed and (
            prim_pump > 0.5 or sec_pump > 0.5 or sec_temp > 45.0 or sec_press > 2.0 or rpm > 10.0 or connected
        )
        loops_info.append(
            {
                "num": loop_num,
                "scada_prefix": scada_prefix,
                "installed": installed,
                "turbine_installed": turbine_installed,
                "active": loop_active,
                "in_maintenance": in_maint,
                "prim_pump": prim_pump,
                "sec_pump": sec_pump,
                "sec_press": sec_press,
                "sec_temp": sec_temp,
                "boiling_pt": stg_boiling,
                "turb_temp": turb_temp,
                "fill_pct": fill_pct,
                "mscv": mscv,
                "bypass": bypass,
                "stg_vent": stg_vent,
                "drain_pct": drain_pct,
                "v_core_in": v_core_in,
                "v_core_out": v_core_out,
                "v_feed": v_feed,
                "v_cond_in": v_cond_in,
                "v_cond_out": v_cond_out,
                "v_byp_panel": v_byp_panel,
                "v_turb_vent": v_turb_vent,
                "rpm": rpm,
                "torque": torque,
                "gen_kw": gen_kw,
                "gen_v": gen_v,
                "gen_a": gen_a,
                "gen_hz": gen_hz,
                "breaker_open": breaker_open,
                "connected": connected,
                "inlet": stg_inlet,
                "outlet": stg_outlet,
                "evaporated": stg_evap,
                "prim_wear": prim_wear,
                "prim_integrity": prim_integrity,
                "prim_overload": prim_overload,
                "prim_dry": prim_dry,
                "prim_wear_rate": None,
                "prim_eta_h": None,
                "sec_wear": sec_wear,
                "sec_integrity": sec_integrity,
                "sec_overload": sec_overload,
                "sec_dry": sec_dry,
                "sec_wear_rate": None,
                "sec_eta_h": None,
            }
        )

    plant_model.update(
        sim_dt=sim_dt,
        core_temp=core_temp,
        core_crit=core_crit,
        core_factor_change=core_factor_change,
        rods_pos=rods_pos,
        prz_press=prz_press,
        cond_temp=cond_temp_pre,
        ret_tank_vol=ret_tank_vol_pre,
        demand_mw=demand_mw_pre,
        loops_info=loops_info,
    )

    # Accoppiamento carico termico globale: il Core sa già se stiamo per ridurre o aumentare estrazione vapore!
    net_pre_mw = max(0.0, (total_gen_kw / 1000.0) - res_derived_pre)
    comp_pre_pct = (net_pre_mw / demand_mw_pre * 100.0) if demand_mw_pre > 0 else 100.0
    extraction_will_drop = (res_derived_pre > 2.5) or any(
        lp["connected"] and not lp["in_maintenance"] and lp["bypass"] > 5.0 for lp in loops_info
    )
    extraction_will_rise = any_connected and demand_mw_pre > 0 and comp_pre_pct < 90.0

    # =========================================================================
    # 1. CORE & PRESSURIZER (PREDITTIVO & ACCOPPIATO)
    # =========================================================================

    # Emergenze Core
    if imminent_fusion or (core_temp > 0 and core_temp >= core_temp_max - 35):
        emergencies.append(
            f"[CORE] RISCHIO FUSIONE ({core_temp:.1f} °C / max {core_temp_max:.0f} °C)! "
            "Premi subito SCRAM, porta le Pompe Primarie al 100% e inietta refrigerante!"
        )
    if high_steam:
        emergencies.append(
            "[CORE] VAPORE CRITICO NEL PRIMARIO! Avvia SCRAM, alza pressione Pressurizer e inietta refrigerante (Freight Pump Internal)."
        )
    elif steam_present:
        emergencies.append(
            "[CORE] Vapore nel primario: chiudi eventuali valvole di sfogo, ALZA pressione con Pressurizer e inietta refrigerante."
        )
    if rods_deformed:
        emergencies.append("[CORE] BARRE DI CONTROLLO DEFORMATE! Riduci subito temperatura Core e avvia raffreddamento d'emergenza.")
    if core_press >= core_press_max - 40 or core_press > 220.0:
        emergencies.append(
            f"[CORE] SOVRAPRESSIONE PRIMARIO ({core_press:.1f} bar)! Spegni riscaldatori Pressurizer e apri Pressurizer Spray/Vent."
        )
    if primary_lvl < 60.0 and core_temp > 60:
        emergencies.append(
            f"[CORE] Livello circuito primario critico ({primary_lvl:.1f}%)! Attiva Freight Pump Internal per reintegrare."
        )
    if core_temp > 120.0 and not steam_present and not high_steam and not in_core_shutdown:
        if subcooling < 8.0:
            emergencies.append(
                f"[CORE] MARGINE SOTTORAFFREDDAMENTO CRITICO ({subcooling:+.1f}°C: T={core_temp:.1f}°C vs ebollizione {t_sat_core:.0f}°C @ {core_press:.1f} bar)! "
                "Rischio ebollizione/vapore immediato: ALZA pressione Pressurizer o riduci T Core!"
            )
        elif subcooling < 20.0:
            if not prz_heaters:
                actions.append(
                    f"[CORE] Margine sottoraffreddamento ridotto ({subcooling:+.1f}°C vs target >= 25°C; ebollizione {t_sat_core:.0f}°C @ {core_press:.1f} bar): "
                    "ACCENDI Riscaldatori Pressurizer (OFF -> ON)."
                )
            elif prz_vent_pct > 0.5 or prz_spray_pct > 0.5:
                actions.append(
                    f"[CORE] Margine sottoraffreddamento ridotto ({subcooling:+.1f}°C @ {core_press:.1f} bar): "
                    "CHIUDI Pressurizer Spray / Relief per recuperare pressione."
                )
            elif not (primary_lvl >= 98.0 and prz_fill >= 58.0):
                actions.append(
                    f"[CORE] Margine sottoraffreddamento ridotto ({subcooling:+.1f}°C @ {core_press:.1f} bar): "
                    f"reintegra primario con Freight Pump Internal (Prim {primary_lvl:.0f}%, Pzr {prz_fill:.0f}%)."
                )
            else:
                ok_notes.append(
                    f"Subcooling {subcooling:+.1f}°C (Htr ON, Prim {primary_lvl:.0f}%/Pzr {prz_fill:.0f}% — solo calo T Core riduce ΔT sat)"
                )

    # Regolazioni Pressurizer & Core (silenziate durante Spegnimento/Accensione Core perché gestite dalla checklist)
    if core_temp > 60 and not in_core_procedure:
        if prz_press < prz_press_op - 10.0:
            prz_ctrl = (100.0 if prz_heaters else 0.0) - (prz_vent_pct + prz_relief_pct + prz_spray_pct + core_vent_pct)
            _, esc_p, note_p = (
                tracker.observe("prz_press", prz_ctrl, prz_press, desired_dir=1, sim_dt=sim_dt, ctrl_tol=1.0, metric_tol=1.5, eval_window=8.0)
                if tracker
                else (1.0, 0, "")
            )
            open_valves = []
            if prz_vent_pct > 0:
                open_valves.append(fmt_step("Pressurizer Relief", prz_vent_pct, -prz_vent_pct)[0])
            if prz_relief_pct > 0:
                open_valves.append(fmt_step("Relief Tank Vent", prz_relief_pct, -prz_relief_pct)[0])
            if prz_spray_pct > 0:
                open_valves.append(fmt_step("Pressurizer Spray", prz_spray_pct, -prz_spray_pct)[0])
            if core_vent_pct > 0:
                open_valves.append(fmt_step("Core Vent", core_vent_pct, -core_vent_pct)[0])

            bar_gap = prz_press_op - prz_press
            primary_full = (primary_lvl >= 98.0) and (prz_fill >= 58.0)
            esc_extra = (
                " + verifica livello Pressurizer / reintegra con Freight Pump Internal!"
                if (esc_p >= 2 and not primary_full)
                else ""
            )
            suffix = f" {note_p}" if note_p else ""
            if open_valves:
                actions.append(
                    f"[PRESSURIZER] Pressione bassa ({prz_press:.1f} vs {prz_press_op:.0f} bar, -{bar_gap:.1f} bar): "
                    f"CHIUDI {', '.join(open_valves)}"
                    + (" e ACCENDI Riscaldatori Pressurizer" if not prz_heaters else "")
                    + f"{esc_extra}.{suffix}"
                )
            elif not prz_heaters:
                actions.append(
                    f"[PRESSURIZER] Pressione bassa ({prz_press:.1f} vs {prz_press_op:.0f} bar, -{bar_gap:.1f} bar): "
                    f"ACCENDI Riscaldatori Pressurizer (OFF -> ON, potenza 100%){esc_extra}."
                )
            else:
                # Diagnosi mirata del perché la pressione non sale con i riscaldatori già accesi!
                causes = []
                if prz_temp >= prz_temp_op - 2.0:
                    # I riscaldatori sono già a temperatura massima (~350-353°C): da soli NON possono spingere oltre!
                    if not primary_full and (primary_lvl < 96.0 or prz_fill < 56.0):
                        causes.append(
                            f"ACCENDI Freight Pump Internal (Charging Pump) per alzare Livello Primario {primary_lvl:.0f}% -> 98% / Pzr {prz_fill:.0f}% -> 60% "
                            f"(comprime il Pressurizer verso {prz_press_op:.0f} bar!)"
                        )
                    if core_temp < core_temp_op - 12.0:
                        causes.append(
                            f"Core freddo ({core_temp:.0f}°C vs {core_temp_op:.0f}°C): riscaldandolo la pressione risale per espansione termica"
                        )
                    lp3 = loops_info[2] if len(loops_info) >= 3 else None
                    if lp3 is not None and lp3["v_core_out"] < 5.0:
                        causes.append("Valvola C2 (Loop C Hot Leg) chiusa: il Pressurizer è collegato al Loop C")
                    if not causes:
                        if primary_full:
                            if prim_charging_on:
                                causes.append(
                                    f"SPEGNI Freight Pump Internal (ON -> OFF: circuito già pieno {primary_lvl:.0f}%/{prz_fill:.0f}%)"
                                )
                            elif prz_press < 120.0:
                                actions.append(
                                    f"[PRESSURIZER] Pressione critica a circuito pieno ({prz_press:.1f} vs {prz_press_op:.0f} bar, "
                                    f"Prim {primary_lvl:.0f}%, Pzr {prz_fill:.0f}%): verifica integrità/perdite."
                                )
                            else:
                                if tracker:
                                    tracker.clear("prz_press")
                                ok_notes.append(
                                    f"Pressione Pzr {prz_press:.1f} bar (Prim {primary_lvl:.0f}%, Pzr {prz_fill:.0f}%, Htr {prz_temp:.0f}°C ON — Charging OFF OK)"
                                )
                        else:
                            causes.append(
                                f"Riscaldatori già a limite T ({prz_temp:.0f}°C): inietta brevemente con Freight Pump Internal fino a {prz_press_op:.0f} bar"
                            )
                    if causes:
                        actions.append(
                            f"[PRESSURIZER] Pressione bloccata a {prz_press:.1f} bar (-{bar_gap:.1f} bar, Htr già a max {prz_temp:.0f}°C): "
                            + "; ".join(causes)
                            + "."
                        )
                else:
                    actions.append(
                        f"[PRESSURIZER] Pressione bassa ({prz_press:.1f} vs {prz_press_op:.0f} bar, T Pzr {prz_temp:.0f}°C -> {prz_temp_op:.0f}°C, Riscaldatori ON): "
                        f"verifica Heating Power al 100% e attendi riscaldamento"
                        + (
                            f" (o inietta con Freight Pump Internal: Prim {primary_lvl:.0f}%)"
                            if (not primary_full and primary_lvl < 90.0)
                            else ""
                        )
                        + "."
                    )
        elif prz_press > prz_press_op + 18.0:
            prz_ctrl = (100.0 if prz_heaters else 0.0) - (prz_vent_pct + prz_spray_pct)
            scale_p, esc_p, note_p = (
                tracker.observe("prz_press", prz_ctrl, prz_press, desired_dir=-1, sim_dt=sim_dt, ctrl_tol=1.0, metric_tol=1.5, eval_window=8.0)
                if tracker
                else (1.0, 0, "")
            )
            bar_over = prz_press - prz_press_op
            spray_step = clamp(round((bar_over * 0.6) * scale_p), 5.0, 40.0)
            spray_txt, _, _ = fmt_step("Pressurizer Spray", prz_spray_pct, spray_step)
            suffix = f" {note_p}" if note_p else ""
            if prz_heaters:
                actions.append(
                    f"[PRESSURIZER] Pressione alta ({prz_press:.1f} vs {prz_press_op:.0f} bar, +{bar_over:.1f} bar): "
                    f"SPEGNI Riscaldatori Pressurizer (ON -> OFF)"
                    + (f" e apri {spray_txt}" if esc_p >= 1 else "")
                    + f".{suffix}"
                )
            else:
                vent_extra = " + apri brevemente Pressurizer Vent (0% -> 15%)" if esc_p >= 2 else ""
                actions.append(
                    f"[PRESSURIZER] Pressione alta ({prz_press:.1f} vs {prz_press_op:.0f} bar, +{bar_over:.1f} bar): "
                    f"apri {spray_txt}{vent_extra} verso {prz_press_op:.0f} bar.{suffix}"
                )
        else:
            if tracker:
                tracker.clear("prz_press")
            ok_notes.append(f"Pressione Core/Prz {prz_press:.1f} bar")

        if prz_fill < 40.0:
            actions.append(
                f"[PRESSURIZER] Livello basso ({prz_fill:.0f}% -> target 58%, +{58.0 - prz_fill:.0f}%): "
                "attiva Freight Pump Internal fino a ~58%."
            )
        elif prz_fill > 78.0:
            actions.append(
                f"[PRESSURIZER] Livello alto ({prz_fill:.0f}% -> target 60%, -{prz_fill - 60.0:.0f}%): "
                "drena brevemente il primario per evitare picchi di pressione."
            )

        # Temperatura Core predittiva & non lineare (passi dolci ±1% / ±2% max, frenata anti-overshoot, accoppiamento carico)
        rod_rec = plant_model.recommend_rods(
            core_temp=core_temp,
            core_temp_op=core_temp_op,
            core_crit=core_crit,
            core_factor_change=core_factor_change,
            rods_pos=rods_pos,
            extraction_will_drop=extraction_will_drop,
            extraction_will_rise=extraction_will_rise,
            adapt_scale=1.0,
        )
        proj_t45 = rod_rec["proj_45s"]
        eq_hint = f", eq ~{rod_rec['rods_eq']:.1f}%" if rod_rec["rods_eq"] is not None else ""

        if rod_rec["kind"] == "hold":
            if tracker:
                tracker.clear("core_temp")
            ok_notes.append(f"Core {core_temp:.1f}°C (prev. +45s: {proj_t45:.0f}°C{eq_hint})")
        elif rod_rec["kind"] == "coupled_hold":
            if tracker:
                tracker.clear("core_temp")
            ok_notes.append(f"Core {core_temp:.1f}°C: NON estrarre barre (salirà riducendo Bypass/surplus)")
        elif rod_rec["kind"] == "brake":
            rods_txt, _, eff_d = fmt_step("Rods", rods_pos, rod_rec["delta"], "%", 0.0, 100.0)
            verb = "INSERISCI" if eff_d > 0 else "ESTRAI"
            if abs(eff_d) >= 0.5:
                actions.append(
                    f"[PREVISIONE CORE] Rischio overshoot ({core_temp:.1f}°C -> prev. {proj_t45:.0f}°C tra 45s vs {core_temp_op:.0f}°C, crit. {core_crit:+.1f}): "
                    f"frena dolcemente: {verb} {rods_txt}{eq_hint}."
                )
        else:
            desired_dir = 1 if proj_t45 < core_temp_op else -1
            scale_c, esc_c, note_c = (
                tracker.observe("core_temp", rods_pos, core_temp, desired_dir=desired_dir, sim_dt=sim_dt, ctrl_tol=0.8, metric_tol=1.2, eval_window=10.0)
                if tracker
                else (1.0, 0, "")
            )
            rod_rec_adj = plant_model.recommend_rods(
                core_temp=core_temp,
                core_temp_op=core_temp_op,
                core_crit=core_crit,
                core_factor_change=core_factor_change,
                rods_pos=rods_pos,
                extraction_will_drop=extraction_will_drop,
                extraction_will_rise=extraction_will_rise,
                adapt_scale=scale_c,
            )
            step_r = rod_rec_adj["delta"]
            if tracker is not None and abs(step_r) >= 0.5:
                step_r, r_lstate = tracker.latch_step("core_rods", rods_pos, step_r, 0.0, 100.0, hold_s=20.0, settle_s=18.0, tol=0.6)
                if r_lstate.startswith("SETTLING:"):
                    ok_notes.append(f"Core {core_temp:.1f}°C: assestamento Rods ({r_lstate.split(':')[1]}s)")
                    step_r = 0.0
            else:
                r_lstate = "ACTIVE"
            if r_lstate.startswith("SETTLING:"):
                pass
            else:
                rods_txt, _, eff_d = fmt_step("Rods", rods_pos, step_r, "%", 0.0, 100.0)
                suffix = f" {note_c}" if note_c else ""
                if desired_dir == -1:
                    if abs(eff_d) < 0.5:
                        actions.append(
                            f"[CORE] Caldo ({core_temp:.1f}°C -> prev. {proj_t45:.0f}°C vs {core_temp_op:.0f}°C, crit. {core_crit:+.1f}): "
                            f"Rods già al 100% -> ALZA Pompe Primarie attive (+{round(clamp(6.0 * scale_c, 5.0, 15.0))}% verso 100%) e reintegra refrigerante!{suffix}"
                        )
                    else:
                        sec_lever = f" + ALZA Pompe Primarie attive (+{round(clamp(4.0 * scale_c, 3.0, 8.0))}%)" if esc_c >= 2 else ""
                        actions.append(
                            f"[CORE] Caldo ({core_temp:.1f}°C -> prev. {proj_t45:.0f}°C vs {core_temp_op:.0f}°C, crit. {core_crit:+.1f}{eq_hint}): "
                            f"INSERISCI {rods_txt}{sec_lever} (poi attendi 14s).{suffix}"
                        )
                else:
                    if abs(eff_d) < 0.5:
                        actions.append(
                            f"[CORE] Freddo ({core_temp:.1f}°C -> prev. {proj_t45:.0f}°C vs {core_temp_op:.0f}°C, crit. {core_crit:+.1f}): "
                            f"Rods già allo 0% -> RIDUCI Pompe Primarie attive (-4%).{suffix}"
                        )
                    else:
                        verb_r = "INSERISCI" if eff_d > 0 else "ESTRAI"
                        sec_lever = f" + RIDUCI Pompe Primarie attive (-{round(clamp(3.0 * scale_c, 2.0, 6.0))}%)" if (esc_c >= 2 and eff_d < 0) else ""
                        actions.append(
                            f"[CORE] {'Frena risalita' if eff_d > 0 else 'Freddo'} ({core_temp:.1f}°C -> prev. {proj_t45:.0f}°C vs {core_temp_op:.0f}°C, crit. {core_crit:+.1f}{eq_hint}): "
                            f"{verb_r} {rods_txt}{sec_lever} (passo dolce, poi attendi 18s).{suffix}"
                        )

        if 60.0 <= primary_lvl < 75.0:
            actions.append(
                f"[CORE] Livello circuito primario in calo ({primary_lvl:.1f}% -> target 85%): attiva Freight Pump Internal."
            )

    # =========================================================================
    # 2. CONDENSATORE, VUOTO & VALVOLE OMSI / SMSI
    # =========================================================================
    cond_vac_raw = get_float(data, "CONDENSER_VACUUM", 0.0) or 0.0
    cond_vac_pct = cond_vac_raw * 100.0 if cond_vac_raw <= 1.0 else cond_vac_raw
    cond_press = get_float(data, "CONDENSER_PRESSURE", 0.0) or 0.0
    cond_temp = get_float(data, "CONDENSER_TEMPERATURE", 0.0) or 0.0
    cond_vol = get_float(data, "CONDENSER_VOLUME", 0.0) or 0.0
    cond_vol_pct = (cond_vol / CONDENSER_MAX_VOLUME_L) * 100.0
    cond_flow_in = get_float(data, "CONDENSER_CONDENSATE_FLOW_RATE", 0.0) or 0.0
    cond_flow_out = get_float(data, "CONDENSER_EXTRACTION_FLOW_RATE", 0.0) or 0.0
    cond_pump_spd = get_float(data, "CONDENSER_CIRCULATION_PUMP_SPEED", 0.0) or 0.0
    cond_pump_on = get_bool(data, "CONDENSER_CIRCULATION_PUMP_ACTIVE", False)
    cond_pump_overload = get_bool(data, "CONDENSER_CIRCULATION_PUMP_OVERLOAD_STATUS", False)

    vac_pump_on = get_bool(data, "CONDENSER_VACUUM_PUMP_ACTIVE", False)
    vac_mode = normalize_mode(get_str(data, "CONDENSER_VACUUM_PUMP_MODE", ""))
    vac_relief = get_float(data, "CONDENSER_VACUUM_RELIEF_VALVE_OPENING", 0.0) or 0.0

    smsi_pct = get_float(data, "STEAM_EJECTOR_STARTUP_MOTIVE_VALVE_ACTUAL", 0.0) or 0.0
    omsi_pct = get_float(data, "STEAM_EJECTOR_OPERATIONAL_MOTIVE_VALVE_ACTUAL", 0.0) or 0.0
    ejector_motive = get_float(data, "STEAM_EJECTOR_MOTIVE", 0.0) or 0.0
    ret_valve_pct = get_float(data, "STEAM_EJECTOR_CONDENSER_RETURN_VALVE_ACTUAL", 0.0) or 0.0
    ret_vent_pct = get_valve_pct(valves_json, "VALVULA_VENTEO_TANQUE_RETENCION")
    vac_inlet_pct = get_valve_pct(valves_json, "VALVULA_ENTRADA_BOMBA_VACIO")
    cond_vac_valve_pct = get_valve_pct(valves_json, "VALVULA_VACIO_CONDENSADOR")
    cond_drain_pct = get_valve_pct(valves_json, "VALVULA_PURGA_C2_01")

    ret_tank_vol = get_float(data, "VACUUM_RETENTION_TANK_VOLUME", 0.0) or 0.0
    ret_tank_pct = (ret_tank_vol / RETENTION_TANK_MAX_L) * 100.0

    if cond_pump_overload:
        emergencies.append("[CONDENSATORE] SOVRACCARICO Condenser Cooling Pump! Riduci subito velocità pompa.")
    if ret_tank_pct >= 92.0:
        crv_note = (
            "SPEGNI prima Vacuum Pump (o usa Retention Tank Vent), poi apri Condenser Return Valve"
            if vac_pump_on
            else "Apri subito Condenser Return Valve (o Retention Tank Vent)"
        )
        emergencies.append(
            f"[CONDENSATORE] Retention Tank quasi pieno ({ret_tank_vol:.0f} L / {ret_tank_pct:.0f}%)! "
            f"{crv_note} per evitare perdita vuoto!"
        )

    # Interblocco Manuale Nucleares (p. 31): CRV deve stare CHIUSA (0%) mentre Vacuum Pump è accesa!
    if vac_pump_on and ret_valve_pct > 1.0:
        crv_txt, _, _ = fmt_step("Condensate Return Valve", ret_valve_pct, -ret_valve_pct)
        actions.append(
            f"[CONDENSATORE] INTERBLOCCO VUOTO: CHIUDI {crv_txt} mentre la Vacuum Pump è ACCESA "
            "(altrimenti aspira acqua di ritorno nella pompa del vuoto)!"
        )

    cold_sd = in_core_shutdown and core_temp <= 65.0
    if (not cold_sd) and vac_relief > 0.5:
        actions.append(
            f"[CONDENSATORE] Vacuum Relief Valve aperta ({vac_relief:.0f}%): CHIUDILA per mantenere il vuoto."
        )

    if not cold_sd:
        if cond_vac_pct < 99.0 or cond_press > 0.25:
            if not vac_pump_on:
                actions.append(
                    f"[CONDENSATORE] Vuoto basso ({cond_vac_pct:.1f}% / {cond_press:.2f} bar): "
                    "ACCENDI Vacuum Pump in modalità STARTUP (apri SMSI, chiudi OMSI) fino a 99.9% e 0.1 bar."
                )
            elif vac_mode != "STARTUP":
                actions.append(
                    f"[CONDENSATORE] Vuoto basso ({cond_vac_pct:.1f}% / {cond_press:.2f} bar, pompa in {vac_mode}): "
                    "passa Vacuum Pump a STARTUP (apri SMSI, chiudi OMSI) finché non torna a 99.9% / 0.1 bar."
                )
            else:
                actions.append(
                    f"[CONDENSATORE] Vuoto in creazione ({cond_vac_pct:.1f}% / {cond_press:.2f} bar, STARTUP): "
                    "attendi 99.9% e 0.1 bar, poi passa a OPERATIONAL."
                )
        else:
            if vac_mode == "STARTUP" or smsi_pct > 1.0:
                actions.append(
                    f"[CONDENSATORE] Vuoto raggiunto ({cond_vac_pct:.1f}% / {cond_press:.2f} bar): "
                    f"passa Vacuum Pump da STARTUP a OPERATIONAL (chiudi SMSI {smsi_pct:.0f}%, apri OMSI {omsi_pct:.0f}%)."
                )
            else:
                ok_notes.append(f"Vuoto {cond_vac_pct:.1f}% ({vac_mode})")

    if (not cold_sd and (cond_temp > 45.0 or (cond_press > 0.20 and cond_temp > 35.0))) or (cold_sd and cond_temp > 55.0):
        scale_cd, esc_cd, note_cd = (
            tracker.observe("cond_temp", cond_pump_spd, cond_temp, desired_dir=-1, sim_dt=sim_dt, ctrl_tol=1.5, metric_tol=1.0, eval_window=8.0)
            if tracker
            else (1.0, 0, "")
        )
        suffix = f" {note_cd}" if note_cd else ""
        if not cond_pump_on:
            actions.append(f"[CONDENSATORE] Caldo ({cond_temp:.1f}°C): ACCENDI Condenser Cooling Pump (0% -> 25%).{suffix}")
        elif cond_pump_spd < 99.0:
            proj_cd30 = plant_model.predict("cond_temp", cond_temp, 30.0, 15.0)
            delta_cp = clamp(round(8.0 * math.tanh((max(cond_temp, proj_cd30) - 32.0) / 14.0) * min(1.5, scale_cd)), 2.0, 10.0)
            cp_txt, _, _ = fmt_step("Condenser Cooling Pump", cond_pump_spd, delta_cp)
            esc_extra = " + riduci carico vapore/Bypass verso il condensatore!" if esc_cd >= 2 else ""
            actions.append(
                f"[CONDENSATORE] Temperatura alta ({cond_temp:.1f} -> prev. {proj_cd30:.0f}°C, {cond_press:.2f} bar): AUMENTA {cp_txt}{esc_extra}.{suffix}"
            )
        else:
            actions.append(
                f"[CONDENSATORE] Caldo ({cond_temp:.1f}°C) con Cooling Pump già al 100%: riduci Bypass o potenza vapore.{suffix}"
            )
    elif (not cold_sd) and 0.0 < cond_temp < 18.0 and cond_pump_spd > 15.0:
        if tracker:
            tracker.clear("cond_temp")
        delta_cp = -clamp(round((24.0 - cond_temp) * 0.9), 2.0, max(2.0, cond_pump_spd - 8.0))
        cp_txt, _, _ = fmt_step("Condenser Cooling Pump", cond_pump_spd, delta_cp, "%", 5.0, 100.0)
        actions.append(f"[CONDENSATORE] Molto freddo ({cond_temp:.1f}°C): RIDUCI {cp_txt}.")
    else:
        if tracker:
            tracker.clear("cond_temp")
        ok_notes.append(f"Condensatore {cond_temp:.1f}°C")

    if 78.0 <= ret_tank_pct < 92.0:
        if ret_valve_pct < 5.0:
            if vac_pump_on:
                actions.append(
                    f"[CONDENSATORE] Retention Tank alto ({ret_tank_vol:.0f} L / {ret_tank_pct:.0f}%): "
                    "usa Retention Tank Vent oppure spegni brevemente Vacuum Pump prima di aprire Condenser Return Valve."
                )
            else:
                actions.append(
                    f"[CONDENSATORE] Retention Tank alto ({ret_tank_vol:.0f} L / {ret_tank_pct:.0f}%): "
                    "apri Condenser Return Valve per scaricare verso il condensatore."
                )
        else:
            actions.append(
                f"[CONDENSATORE] Retention Tank alto ({ret_tank_vol:.0f} L / {ret_tank_pct:.0f}%, Return Valve {ret_valve_pct:.0f}%): "
                "monitora lo svuotamento."
            )
    elif ret_tank_pct < 15.0 and vac_pump_on and cond_vac_pct >= 98.0:
        actions.append(
            f"[CONDENSATORE] Retention Tank basso ({ret_tank_vol:.0f} L / {ret_tank_pct:.0f}% < 15%): "
            f"verifica che Return Valve sia 0% (ora {ret_valve_pct:.0f}%) e regola OMSI ({omsi_pct:.0f}% -> ~15-30%)."
        )

    if (not cold_sd) and cond_vol_pct < 15.0 and core_temp > 60:
        actions.append(
            f"[CONDENSATORE] Livello acqua condensatore basso ({cond_vol:.0f} L / {cond_vol_pct:.0f}%): reintegra con Freight Pump Condenser."
        )
    elif (not cold_sd) and cond_vol_pct < 28.0 and cond_flow_out > cond_flow_in + 5.0 and core_temp > 60:
        actions.append(
            f"[CONDENSATORE] Condensatore in svuotamento ({cond_vol_pct:.0f}%, Estr. {cond_flow_out:.0f} > Cond. {cond_flow_in:.0f} L/s): "
            "verifica bilanciamento pompe secondarie o reintegra con Freight Pump Condenser."
        )
    elif (not cold_sd) and cond_vol_pct > 85.0:
        actions.append(
            f"[CONDENSATORE] Livello acqua condensatore alto ({cond_vol:.0f} L / {cond_vol_pct:.0f}%): controlla valvole di ritorno/drenaggio."
        )

    # =========================================================================
    # 3 & 4. ANALISI LOOP SECONDARI, STG, TURBINE & SINCRONIZZAZIONE (PREDITTIVA)
    # =========================================================================
    p1_lever_dirs: dict[tuple[str, int], int] = {}
    for lp in loops_info:
        loop_num = lp["num"]
        prim_pump = lp["prim_pump"]
        sec_pump = lp["sec_pump"]
        sec_press = lp["sec_press"]
        sec_temp = lp["sec_temp"]
        fill_pct = lp["fill_pct"]
        mscv = lp["mscv"]
        bypass = lp["bypass"]
        stg_vent = lp["stg_vent"]
        drain_pct = lp["drain_pct"]
        stg_inlet = lp["inlet"]
        stg_outlet = lp["outlet"]
        rpm = lp["rpm"]
        torque = lp["torque"]
        gen_kw = lp["gen_kw"]
        gen_v = lp["gen_v"]
        gen_hz = lp["gen_hz"]
        connected = lp["connected"]
        v_feed = lp["v_feed"]
        v_cond_out = lp["v_cond_out"]

        if lp["in_maintenance"]:
            if torque > 100.0:
                emergencies.append(
                    f"[TURBINA {loop_num} - MANUT.] SOVRACCARICO COPPIA ({torque:.0f}%)! "
                    f"Chiudi subito MSCV {loop_num} a 0% e apri Bypass {loop_num} al 100%!"
                )
            if sec_press > 105.0:
                emergencies.append(
                    f"[LOOP {loop_num} - MANUT.] SOVRAPRESSIONE STG ({sec_press:.1f} bar)! "
                    f"Apri Bypass {loop_num} / STG Vent e porta Pompa Primaria {loop_num} a 0%!"
                )
            continue

        if not lp["active"]:
            continue

        # Sovraccarico coppia turbina (Manuale Nucleares: allarme sovraccarico a 110%)
        if torque > 105.0:
            byp_txt, _, _ = fmt_step(f"Bypass {loop_num}", bypass, clamp(round(torque - 90.0), 8.0, 30.0))
            mscv_txt, _, _ = fmt_step(f"MSCV {loop_num}", mscv, -clamp(round((torque - 96.0) * 0.45), 2.0, 8.0))
            emergencies.append(
                f"[TURBINA {loop_num}] SOVRACCARICO COPPIA ({torque:.0f}% / limite 110%)! Apri subito {byp_txt} o riduci {mscv_txt}!"
            )
        elif torque > 95.0 and not in_core_shutdown:
            mscv_txt, _, _ = fmt_step(f"MSCV {loop_num}", mscv, -clamp(round((torque - 90.0) * 0.35), 1.0, 3.0))
            actions.append(
                f"[TURBINA {loop_num}] Coppia elevata ({torque:.0f}% vs 110% max): riduci {mscv_txt} (o apri Bypass {loop_num} +4%)."
            )

        # Pressione STG (predittiva +30s e passi non lineari dolci)
        pkey = f"stg_press_{loop_num}"
        proj_p30 = plant_model.predict(pkey, sec_press, 30.0, 18.0)
        if sec_press > 105.0:
            p_txt, _, _ = fmt_step(f"Pompa Prim {loop_num}", prim_pump, -clamp(round(12.0 * math.tanh((sec_press - 85.0) / 20.0)), 6.0, 15.0))
            emergencies.append(
                f"[LOOP {loop_num}] SOVRAPRESSIONE STG ({sec_press:.1f} bar)! Apri Bypass {loop_num} -> 100% / STG Vent e riduci {p_txt}!"
            )
        elif (not in_core_shutdown) and (sec_press > 82.0 or (proj_p30 > 85.0 and sec_press > 76.0)):
            p1_lever_dirs[("prim", loop_num)] = -1
            scale_sp, esc_sp, note_sp = (
                tracker.observe(pkey, prim_pump - bypass, sec_press, desired_dir=-1, sim_dt=sim_dt, ctrl_tol=1.2, metric_tol=1.2, eval_window=9.0)
                if tracker
                else (1.0, 0, "")
            )
            d_prim = -clamp(round(6.0 * math.tanh((max(sec_press, proj_p30) - 74.0) / 14.0) * min(1.5, scale_sp)), 2.0, 8.0)
            if tracker is not None:
                d_prim, p_lstate = tracker.latch_step(f"stg_prim_{loop_num}", prim_pump, d_prim, 5.0, 100.0, hold_s=20.0, settle_s=16.0, tol=1.2)
            else:
                p_lstate = "ACTIVE"
            if p_lstate.startswith("SETTLING:"):
                ok_notes.append(f"Loop {loop_num} Pressione STG: assestamento Pompa Prim ({p_lstate.split(':')[1]}s)")
            else:
                p_txt, _, _ = fmt_step(f"Pompa Prim {loop_num}", prim_pump, d_prim)
                b_txt, _, _ = fmt_step(f"Bypass {loop_num}", bypass, clamp(round(5.0 * min(1.5, scale_sp)), 4.0, 10.0))
                suffix = f" {note_sp}" if note_sp else ""
                if esc_sp >= 2:
                    actions.append(
                        f"[LOOP {loop_num}] Pressione STG alta ({sec_press:.1f} -> prev. {proj_p30:.0f} bar): riduci {p_txt} E apri {b_txt}!{suffix}"
                    )
                else:
                    actions.append(
                        f"[LOOP {loop_num}] Pressione STG alta ({sec_press:.1f} -> prev. {proj_p30:.0f} bar vs 74 bar): riduci {p_txt} (o apri {b_txt}).{suffix}"
                    )
        elif sec_press < 45.0 and sec_temp > 120.0 and prim_pump > 0 and bypass < 90.0 and not in_core_procedure:
            p1_lever_dirs[("prim", loop_num)] = 1
            scale_sp, esc_sp, note_sp = (
                tracker.observe(pkey, prim_pump - bypass, sec_press, desired_dir=1, sim_dt=sim_dt, ctrl_tol=1.2, metric_tol=1.2, eval_window=9.0)
                if tracker
                else (1.0, 0, "")
            )
            d_prim = clamp(round(6.0 * math.tanh((65.0 - sec_press) / 18.0) * min(1.5, scale_sp)), 2.0, 8.0)
            p_txt, _, _ = fmt_step(f"Pompa Prim {loop_num}", prim_pump, d_prim)
            b_extra = f" + chiudi {fmt_step(f'Bypass {loop_num}', bypass, -min(bypass, 6.0))[0]}" if (bypass > 1.0 and esc_sp >= 1) else ""
            suffix = f" {note_sp}" if note_sp else ""
            actions.append(
                f"[LOOP {loop_num}] Pressione STG bassa ({sec_press:.1f} bar vs 68 bar): aumenta {p_txt}{b_extra}.{suffix}"
            )
        elif tracker:
            tracker.clear(pkey)

        if stg_vent and sec_press < 90.0 and not in_core_shutdown:
            actions.append(f"[LOOP {loop_num}] STG Vent Switch APERTO ({sec_press:.1f} bar): CHIUDILO (ON -> OFF).")

        # Livello acqua STG (zona VERDE in-game: 240-360 x100 = 40%-60%, centro ideale 50% = 30.000 L)
        lkey = f"stg_lvl_{loop_num}"
        stg_evap = lp.get("evaporated", 0.0)
        eff_out = max(stg_outlet, stg_evap) if stg_evap > 0.5 else stg_outlet
        eq_sec_pump, proj_fill_60 = plant_model.balanced_sec_pump(
            loop_num, sec_pump, fill_pct, stg_inlet, eff_out
        )
        if fill_pct < 25.0 and (not in_core_shutdown or core_temp > 95.0):
            d_sec = clamp(round(max(8.0, (eq_sec_pump - sec_pump) * 1.15)), 8.0, 20.0)
            s_txt, _, _ = fmt_step(f"Pompa Sec {loop_num}", sec_pump, d_sec)
            emergencies.append(
                f"[LOOP {loop_num}] LIVELLO ACQUA STG CRITICO ({fill_pct:.0f}% -> target 50% / 300x100)! Aumenta subito {s_txt}!"
            )
        elif (not in_core_shutdown) and (fill_pct < 40.0 or (proj_fill_60 < 38.0 and fill_pct < 48.0 and eff_out > stg_inlet + 1.0)):
            p1_lever_dirs[("sec", loop_num)] = 1
            scale_sl, esc_sl, note_sl = (
                tracker.observe(lkey, sec_pump, fill_pct, desired_dir=1, sim_dt=sim_dt, ctrl_tol=1.2, metric_tol=0.8, eval_window=9.0)
                if tracker
                else (1.0, 0, "")
            )
            raw_d = max(2.0, (eq_sec_pump - sec_pump) * 0.85 * min(1.5, scale_sl))
            d_sec = clamp(round(raw_d), 2.0, 10.0)
            s_txt, _, _ = fmt_step(f"Pompa Sec {loop_num}", sec_pump, d_sec)
            esc_extra = f" + verifica Feedwater/Condensatore {loop_num} ({v_feed:.0f}%/{v_cond_out:.0f}%)!" if esc_sl >= 2 else ""
            suffix = f" {note_sl}" if note_sl else ""
            tag = "Livello H2O STG basso" if fill_pct < 40.0 else "Previsione H2O STG in calo"
            actions.append(
                f"[LOOP {loop_num}] {tag} ({fill_pct:.0f}% -> target verde 50%, prev. {proj_fill_60:.0f}% tra 60s): "
                f"AUMENTA {s_txt}{esc_extra}.{suffix}"
            )
        elif (not in_core_shutdown) and (fill_pct > 68.0 or (proj_fill_60 > 72.0 and fill_pct > 60.0 and stg_inlet > eff_out + 0.8)):
            p1_lever_dirs[("sec", loop_num)] = -1
            scale_sl, esc_sl, note_sl = (
                tracker.observe(lkey, sec_pump - drain_pct, fill_pct, desired_dir=-1, sim_dt=sim_dt, ctrl_tol=1.2, metric_tol=0.8, eval_window=9.0)
                if tracker
                else (1.0, 0, "")
            )
            suffix = f" {note_sl}" if note_sl else ""
            tag = "Livello H2O STG alto (fuori zona verde 40-60%)" if fill_pct > 68.0 else "Previsione H2O STG in salita"
            if sec_pump > 0.5:
                # Per farlo scendere serve WATER IN < EVAP/OUT
                target_drain_pump = max(0.0, eq_sec_pump - 2.0)
                raw_d = -max(2.0, (sec_pump - target_drain_pump) * 0.85 * min(1.5, scale_sl))
                d_sec = -clamp(round(-raw_d), 1.0, min(10.0, sec_pump))
                if tracker is not None:
                    d_sec, s_lstate = tracker.latch_step(f"stg_sec_{loop_num}", sec_pump, d_sec, 0.0, 100.0, hold_s=20.0, settle_s=16.0, tol=1.0)
                else:
                    s_lstate = "ACTIVE"
                if s_lstate.startswith("SETTLING:"):
                    ok_notes.append(f"Loop {loop_num} H2O STG: assestamento Pompa Sec ({s_lstate.split(':')[1]}s)")
                else:
                    s_txt, _, _ = fmt_step(f"Pompa Sec {loop_num}", sec_pump, d_sec)
                    esc_extra = f" + apri Evaporator Drain {loop_num} (0% -> 15%)" if esc_sl >= 2 else ""
                    actions.append(
                        f"[LOOP {loop_num}] {tag} ({fill_pct:.0f}% -> target verde 50%, IN {stg_inlet:.1f} / EVAP {stg_evap:.1f} / OUT {stg_outlet:.1f}): "
                        f"RIDUCI {s_txt}{esc_extra}.{suffix}"
                    )
            elif drain_pct < 1.0:
                actions.append(
                    f"[LOOP {loop_num}] {tag} ({fill_pct:.0f}%) con pompa già allo 0%: "
                    f"lascia evaporare o apri Evaporator Drain {loop_num} (0% -> 15%).{suffix}"
                )
            else:
                actions.append(
                    f"[LOOP {loop_num}] {tag} ({fill_pct:.0f}%): Drain {loop_num} già aperta ({drain_pct:.0f}%), attendi calo.{suffix}"
                )
        else:
            if tracker:
                tracker.clear(lkey)
            # Bilanciamento diretto portata SG (WATER IN ≈ EVAPORATION ≈ STEAM OUT) con isteresi anti-sfarfallio
            if (eff_out > 0.5 or stg_inlet > 1.5) and not in_core_shutdown:
                flow_tol = max(1.4, eff_out * 0.28)
                flow_diff = stg_inlet - eff_out
                if abs(flow_diff) > flow_tol:
                    flow_k = float(plant_model.params["loop_sec_flow_per_pct"].get(str(loop_num), 0.60))
                    lvl_bias = clamp(1.0 + (50.0 - fill_pct) * 0.012, 0.72, 1.28)
                    tgt_flow = max(0.0, eff_out * lvl_bias)
                    tgt_sec = clamp(round(tgt_flow / max(0.15, flow_k)), 0.0, 100.0)
                    d_bal = clamp(tgt_sec - sec_pump, -10.0, 10.0)
                    if abs(d_bal) >= 1.5:
                        if tracker is not None:
                            d_bal, b_lstate = tracker.latch_step(f"stg_sec_{loop_num}", sec_pump, d_bal, 0.0, 100.0, hold_s=20.0, settle_s=16.0, tol=1.0)
                        else:
                            b_lstate = "ACTIVE"
                        if b_lstate.startswith("SETTLING:"):
                            ok_notes.append(f"Loop {loop_num} Bilancio SG: assestamento ({b_lstate.split(':')[1]}s)")
                        elif abs(d_bal) >= 1.0:
                            p1_lever_dirs[("sec", loop_num)] = 1 if d_bal > 0 else -1
                            s_txt, _, _ = fmt_step(f"Pompa Sec {loop_num}", sec_pump, d_bal)
                            verb = "RIDUCI" if d_bal < 0 else "AUMENTA"
                            actions.append(
                                f"[LOOP {loop_num}] Bilancio SG (IN {stg_inlet:.1f} | EVAP {stg_evap:.1f} | OUT {stg_outlet:.1f}, H2O {fill_pct:.0f}%): "
                                f"{verb} {s_txt} per pareggiare WATER IN ≈ EVAP/OUT."
                            )

        # Guida passo-passo Sincronizzazione Turbina (con delta esatti RPM e kV)
        if rpm > 100.0 and not connected and not in_core_shutdown:
            if rpm < 3052.0:
                actions.append(
                    f"[TURBINA {loop_num}] In accelerazione ({rpm:.0f} -> 3052 RPM, +{3052.0 - rpm:.0f} RPM, MSCV {mscv:.0f}%): "
                    "attendi 3052 RPM prima di usare il sincronoscopio."
                )
            elif rpm < 3059.0:
                actions.append(
                    f"[TURBINA {loop_num}] Quasi a regime ({rpm:.1f} -> 3060.0 RPM, +{3060.0 - rpm:.1f} RPM): "
                    "premi 'RPM Raise' verso 3060 RPM (50.0 Hz, LED fermo a ore 12)."
                )
            elif rpm > 3061.0:
                actions.append(
                    f"[TURBINA {loop_num}] Velocità alta ({rpm:.1f} -> 3060.0 RPM, -{rpm - 3060.0:.1f} RPM): "
                    "premi 'RPM Lower' verso 3060 RPM (50.0 Hz, LED fermo a ore 12)."
                )
            else:
                gen_kv = gen_v / 1000.0
                if gen_v < 21500.0:
                    kv_txt, _, _ = fmt_step("Field Excitation", gen_kv, 22.0 - gen_kv, " kV", 0.0, 25.0, decimals=1)
                    actions.append(
                        f"[TURBINA {loop_num}] RPM OK ({rpm:.1f}) ma tensione bassa: ALZA {kv_txt} prima di chiudere il Breaker!"
                    )
                elif gen_v > 22500.0:
                    kv_txt, _, _ = fmt_step("Field Excitation", gen_kv, 22.0 - gen_kv, " kV", 0.0, 25.0, decimals=1)
                    actions.append(
                        f"[TURBINA {loop_num}] RPM OK ({rpm:.1f}) ma tensione alta: ABBASSA {kv_txt} prima di chiudere il Breaker!"
                    )
                else:
                    actions.append(
                        f"[TURBINA {loop_num}] PRONTA ALLA SINCRONIZZAZIONE ({rpm:.1f} RPM | {gen_kv:.2f} kV | {gen_hz:.1f} Hz)! "
                        "Con LED VERDE a ore 12 e spia SYNC VERDE, premi 'Circuit Breaker CLOSE'."
                    )
        elif connected:
            ok_notes.append(f"Turbina {loop_num} SYNC ({gen_kw / 1000.0:.1f} MW)")

    # =========================================================================
    # 5. DOMANDA DELLA CITTÀ & RESISTOR BANKS
    # =========================================================================
    demand_mw = get_float(data, "POWER_DEMAND_MW", 0.0) or 0.0
    total_gen_mw = total_gen_kw / 1000.0
    res_derived_mw = get_float(data, "RES_EFFECTIVELY_DERIVED_ENERGY_MW", 0.0) or 0.0
    res_cap_mw = get_float(data, "RES_ABSORPTION_CAPACITY_MW", 0.0) or 0.0
    res_divert_from = get_float(data, "RES_DIVERT_SURPLUS_FROM_MW", 0.0) or 0.0
    res_main_on = get_bool(data, "RESISTOR_BANKS_MAIN_SWITCH", False)
    net_grid_mw = max(0.0, total_gen_mw - res_derived_mw)
    compliance_pct = (net_grid_mw / demand_mw * 100.0) if demand_mw > 0 else 0.0

    # Controllo temperature banchi resistenze da RESISTOR_BANKS_JSON
    res_banks = resistors_json.get("resistors", {})
    max_res_temp = 0.0
    hot_banks: list[str] = []
    crit_banks: list[str] = []
    res_banks_detail: list[dict[str, Any]] = []
    for idx in range(1, 5):
        binfo = res_banks.get(f"Resistor_Bank_0{idx}", {})
        b_inst = bool(binfo.get("IsInstalled", 0))
        b_on = get_bool(data, f"RESISTOR_BANK_0{idx}_SWITCH", False)
        btemp = float(binfo.get("Temperature", 0.0) or 0.0) if b_inst else 0.0
        brep = maint_rep["resistor_banks"].get(idx, {})
        res_banks_detail.append(
            {
                "idx": idx,
                "installed": b_inst,
                "on": b_on,
                "temp": btemp,
                "wear": brep.get("wear"),
                "integrity": brep.get("integrity"),
                "blocks_ok": brep.get("blocks_ok", 0),
                "blocks_tot": brep.get("blocks_tot", 0),
            }
        )
        if b_inst:
            max_res_temp = max(max_res_temp, btemp)
            if btemp >= 380.0:
                crit_banks.append(f"Bank {idx} ({btemp:.0f}°C)")
            elif btemp >= 250.0:
                hot_banks.append(f"Bank {idx} ({btemp:.0f}°C)")

    if crit_banks:
        emergencies.append(
            f"[RESISTOR BANKS] SURRISCALDAMENTO CRITICO: {', '.join(crit_banks)}! "
            "Attiva altri banchi o riduci subito la potenza (chiudi MSCV / apri Bypass)!"
        )
    elif hot_banks:
        actions.append(
            f"[RESISTOR BANKS] Temperatura elevata: {', '.join(hot_banks)}. "
            "Riduci surplus chiudendo leggermente MSCV o attiva un banco aggiuntivo."
        )

    synced_active = [lp for lp in loops_info if lp["connected"] and not lp["in_maintenance"]]

    if demand_mw > 0 and any_connected and not in_core_shutdown:
        if max_power_event:
            if tracker:
                tracker.clear("grid_power")
            ok_notes.append(f"EVENTO MAX POWER: {net_grid_mw:.1f} MW in rete (nessun tetto domanda!)")
        elif compliance_pct > 110.0:
            excess_mw = net_grid_mw - demand_mw
            scale_g, esc_g, note_g = (
                tracker.observe(
                    "grid_power",
                    sum(lp["mscv"] for lp in synced_active),
                    net_grid_mw,
                    desired_dir=-1,
                    sim_dt=sim_dt,
                    ctrl_tol=0.8,
                    metric_tol=1.5,
                    eval_window=6.0,
                )
                if tracker
                else (1.0, 0, "")
            )
            mscv_cuts = []
            for lp in synced_active:
                target_each = demand_mw / max(1, len(synced_active))
                eq_m = plant_model.predict_mscv_target(lp["num"], target_each, lp["sec_press"], lp["mscv"], lp["gen_kw"] / 1000.0)
                dm = -clamp(round(max(1.0, (lp["mscv"] - eq_m) * 0.7 * min(1.5, scale_g))), 1.0, 5.0)
                mscv_cuts.append(fmt_step(f"MSCV {lp['num']}", lp["mscv"], dm)[0])
            cut_str = ", ".join(mscv_cuts) or "riduci MSCV"
            suffix = f" {note_g}" if note_g else ""
            if not res_main_on:
                emergencies.append(
                    f"[RETE] ECCESSO POTENZA IN RETE (+{excess_mw:.1f} MW, {compliance_pct:.0f}% > 110%)! "
                    f"ACCENDI Resistor Banks (Divert Surplus -> {demand_mw:.1f} MW) e riduci {cut_str}!{suffix}"
                )
            else:
                div_txt, _, _ = fmt_step("Divert Surplus", res_divert_from, demand_mw - res_divert_from, " MW", 0.0, 1200.0, decimals=1)
                emergencies.append(
                    f"[RETE] ECCESSO POTENZA IN RETE (+{excess_mw:.1f} MW, {compliance_pct:.0f}% > 110%)! "
                    f"Imposta {div_txt} e riduci {cut_str}!{suffix}"
                )
        elif compliance_pct < 90.0:
            deficit_mw = demand_mw - net_grid_mw
            scale_g, esc_g, note_g = (
                tracker.observe(
                    "grid_power",
                    sum(lp["mscv"] for lp in synced_active),
                    net_grid_mw,
                    desired_dir=1,
                    sim_dt=sim_dt,
                    ctrl_tol=0.8,
                    metric_tol=1.5,
                    eval_window=7.0,
                )
                if tracker
                else (1.0, 0, "")
            )
            suffix = f" {note_g}" if note_g else ""
            if res_derived_mw > 1.0 and total_gen_mw >= demand_mw * 0.9:
                div_txt, _, _ = fmt_step("Divert Surplus", res_divert_from, demand_mw - res_divert_from, " MW", 0.0, 1200.0, decimals=1)
                actions.append(
                    f"[DOMANDA CITTÀ] Rete sotto target (-{deficit_mw:.1f} MW, {compliance_pct:.0f}%), "
                    f"ma i Resistor Banks dissipano {res_derived_mw:.1f} MW! Alza {div_txt}.{suffix}"
                )
            else:
                adds = []
                for lp in synced_active:
                    target_each = demand_mw / max(1, len(synced_active))
                    lp_mw = lp["gen_kw"] / 1000.0
                    eq_m = plant_model.predict_mscv_target(lp["num"], target_each, lp["sec_press"], lp["mscv"], lp_mw)
                    dm = clamp(round(max(1.0, (eq_m - lp["mscv"]) * 0.7 * min(1.4, scale_g))), 1.0, 3.0)
                    m_txt, _, eff_d = fmt_step(f"MSCV {lp['num']}", lp["mscv"], dm)
                    # Accoppiamento H2O STG: NON alzare Pompa Sec se H2O è già alta (>68%)!
                    if lp["fill_pct"] > 68.0:
                        sec_part = f" (NON alzare Pompa Sec {lp['num']}: H2O già al {lp['fill_pct']:.0f}%)"
                    else:
                        out_scale = clamp(target_each / max(1.0, lp_mw), 1.0, 1.4)
                        eq_s, _ = plant_model.balanced_sec_pump(lp["num"], lp["sec_pump"], lp["fill_pct"], lp["inlet"], lp["outlet"], out_scale)
                        ds = clamp(round((eq_s - lp["sec_pump"]) * 0.7), 1.0, 6.0)
                        sec_part = f" + {fmt_step(f'Pompa Sec {lp["num"]}', lp['sec_pump'], ds)[0]}"
                    b_extra = f" + chiudi Bypass {lp['num']} (-{min(lp['bypass'], 6.0):.0f}%)" if (lp["bypass"] > 1.0 and esc_g >= 1) else ""
                    p_extra = f" + {fmt_step(f'Pompa Prim {lp["num"]}', lp['prim_pump'], 3.0)[0]}" if esc_g >= 2 else ""
                    adds.append(f"{m_txt}{sec_part}{b_extra}{p_extra}")
                actions.append(
                    f"[DOMANDA CITTÀ] Produzione bassa (-{deficit_mw:.1f} MW, {compliance_pct:.0f}% < 90%): "
                    + ("; ".join(adds) if adds else "apri MSCV")
                    + f".{suffix}"
                )
        else:
            if tracker:
                tracker.clear("grid_power")
            ok_notes.append(f"Compliance Rete {compliance_pct:.0f}% ({net_grid_mw:.1f}/{demand_mw:.1f} MW)")

        if len(synced_active) >= 2 and demand_mw < 120.0 and all(lp["outlet"] < 20.0 for lp in synced_active):
            ok_notes.append(
                f"Basso carico ({demand_mw:.0f} MW su {len(synced_active)} loop, Steam Out <20): con 1 solo loop migliori portata SG e efficienza (Bypass 0%)"
            )

        if res_cap_mw > 0 and res_derived_mw >= res_cap_mw * 0.85:
            emergencies.append(
                f"[RESISTOR BANKS] Quasi saturi ({res_derived_mw:.1f} / {res_cap_mw:.0f} MW)! "
                "Abilita altri banchi o riduci subito MSCV!"
            )

    # =========================================================================
    # 6. ALIMENTAZIONE INTERNA, BACKUP GENERATORS & BATTERIE
    # =========================================================================
    pwr_turbine_kw = get_float(data, "POWER_FROM_TURBINE_KW", 0.0) or 0.0
    pwr_external_kw = get_float(data, "POWER_FROM_EXTERNAL_KW", 0.0) or 0.0
    pwr_emg_gen_kw = get_float(data, "EMERGENCY_GENERATOR_POWER_OUTPUT_KW", 0.0) or 0.0
    pwr_batt_kw = get_float(data, "EMERGENCY_BATTERIES_POWER_OUTPUT_KW", 0.0) or 0.0
    batt_mode = get_float(data, "EMERGENCY_BATTERIES_MODE", 0.0) or 0.0

    gen1_mode = normalize_mode(get_str(data, "EMERGENCY_GENERATOR_1_MODE", ""))
    gen1_fuel = get_float(data, "EMERGENCY_GENERATOR_1_FUEL", 0.0) or 0.0
    gen1_maint = get_bool(data, "EMERGENCY_GENERATOR_1_MAINTENANCE_NEEDED", False)

    gen2_mode = normalize_mode(get_str(data, "EMERGENCY_GENERATOR_2_MODE", ""))
    gen2_fuel = get_float(data, "EMERGENCY_GENERATOR_2_FUEL", 0.0) or 0.0
    gen2_maint = get_bool(data, "EMERGENCY_GENERATOR_2_MAINTENANCE_NEEDED", False)

    if pwr_batt_kw > 0.5:
        emergencies.append(
            f"[ALIMENTAZIONE] IMPIANTO SU BATTERIE D'EMERGENZA ({pwr_batt_kw:.1f} kW in scarica)! "
            "Attiva subito External Power o avvia i Backup Generators!"
        )
    elif pwr_emg_gen_kw > 0.5:
        actions.append(
            f"[ALIMENTAZIONE] Alimentazione interna su Backup Generators ({pwr_emg_gen_kw:.1f} kW): "
            "verifica connessione turbina o linea esterna."
        )

    if pwr_external_kw > 0.5 and any_connected and total_gen_mw >= 1.0 and not in_core_procedure:
        actions.append(
            f"[ALIMENTAZIONE] External Power ancora attiva ({pwr_external_kw:.1f} kW) mentre produci {total_gen_mw:.1f} MW: "
            "SPEGNI External Power e passa su potenza propria delle turbine!"
        )
    elif pwr_turbine_kw > 0.5 and pwr_external_kw < 0.5 and pwr_batt_kw < 0.5:
        ok_notes.append(f"Autoconsumo da Turbine ({pwr_turbine_kw:.0f} kW)")

    for g_idx, g_mode, g_fuel, g_maint in (
        (1, gen1_mode, gen1_fuel, gen1_maint),
        (2, gen2_mode, gen2_fuel, gen2_maint),
    ):
        if g_maint:
            actions.append(f"[BACKUP GEN {g_idx}] Richiede manutenzione.")
        if g_fuel > 50 and g_mode != "AUTOMATIC":
            actions.append(
                f"[BACKUP GEN {g_idx}] Modalità su {g_mode} (carburante {g_fuel:.0f} L): imposta su AUTOMATIC."
            )
        elif g_fuel <= 0 and g_idx == 1:
            actions.append("[BACKUP GEN 1] Carburante esaurito (0 L): fai rifornimento per sicurezza.")

    all_alarms = filter_non_chem_alarms(get_str(data, "ALARMS_ACTIVE", ""))
    alarms, silenced_alarms = split_alarms_by_maintenance(all_alarms, maint_set)

    # Costruisci checklist di spegnimento sicuro + compensazione per i loop in manutenzione
    # (disabilitata durante Spegnimento Totale per evitare conflitti con la sequenza globale 8 step)
    if in_core_shutdown and maint_set:
        ok_notes.append(
            f"Spegnimento Totale prioritario su manutenzione loop ({', '.join(f'L{n}' for n in sorted(maint_set))}): i loop verranno isolati allo Step 7"
        )
    maintenance_guides = [
        build_maintenance_guide(
            lp=lp,
            all_loops=loops_info,
            core_temp=core_temp,
            core_temp_op=core_temp_op,
            core_crit=core_crit,
            rods_pos=rods_pos,
            demand_mw=demand_mw,
            net_grid_mw=net_grid_mw,
            compliance_pct=compliance_pct,
            res_derived_mw=res_derived_mw,
            pwr_external_kw=pwr_external_kw,
        )
        for lp in loops_info
        if lp["in_maintenance"] and not in_core_shutdown
    ]

    # Costruisci checklist di riattivazione (10 step) per loop installati, NON in manutenzione, scollegati con Core caldo!
    peer_conn_loops = [
        lp for lp in loops_info if lp["installed"] and not lp["in_maintenance"] and lp["connected"]
    ]
    loop_startup_guides = [
        build_loop_startup_guide(
            lp=lp,
            prz_press=prz_press,
            prz_press_op=prz_press_op,
            cond_vac_pct=cond_vac_pct,
            cond_press=cond_press,
            peer_loops=peer_conn_loops,
        )
        for lp in loops_info
        if lp["installed"]
        and not lp["in_maintenance"]
        and not lp["connected"]
        and not in_core_procedure
        and (core_temp > 120.0 or any_connected)
    ]
    loop_alignment = compute_loop_alignment_state(
        loops_info=loops_info,
        linked_loops=linked_loops,
        in_core_procedure=in_core_procedure,
    )

    # Calcolo Efficienza Termica (attivo quando l'impianto eroga potenza e non è in spegnimento Core)
    if not in_core_shutdown:
        efficiency_pct, efficiency_tips = compute_thermal_efficiency(
            loops_info=loops_info,
            core_temp=core_temp,
            core_temp_op=core_temp_op,
            prz_press=prz_press,
            prz_press_op=prz_press_op,
            cond_vac_pct=cond_vac_pct,
            cond_press=cond_press,
            cond_temp=cond_temp,
            cond_pump_spd=cond_pump_spd,
            total_gen_mw=total_gen_mw,
            demand_mw=demand_mw,
            res_derived_mw=res_derived_mw,
            tracker=tracker,
            sim_dt=sim_dt,
            model=plant_model,
            max_power_event=max_power_event,
        )
    else:
        efficiency_pct, efficiency_tips = None, []

    # Riepilogo Assetto Bilanciato & Previsioni (+45s/+60s) dal modello appreso
    balanced_loop_targets: list[str] = []
    if synced_active and demand_mw > 0:
        tgt_each = demand_mw / len(synced_active)
        for lp in synced_active:
            eq_m = plant_model.predict_mscv_target(lp["num"], tgt_each, lp["sec_press"], lp["mscv"], lp["gen_kw"] / 1000.0)
            out_scale = clamp(tgt_each / max(1.0, lp["gen_kw"] / 1000.0), 0.5, 1.4)
            eq_s, _ = plant_model.balanced_sec_pump(lp["num"], lp["sec_pump"], lp["fill_pct"], lp["inlet"], lp["outlet"], out_scale)
            eq_p = plant_model.balanced_prim_pump(lp["num"], tgt_each, lp["prim_pump"], lp["sec_press"])
            balanced_loop_targets.append(
                f"L{lp['num']}: Prim ~{eq_p:.0f}% Sec ~{eq_s:.0f}% MSCV ~{eq_m:.0f}% Byp 0%"
            )

    proj_core_45 = plant_model.predict("core_temp", core_temp, 45.0, 50.0)
    if abs(plant_model.rate("core_temp")) < 0.01 and (abs(core_crit) > 0.05 or abs(core_factor_change) > 0.1):
        eff_c = core_crit if abs(core_crit) > 0.05 else core_factor_change * 0.6
        proj_core_45 = clamp(core_temp + eff_c * float(plant_model.params["temp_per_crit"]) * 45.0, 20.0, 999.0)

    ret_rate_l_min = plant_model.rate("ret_vol") * 60.0
    ret_eta_min = ((1800.0 - ret_tank_vol) / ret_rate_l_min) if (ret_rate_l_min > 5.0 and ret_tank_vol < 1800.0) else None
    demand_rate_min = plant_model.rate("demand_mw") * 60.0

    model_summary = {
        "proj_core_45": proj_core_45,
        "core_rate_min": plant_model.rate("core_temp") * 60.0,
        "rods_eq": plant_model.params["rods_eq"],
        "samples": int(plant_model.params.get("samples", 0)),
        "balanced_targets": balanced_loop_targets,
        "ret_eta_min": ret_eta_min,
        "demand_rate_min": demand_rate_min,
    }

    # =========================================================================
    # 7. USURA & SALUTE MACCHINE (POMPE, EJECTOR, RESISTOR, FREIGHT NO-CHEM)
    # =========================================================================
    cool_rep = maint_rep.get("cooling_pump", {})
    ej_rep = maint_rep.get("ejector", {})
    cond_pump_wear = cool_rep.get("wear")
    cond_pump_int = cool_rep.get("integrity")
    ej_wear = ej_rep.get("wear")
    ej_int = ej_rep.get("integrity")

    wear_readings: dict[str, tuple[float | None, float | None, str | None]] = {
        "core": (core_wear, None, None),
        "cond_d1": (cond_pump_wear, cond_pump_spd if cond_pump_on else 0.0, "cond_d1"),
        "ejector": (ej_wear, ejector_motive, None),
    }
    for lp in loops_info:
        if lp["installed"]:
            wear_readings[f"prim_{lp['num']}"] = (lp["prim_wear"], lp["prim_pump"], "prim")
            wear_readings[f"sec_{lp['num']}"] = (lp["sec_wear"], lp["sec_pump"], "sec")
    for b in res_banks_detail:
        if b["installed"]:
            wear_readings[f"res_{b['idx']}"] = (b.get("wear"), None, None)

    wear_stats = plant_model.update_wear(sim_dt, wear_readings)

    cond_d1_rate = wear_stats.get("cond_d1", {}).get("rate_h")
    cond_d1_eta = wear_stats.get("cond_d1", {}).get("eta_h")
    ej_rate = wear_stats.get("ejector", {}).get("rate_h")
    ej_eta = wear_stats.get("ejector", {}).get("eta_h")

    equipment_health: list[dict[str, Any]] = []
    equipment_health.append(
        {
            "id": "core",
            "label": "Reattore Core",
            "group": "Core",
            "wear": core_wear,
            "integrity": core_integrity,
            "rate_h": wear_stats.get("core", {}).get("rate_h"),
            "eta_h": wear_stats.get("core", {}).get("eta_h"),
            "speed": None,
            "alarm": "CRIT" if core_integrity < 60.0 else "",
            "status": core_op_mode,
        }
    )

    for lp in loops_info:
        if not lp["installed"]:
            continue
        n = lp["num"]
        p_st = wear_stats.get(f"prim_{n}", {})
        s_st = wear_stats.get(f"sec_{n}", {})
        lp["prim_wear_rate"] = p_st.get("rate_h")
        lp["prim_eta_h"] = p_st.get("eta_h")
        lp["sec_wear_rate"] = s_st.get("rate_h")
        lp["sec_eta_h"] = s_st.get("eta_h")

        p_alarm = "OVERLOAD!" if lp["prim_overload"] else ("A SECCO!" if lp["prim_dry"] else "")
        s_alarm = "OVERLOAD!" if lp["sec_overload"] else ("A SECCO!" if lp["sec_dry"] else "")
        pw = lp["prim_wear"]
        pi = lp["prim_integrity"]
        sw = lp["sec_wear"]
        si = lp["sec_integrity"]

        equipment_health.append(
            {
                "id": f"prim_{n}",
                "label": f"Pompa Prim {n} ({lp['scada_prefix']}1)",
                "group": "Pompe Primarie",
                "wear": pw,
                "integrity": pi,
                "rate_h": lp["prim_wear_rate"],
                "eta_h": lp["prim_eta_h"],
                "speed": lp["prim_pump"],
                "alarm": p_alarm,
                "status": "MANUT" if lp["in_maintenance"] else ("ON" if lp["prim_pump"] > 0.5 else "OFF"),
            }
        )
        equipment_health.append(
            {
                "id": f"sec_{n}",
                "label": f"Pompa Sec {n} ({lp['scada_prefix']}2)",
                "group": "Pompe Secondarie",
                "wear": sw,
                "integrity": si,
                "rate_h": lp["sec_wear_rate"],
                "eta_h": lp["sec_eta_h"],
                "speed": lp["sec_pump"],
                "alarm": s_alarm,
                "status": "MANUT" if lp["in_maintenance"] else ("ON" if lp["sec_pump"] > 0.5 else "OFF"),
            }
        )

        if not lp["in_maintenance"]:
            for kind_lbl, w_v, i_v, r_v, eta_v, alrm, act_flag in (
                (f"Pompa Prim {n} ({lp['scada_prefix']}1)", pw, pi, lp["prim_wear_rate"], lp["prim_eta_h"], p_alarm, lp["prim_pump"] > 0.5),
                (f"Pompa Sec {n} ({lp['scada_prefix']}2)", sw, si, lp["sec_wear_rate"], lp["sec_eta_h"], s_alarm, lp["sec_pump"] > 0.5),
            ):
                if alrm:
                    emergencies.append(f"[USURA] {kind_lbl}: {alrm} Riduci subito velocità o metti Loop {n} in manutenzione!")
                elif (w_v is not None and w_v >= 92.0) or (i_v is not None and i_v < 45.0):
                    emergencies.append(f"[USURA] {kind_lbl} critica (Usura {w_v or 0:.0f}%, Int {i_v or 0:.0f}%): metti Loop {n} in manutenzione appena possibile!")
                elif act_flag and ((w_v is not None and w_v >= 78.0) or (i_v is not None and i_v < 75.0)):
                    eta_s = f", ~{eta_v:.1f}h residue" if eta_v is not None else ""
                    rate_s = f"rateo ~{r_v:.2f}%/h" if r_v is not None else ""
                    info_r = ", ".join(x for x in (rate_s, eta_s.lstrip(", ")) if x)
                    actions.append(
                        f"[USURA] {kind_lbl} al {w_v or 0:.0f}% ({info_r or 'monitora'}): programma manutenzione o riduci carico su Loop {n}."
                    )

    d1_alarm = "OVERLOAD!" if cond_pump_overload else ""
    equipment_health.append(
        {
            "id": "cond_d1",
            "label": "Cooling Pump D1",
            "group": "Condensatore",
            "wear": cond_pump_wear,
            "integrity": cond_pump_int,
            "rate_h": cond_d1_rate,
            "eta_h": cond_d1_eta,
            "speed": cond_pump_spd if cond_pump_on else 0.0,
            "alarm": d1_alarm,
            "status": "ON" if cond_pump_on else "OFF",
        }
    )
    if (cond_pump_wear is not None and cond_pump_wear >= 92.0) or (cond_pump_int is not None and cond_pump_int < 45.0):
        emergencies.append(f"[USURA] Cooling Pump D1 critica (Usura {cond_pump_wear or 0:.0f}%, Int {cond_pump_int or 0:.0f}%): rischio perdita raffreddamento condensatore!")
    elif cond_pump_wear is not None and cond_pump_wear >= 78.0:
        eta_s = f", ~{cond_d1_eta:.1f}h residue" if cond_d1_eta is not None else ""
        actions.append(f"[USURA] Cooling Pump D1 al {cond_pump_wear:.0f}%{eta_s}: programma sostituzione/riparazione.")

    equipment_health.append(
        {
            "id": "ejector",
            "label": "Steam Jet Ejector",
            "group": "Condensatore",
            "wear": ej_wear,
            "integrity": ej_int,
            "rate_h": ej_rate,
            "eta_h": ej_eta,
            "speed": ejector_motive,
            "alarm": "",
            "status": "ON" if ejector_motive > 0.5 else "OFF",
        }
    )
    if ej_wear is not None and ej_wear >= 85.0:
        actions.append(f"[USURA] Steam Jet Ejector al {ej_wear:.0f}%: programma manutenzione per proteggere il vuoto.")

    for b in res_banks_detail:
        if b["installed"]:
            bst = wear_stats.get(f"res_{b['idx']}", {})
            equipment_health.append(
                {
                    "id": f"res_{b['idx']}",
                    "label": f"Resistor Bank {b['idx']} ({b['blocks_ok']}/{b['blocks_tot']} blk)",
                    "group": "Elettrico",
                    "wear": b.get("wear"),
                    "integrity": b.get("integrity"),
                    "rate_h": bst.get("rate_h"),
                    "eta_h": bst.get("eta_h"),
                    "speed": None,
                    "alarm": "HOT!" if b["temp"] >= 380.0 else "",
                    "status": "ON" if b["on"] else "OFF",
                }
            )
            if b.get("wear") is not None and b["wear"] >= 82.0:
                actions.append(f"[USURA] Resistor Bank {b['idx']} al {b['wear']:.0f}%: riduci il surplus in ingresso ai banchi.")

    for fname, fval in sorted((maint_rep.get("freight_pumps") or {}).items()):
        equipment_health.append(
            {
                "id": f"freight_{fname.lower().replace(' ', '_')}",
                "label": f"Freight · {fname}",
                "group": "Freight Pumps",
                "wear": fval.get("wear"),
                "integrity": fval.get("integrity"),
                "rate_h": None,
                "eta_h": None,
                "speed": None,
                "alarm": "",
                "status": "READY",
            }
        )

    # --- MOTORE IBRIDO MPC + RETE NEURALE RESIDUA ---
    mpc_plan = None
    if mpc is not None:
        mpc.observe_and_train(
            sim_dt=sim_dt,
            core_temp=core_temp,
            core_temp_op=core_temp_op,
            core_crit=core_crit,
            rods_pos=rods_pos,
            fuel_avg=fuel_avg,
            loops_info=loops_info,
            model_params=plant_model.params,
            prz_press=prz_press,
            prz_temp=prz_temp,
            prz_temp_op=prz_temp_op,
            prz_fill=prz_fill,
            prz_heaters=prz_heaters,
            prz_spray=prz_spray_pct,
            prz_vent=prz_vent_pct,
            prim_charging_on=prim_charging_on,
            cond_temp=cond_temp,
            cond_pump_spd=cond_pump_spd,
            cond_pump_on=cond_pump_on,
            cond_vac_pct=cond_vac_pct,
            prim_letdown_pct=prim_letdown_pct,
            primary_lvl=primary_lvl,
            omsi_pct=omsi_pct,
            ret_pct=ret_tank_pct,
            cond_vol_pct=cond_vol_pct,
            cond_charging_on=cond_charging_on,
            cond_drain_pct=cond_drain_pct,
            vac_pump_on=vac_pump_on,
            vac_mode=vac_mode,
        )
        if not in_core_shutdown and not imminent_fusion and core_temp < core_temp_max - 40:
            mpc_plan = mpc.optimize_plan(
                core_temp=core_temp,
                core_temp_op=core_temp_op,
                core_temp_max=core_temp_max,
                core_crit=core_crit,
                rods_pos=rods_pos,
                fuel_avg=fuel_avg,
                demand_mw=demand_mw,
                loops_info=loops_info,
                model_params=plant_model.params,
                max_power_event=max_power_event,
                prz_press=prz_press,
                prz_press_op=prz_press_op,
                prz_temp=prz_temp,
                prz_temp_op=prz_temp_op,
                prz_fill=prz_fill,
                prz_heaters=prz_heaters,
                primary_lvl=primary_lvl,
                cond_temp=cond_temp,
                cond_press=cond_press,
                cond_pump_spd=cond_pump_spd,
                cond_pump_on=cond_pump_on,
                linked_loops=linked_loops,
                cond_pump_wear=float(cond_pump_wear or 0.0),
                prz_spray=prz_spray_pct,
                prz_vent=prz_vent_pct,
                cond_vac_pct=cond_vac_pct,
                prim_charging_on=prim_charging_on,
                align_mode=bool(loop_alignment["needs_alignment"]),
                prim_letdown_pct=prim_letdown_pct,
                omsi_pct=omsi_pct,
                ret_pct=ret_tank_pct,
                cond_vol_pct=cond_vol_pct,
                cond_charging_on=cond_charging_on,
                cond_drain_pct=cond_drain_pct,
                vac_pump_on=vac_pump_on,
                vac_mode=vac_mode,
                prz_fill_op=55.0,
                cond_vol_op=50.0,
            )
        else:
            mpc_plan = {
                "mode": "standby",
                "rods_curr": rods_pos,
                "d_rods": 0.0,
                "d_cond_pump": 0.0,
                "cond_pump_curr": cond_pump_spd,
                "d_prz_spray": 0.0,
                "d_prz_vent": 0.0,
                "prz_heaters_target": prz_heaters,
                "prim_charging_target": prim_charging_on,
                "d_prim_letdown": 0.0,
                "d_omsi": 0.0,
                "cond_charging_target": cond_charging_on,
                "d_cond_drain": 0.0,
                "align_mode": False,
                "loops": [],
                "demand_mw": demand_mw,
                "linked_loops": False,
                "wear_load_split": {},
                "nn_status": mpc.status_dict(),
            }

    # Checklist Manutenzione Core (Spegnimento / Accensione)
    core_guide = (
        build_core_maintenance_guide(
            core_mode=core_mode,
            loops_info=loops_info,
            core_temp=core_temp,
            core_temp_op=core_temp_op,
            core_temp_residual=core_temp_residual,
            core_press=core_press,
            core_press_op=core_press_op,
            core_crit=core_crit,
            rods_pos=rods_pos,
            primary_lvl=primary_lvl,
            core_wear=core_wear,
            fuel_avg=fuel_avg,
            open_hatches=open_hatches,
            prz_press=prz_press,
            prz_press_op=prz_press_op,
            prz_fill=prz_fill,
            prz_heaters=prz_heaters,
            prz_vent_pct=prz_vent_pct,
            prz_relief_pct=prz_relief_pct,
            prz_spray_pct=prz_spray_pct,
            core_vent_pct=core_vent_pct,
            cond_vac_pct=cond_vac_pct,
            cond_press=cond_press,
            cond_pump_on=cond_pump_on,
            vac_mode=vac_mode,
            pwr_external_kw=pwr_external_kw,
            pwr_batt_kw=pwr_batt_kw,
            any_connected=any_connected,
            gen1_mode=gen1_mode,
            core_op_mode=core_op_mode,
            core_pool_vol=core_pool_vol,
            vac_pump_on=vac_pump_on,
            cond_pump_spd=cond_pump_spd,
            smsi_pct=smsi_pct,
            omsi_pct=omsi_pct,
        )
        if in_core_procedure
        else None
    )

    # --- CHECKLIST UNICA INTEGRATA (1 SOLO CERVELLO WP-PINN-MPC v4.0, ZERO CONTRADDIZIONI!) ---
    # Quando WP-PINN-MPC v4.0 è attivo, gestisce in ESCLUSIVA tutte le leve continue/semi-continue
    # (Rods, Prim, Sec, MSCV, Bypass, Pump D1, PZR Spray/Relief/Heaters/Charging/Letdown, Cond OMSI/Charging/Drain).
    # Gli interblocchi P1 discreti (Emergenze, circuito pieno, Vuoto Startup/Relief, CRV, Alimentazione, Sync, Procedure) restano integrati!
    mpc_owns_continuous = mpc_plan is not None and mpc_plan.get("mode") in ("grid", "max_power", "recovery")

    def _is_continuous_mpc_rule(msg: str) -> bool:
        if "[PRESSURIZER]" in msg:
            # Mantieni sempre diagnostica di sicurezza/interblocco (circuito pieno, valvola C2, vent, integrità, Heating Power)
            if any(
                keep_p in msg
                for keep_p in (
                    "circuito pieno",
                    "C2",
                    "Relief Tank Vent",
                    "Core Vent",
                    "integrità",
                    "Heating Power",
                )
            ):
                return False
            return any(
                k_p in msg
                for k_p in (
                    "Pressione alta",
                    "Riscaldatori Pressurizer",
                    "Pressurizer Spray",
                    "Livello basso",
                    "Livello alto",
                )
            )
        if any(
            keep in msg
            for keep in (
                "[ALIMENTAZIONE]",
                "[BACKUP GEN",
                "[RESISTOR BANKS]",
                "INTERBLOCCO VUOTO",
                "Vuoto",
                "Retention Tank",
                "Vacuum Relief",
                "in svuotamento",
                "Livello acqua condensatore basso",
                "STG Vent",
                "Evaporator Drain",
                "Divert Surplus",
                "SINCRONIZZAZIONE",
                "RPM",
                "Field Excitation",
                "sottoraffreddamento",
                "Livello circuito primario",
                "[USURA]",
                "OVERLOAD",
                "A SECCO",
            )
        ):
            return False
        return any(
            ctrl in msg
            for ctrl in (
                "[CORE] Caldo",
                "[CORE] Freddo",
                "[PREVISIONE CORE]",
                "Pressione STG",
                "Livello H2O STG",
                "Previsione H2O STG",
                "Bilancio SG",
                "Condenser Cooling Pump",
                "[CONDENSATORE] Caldo",
                "[CONDENSATORE] Temperatura alta",
                "[CONDENSATORE] Molto freddo",
                "Livello acqua condensatore alto",
                "Produzione bassa",
            )
        )

    def _split_checklist_cmd(msg: str, prio: str) -> tuple[str, str]:
        raw = str(msg or "").strip()
        subsys = ""
        body = raw
        m_tag = re.match(r"^(\[[^\]]+\])\s*(.*)$", raw)
        if m_tag:
            subsys = m_tag.group(1).strip()
            body = m_tag.group(2).strip()

        if " — " in body:
            c_part, d_part = body.split(" — ", 1)
            detail = f"{subsys} {d_part.strip()}".strip() if subsys and not d_part.strip().startswith("[") else d_part.strip()
            return c_part.strip().rstrip(".!"), detail

        action_re = re.compile(
            r"\b(ALZA|ABBASS\w*|RIDUC\w*|AUMENT\w*|APR\w*|CHIUD\w*|ACCEND\w*|SPEGN\w*|AVVI\w*|ATTIV\w*|DISATTIV\w*|"
            r"IMPOST\w*|PORTA|VERIFIC\w*|CONTROLL\w*|USA|NON\s+\w+|INSERISC\w*|ESTRA\w*|SINCRONIZZ\w*|SCOLLEG\w*|"
            r"ISOL\w*|SVUOT\w*|SCARIC\w*|CARIC\w*|ATTEND\w*|MANTIEN\w*|SPOST\w*|COMPENS\w*|AZZER\w*|BILANC\w*|"
            r"PREM\w*|SELEZION\w*|MUOV\w*|METT\w*|TOGL\w*)\b",
            re.IGNORECASE,
        )

        # Trova tutti i ': ' e '! ' fuori dalle parentesi tonde
        colon_splits: list[int] = []
        excl_splits: list[int] = []
        depth = 0
        for idx_c, ch in enumerate(body):
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif depth == 0:
                if body.startswith(": ", idx_c):
                    colon_splits.append(idx_c)
                elif body.startswith("! ", idx_c):
                    excl_splits.append(idx_c)

        for sep_idx in reversed(colon_splits):
            rhs = body[sep_idx + 2 :].strip()
            lhs = body[:sep_idx].strip()
            if action_re.search(rhs):
                cmd_clean = rhs.rstrip(".!")
                extra = ""
                if len(cmd_clean) > 64 and "; " in cmd_clean:
                    first_c, rest_c = cmd_clean.split("; ", 1)
                    if len(first_c.strip()) >= 10:
                        cmd_clean = first_c.strip().rstrip(".!")
                        extra = rest_c.strip()
                if len(cmd_clean) > 68:
                    cmd_clean = cmd_clean[:65].rstrip() + "..."
                det_parts = [p for p in (subsys, lhs, extra) if p]
                return cmd_clean, " · ".join(det_parts) if extra else (f"{subsys} {lhs}".strip() if subsys else lhs)

        for sep_idx in reversed(excl_splits):
            rhs = body[sep_idx + 2 :].strip()
            lhs = body[:sep_idx].strip()
            if action_re.search(rhs):
                cmd_clean = rhs.rstrip(".!")
                if len(cmd_clean) > 68:
                    cmd_clean = cmd_clean[:65].rstrip() + "..."
                det = f"{subsys} {lhs}".strip() if subsys else lhs
                return cmd_clean, det

        # Fallback: estrai eventuale verbo d'azione dall'inizio del corpo o sintetizza
        if action_re.search(body):
            short = body.split("; ")[0].split(" (")[0].strip().rstrip(".!")
            if 6 <= len(short) <= 68:
                return short, f"{subsys} {body}".strip() if subsys else body
        fallback_target = subsys.strip("[]") if subsys else ("SICUREZZA" if prio == "P1-EMERG" else "IMPIANTO")
        return f"VERIFICA {fallback_target}", body or raw

    master_checklist: list[dict[str, str]] = []
    # 1. P1 EMERGENZE (sicurezza assoluta)
    for msg in emergencies:
        cmd_s, det_s = _split_checklist_cmd(msg, "P1-EMERG")
        master_checklist.append({"prio": "P1-EMERG", "badge": "P1 EMERG", "style": "bold white on red", "cmd": cmd_s, "detail": det_s, "text": msg})

    # 2. P1 IMPIANTO (azioni discrete: Pressurizer, Vuoto, Alimentazione, Sync, Valvole)
    for msg in actions:
        if mpc_owns_continuous and _is_continuous_mpc_rule(msg):
            continue
        cmd_s, det_s = _split_checklist_cmd(msg, "P1-STAB")
        master_checklist.append({"prio": "P1-STAB", "badge": "P1 IMPIANTO", "style": "bold black on yellow", "cmd": cmd_s, "detail": det_s, "text": msg})

    # 2b. Stato orchestrazione Multi-Loop (Allineamento Peer & Auto-Link)
    al_phase = loop_alignment.get("phase", "SINGLE")
    if al_phase == "ALIGNING":
        pt = loop_alignment.get("peer_targets") or {}
        al_pct = loop_alignment.get("align_pct", 0.0)
        cmd_s = f"ALLINEA LOOP ({al_pct:.0f}% -> target peer)"
        det_s = (
            f"{loop_alignment.get('summary', '')} · Target condivisi MPC: "
            f"Prim {pt.get('prim', 0):.0f}%, Sec {pt.get('sec', 0):.0f}%, "
            f"MSCV {pt.get('mscv', 0):.0f}%, Byp {pt.get('bypass', 0):.0f}%"
        )
        master_checklist.append(
            {
                "prio": "P2-ALIGN",
                "badge": f"ALLINEA {al_pct:.0f}%",
                "style": "bold black on yellow",
                "cmd": cmd_s,
                "detail": det_s,
                "text": f"{cmd_s} — {det_s}",
            }
        )
    elif al_phase == "LINK_READY":
        cmd_s = "ATTIVA LINK LOOP IN GIOCO"
        det_s = f"{loop_alignment.get('summary', 'Loop allineati')} — Premi i tasti Link Pompe/MSCV/Bypass in sala controllo e attiva Link Loop"
        master_checklist.append(
            {
                "prio": "P2-LINK",
                "badge": "LINK PRONTO",
                "style": "bold white on green",
                "cmd": cmd_s,
                "detail": det_s,
                "text": f"{cmd_s} — {det_s}",
            }
        )

    # 3. P2 WP-PINN-MPC (UNICO piano coordinato per tutte le leve continue & PZR: 1 target bloccato per leva!)
    if mpc_owns_continuous and mpc_plan is not None:
        latch = mpc_plan.get("latch") or {}
        l_state = latch.get("state", "HOLD")
        l_steps = latch.get("steps") or []
        l_rem = latch.get("remaining_s", 0)
        if l_state == "ACTIVE" and l_steps:
            for st_item in l_steps:
                is_bool = st_item.get("kind") == "bool"
                if st_item.get("done"):
                    if is_bool:
                        t_on = float(st_item.get("target", 0.0)) > 0.5
                        cmd_s = f"{st_item['label']} -> {'ON' if t_on else 'OFF'} [OK]"
                        det_s = f"Stato confermato · bloccato {l_rem}s ({st_item.get('reason', '')})"
                        txt_s = f"[WP-PINN-MPC · bloccato {l_rem}s] {st_item['label']} {'ON' if t_on else 'OFF'} ({st_item.get('reason', '')})"
                    else:
                        cmd_s = f"{st_item['label']} -> {st_item['target']:.0f}% [OK]"
                        det_s = f"Target raggiunto · bloccato {l_rem}s ({st_item.get('reason', '')})"
                        txt_s = f"[WP-PINN-MPC · bloccato {l_rem}s] {st_item['label']} al target {st_item['target']:.0f}% ({st_item.get('reason', '')})"
                    master_checklist.append(
                        {
                            "prio": "P2-MPC-DONE",
                            "badge": "✓ FATTO",
                            "style": "bold white on green",
                            "cmd": cmd_s,
                            "detail": det_s,
                            "text": txt_s,
                        }
                    )
                else:
                    if is_bool:
                        c_on = float(st_item.get("curr", 0.0)) > 0.5
                        t_on = float(st_item.get("target", 0.0)) > 0.5
                        cmd_s = f"{'ACCENDI' if t_on else 'SPEGNI'} {st_item['label']} ({'ON' if c_on else 'OFF'} -> {'ON' if t_on else 'OFF'})"
                    else:
                        diff_s = st_item["target"] - st_item["curr"]
                        sign_s = "+" if diff_s >= 0 else ""
                        cmd_s = f"{st_item['label']} {st_item['curr']:.0f}% -> {st_item['target']:.0f}% ({sign_s}{diff_s:.0f}%)"
                    det_s = st_item.get("reason", "bilanciamento globale")
                    master_checklist.append(
                        {
                            "prio": "P2-MPC",
                            "badge": f"P2 MPC {l_rem}s",
                            "style": "bold black on cyan",
                            "cmd": cmd_s,
                            "detail": det_s,
                            "text": f"{cmd_s} — {det_s}",
                        }
                    )
        elif l_state == "SETTLING":
            cmd_s = f"ATTENDI ASSESTAMENTO ({l_rem}s)"
            det_s = f"{latch.get('reason', 'Assestamento termico impianto in corso...')} (non toccare le leve continue)"
            master_checklist.append(
                {
                    "prio": "P2-MPC-WAIT",
                    "badge": f"ATTENDI {l_rem}s",
                    "style": "bold white on blue",
                    "cmd": cmd_s,
                    "detail": det_s,
                    "text": f"[PINN-MPC] {det_s}",
                }
            )

    # 4. P3 PROCEDURE GUIDATE (Manutenzione Core / Loop / Riattivazione 10 step)
    if core_guide is not None:
        next_core = next(((idx, desc) for idx, (ok, desc) in enumerate(core_guide["steps"], start=1) if not ok), None)
        mode_tag = "SPEGN. CORE" if core_mode == "shutdown" else "ACCENS. CORE"
        if next_core is not None:
            full_t = f"[{mode_tag} step {next_core[0]}/{len(core_guide['steps'])}] {next_core[1]}"
            cmd_s, det_s = _split_checklist_cmd(full_t, "P2-MANUT")
            master_checklist.append(
                {
                    "prio": "P2-MANUT",
                    "badge": "P3 CORE ",
                    "style": "bold white on magenta",
                    "cmd": cmd_s,
                    "detail": det_s,
                    "text": full_t,
                }
            )
        elif core_mode == "shutdown":
            master_checklist.append(
                {
                    "prio": "P2-MPC-DONE",
                    "badge": "✓ PRONTO",
                    "style": "bold white on green",
                    "cmd": "MANUTENZIONE TOTALE PRONTA",
                    "detail": "Impianto freddo, depressurizzato e isolato — procedi con la manutenzione Core/Loop",
                    "text": "[SPEGN. TOTALE 8/8] Impianto freddo, depressurizzato e isolato — pronto per manutenzione totale",
                }
            )

    for guide in maintenance_guides:
        for c_style, c_msg in guide["comp_notes"]:
            if ("red" in c_style or "yellow" in c_style) and not (
                c_msg.startswith("COMPENSAZIONE RETE:") and compliance_pct < 90.0
            ):
                full_t = f"[MANUT. LOOP {guide['loop_num']}] {c_msg}"
                cmd_s, det_s = _split_checklist_cmd(full_t, "P2-MANUT")
                master_checklist.append(
                    {
                        "prio": "P2-MANUT",
                        "badge": "P3 COMP ",
                        "style": "bold black on magenta",
                        "cmd": cmd_s,
                        "detail": det_s,
                        "text": full_t,
                    }
                )
        next_lp = next(((idx, desc) for idx, (ok, desc) in enumerate(guide["steps"], start=1) if not ok), None)
        if next_lp is not None:
            full_t = f"[MANUT. LOOP {guide['loop_num']} step {next_lp[0]}/{len(guide['steps'])}] {next_lp[1]}"
            cmd_s, det_s = _split_checklist_cmd(full_t, "P2-MANUT")
            master_checklist.append(
                {
                    "prio": "P2-MANUT",
                    "badge": "P3 MANUT",
                    "style": "bold white on magenta",
                    "cmd": cmd_s,
                    "detail": det_s,
                    "text": full_t,
                }
            )

    for sguide in loop_startup_guides:
        next_st = next(((idx, desc) for idx, (ok, desc) in enumerate(sguide["steps"], start=1) if not ok), None)
        if next_st is not None:
            full_t = f"[AVVIO LOOP {sguide['loop_num']} ({sguide['scada_prefix']}) step {next_st[0]}/{len(sguide['steps'])}] {next_st[1]}"
            cmd_s, det_s = _split_checklist_cmd(full_t, "P2-MANUT")
            master_checklist.append(
                {
                    "prio": "P2-MANUT",
                    "badge": "P3 AVVIO",
                    "style": "bold black on cyan",
                    "cmd": cmd_s,
                    "detail": det_s,
                    "text": full_t,
                }
            )

    # 5. Efficienza extra (solo se MPC non attivo, oppure voci non gestite dall'MPC come il vuoto)
    for tip in efficiency_tips:
        if mpc_owns_continuous and any(k in tip for k in ("Manovra bilanciata", "Azzera surplus", "Pressione STG", "Condensatore sovra-raffreddato", "[EVENTO MAX POWER]")):
            continue
        cmd_s, det_s = _split_checklist_cmd(tip, "P3-EFFIC")
        master_checklist.append({"prio": "P3-EFFIC", "badge": "P3 EFFIC", "style": "bold black on cyan", "cmd": cmd_s, "detail": det_s, "text": tip})

    return {
        "emergencies": emergencies,
        "actions": actions,
        "ok_notes": ok_notes,
        "alarms": alarms,
        "silenced_alarms": silenced_alarms,
        "maintenance_guides": maintenance_guides,
        "loop_startup_guides": loop_startup_guides,
        "maintenance_loops": sorted(lp["num"] for lp in loops_info if lp["in_maintenance"]),
        "core_mode": core_mode,
        "max_power_event": max_power_event,
        "linked_loops": linked_loops,
        "loop_alignment": loop_alignment,
        "core_guide": core_guide,
        "efficiency_pct": efficiency_pct,
        "efficiency_tips": efficiency_tips,
        "master_checklist": master_checklist,
        "equipment_health": equipment_health,
        "wear_per_speed": dict(plant_model.params.get("wear_per_speed", {})),
        "model_summary": model_summary,
        "mpc_plan": mpc_plan,
        "loops": loops_info,
        "core": {
            "temp": core_temp,
            "temp_op": core_temp_op,
            "temp_max": core_temp_max,
            "press": core_press,
            "press_op": core_press_op,
            "crit": core_crit,
            "rods": rods_pos,
            "primary_lvl": primary_lvl,
            "steam": steam_present or high_steam,
            "t_sat": t_sat_core,
            "subcooling": subcooling,
            "op_mode": core_op_mode,
            "integrity": core_integrity,
            "wear": core_wear,
            "fuel_avg": fuel_avg,
            "pool_vol": core_pool_vol,
            "prz_press": prz_press,
            "prz_press_op": prz_press_op,
            "prz_temp": prz_temp,
            "prz_temp_op": prz_temp_op,
            "prz_fill": prz_fill,
            "prz_heaters": prz_heaters,
            "prz_integrity": prz_integrity,
            "prz_vent": prz_vent_pct,
            "prz_relief": prz_relief_pct,
            "prz_spray": prz_spray_pct,
            "core_vent": core_vent_pct,
            "internal_tank_pct": internal_tank_pct,
            "prim_charging_on": prim_charging_on,
            "prim_letdown": prim_letdown_pct,
            "prim_drain": prim_drain_pct,
        },
        "condenser": {
            "vac_pct": cond_vac_pct,
            "press": cond_press,
            "temp": cond_temp,
            "vol": cond_vol,
            "vol_pct": cond_vol_pct,
            "flow_in": cond_flow_in,
            "flow_out": cond_flow_out,
            "pump_spd": cond_pump_spd,
            "pump_on": cond_pump_on,
            "pump_wear": cond_pump_wear,
            "pump_integrity": cond_pump_int,
            "pump_wear_rate": cond_d1_rate,
            "pump_eta_h": cond_d1_eta,
            "cond_charging_on": cond_charging_on,
            "cooling_tower_temp": cooling_tower_temp,
            "cond_drain": cond_drain_pct,
            "vac_mode": vac_mode,
            "vac_on": vac_pump_on,
            "vac_relief": vac_relief,
            "smsi": smsi_pct,
            "omsi": omsi_pct,
            "ejector_motive": ejector_motive,
            "ejector_wear": ej_wear,
            "ejector_integrity": ej_int,
            "ejector_wear_rate": ej_rate,
            "ejector_eta_h": ej_eta,
            "ret_vol": ret_tank_vol,
            "ret_pct": ret_tank_pct,
            "ret_valve": ret_valve_pct,
            "ret_vent": ret_vent_pct,
            "vac_inlet": vac_inlet_pct,
            "cond_vac_valve": cond_vac_valve_pct,
        },
        "grid": {
            "gen_mw": total_gen_mw,
            "demand_mw": demand_mw,
            "net_mw": net_grid_mw,
            "compliance_pct": compliance_pct,
            "res_mw": res_derived_mw,
            "res_cap_mw": res_cap_mw,
            "res_divert_from": res_divert_from,
            "res_main": res_main_on,
            "res_max_temp": max_res_temp,
            "res_banks": res_banks_detail,
            "any_connected": any_connected,
        },
        "power": {
            "turbine_kw": pwr_turbine_kw,
            "external_kw": pwr_external_kw,
            "emg_gen_kw": pwr_emg_gen_kw,
            "batt_kw": pwr_batt_kw,
            "batt_mode": int(batt_mode),
            "gen1_mode": gen1_mode,
            "gen1_fuel": gen1_fuel,
            "gen2_mode": gen2_mode,
            "gen2_fuel": gen2_fuel,
        },
        "meta": {
            "version": get_str(data, "GAME_VERSION", "?"),
            "day": get_str(data, "TIME_DAY", "?"),
            "time": get_str(data, "TIME", "--:--"),
            "sim_speed": get_float(data, "GAME_SIM_SPEED", 1.0) or 0.0,
        },
    }


def _color_range(val: float, low_ok: float, high_ok: float, low_crit: float | None = None, high_crit: float | None = None) -> str:
    if (low_crit is not None and val <= low_crit) or (high_crit is not None and val >= high_crit):
        return "bold red"
    if val < low_ok or val > high_ok:
        return "bold yellow"
    return "bold green"


def render_bar(
    val: float,
    max_val: float,
    width: int = 10,
    style: str = "green",
    target_val: float | None = None,
) -> Text:
    """Indicatore a barra SCADA con tacca di target opzionale (│)."""
    frac = clamp(val / max(1e-6, max_val), 0.0, 1.0)
    filled = int(round(frac * width))
    tgt_idx = None
    if target_val is not None and max_val > 0:
        tgt_idx = int(clamp(round((target_val / max_val) * (width - 1)), 0, width - 1))
    out = Text("[", style="dim")
    for i in range(width):
        if tgt_idx is not None and i == tgt_idx:
            out.append("│", style="bold white" if i < filled else "bright_white")
        elif i < filled:
            out.append("█", style=style)
        else:
            out.append("░", style="dim")
    out.append("]", style="dim")
    return out


def render_balance_meter(inlet: float, outlet: float, width: int = 7, left_lbl: str = "W", right_lbl: str = "S") -> Text:
    """Bilanciamento flusso H2O <-> Vapore (rif. Manuale Nucleares: ago sinistra=riempie, destra=svuota)."""
    diff = outlet - inlet  # >0 = evapora/svuota (destra), <0 = riempie (sinistra)
    scale = max(12.0, max(inlet, outlet) * 0.45)
    norm = clamp(diff / scale, -1.0, 1.0)
    mid = width // 2
    pos = int(clamp(round(mid + norm * mid), 0, width - 1))
    out = Text(f"{left_lbl}", style="cyan")
    for i in range(width):
        if i == pos:
            if pos == mid:
                out.append("┃", style="bold green")
            elif pos < mid:
                out.append("◄", style="bold cyan" if abs(norm) < 0.6 else "bold yellow")
            else:
                out.append("►", style="bold yellow" if abs(norm) < 0.6 else "bold red")
        elif i == mid:
            out.append("┼", style="dim")
        else:
            out.append("─", style="dim")
    out.append(f"{right_lbl}", style="yellow")
    return out


def _valve_style(pct: float) -> str:
    """Convenzione ufficiale SCADA Nucleares: VERDE=aperta(100%), GIALLO=parziale(1-99%), ROSSO=chiusa(0%)."""
    if pct >= 98.5:
        return "bold green"
    if pct > 0.5:
        return "bold yellow"
    return "bold red"


def _valve_chip(code: str, pct: float, show_pct: bool = False) -> Text:
    st = _valve_style(pct)
    sym = "●" if pct >= 98.5 else ("◐" if pct > 0.5 else "○")
    lbl = f"{code}:{pct:.0f}%" if show_pct else f"{code}{sym}"
    return Text(lbl, style=st)


def build_annunciator_wall(analysis: dict[str, Any]) -> Panel:
    """Matrice LED annunciatori in stile sala controllo nucleare SCADA-DCS."""
    core = analysis["core"]
    cond = analysis["condenser"]
    grid = analysis["grid"]
    pwr = analysis["power"]
    mpc_plan = analysis.get("mpc_plan")

    tiles: list[tuple[str, str]] = []

    # 1. CORE TEMP
    if core["temp"] >= core["temp_max"] - 35:
        tiles.append((" CORE OVERTEMP ", "bold white on red"))
    elif abs(core["temp"] - core["temp_op"]) > 18 and core["temp"] > 60:
        tiles.append((" CORE TEMP ", "bold black on yellow"))
    else:
        tiles.append((" CORE NOM ", "bold black on green"))

    # 2. SUBCOOLING
    if core["steam"]:
        tiles.append((" PRI STEAM! ", "bold white on red"))
    elif core["temp"] > 120 and core["subcooling"] < 8.0:
        tiles.append((f" SUBC {core['subcooling']:+.0f}° ", "bold white on red"))
    elif core["temp"] > 120 and core["subcooling"] < 20.0:
        tiles.append((f" SUBC {core['subcooling']:+.0f}° ", "bold black on yellow"))
    else:
        tiles.append((f" SUBC {core['subcooling']:+.0f}° ", "bold black on green"))

    # 3. PRESSURIZER
    if core["press"] > 220 or core["primary_lvl"] < 60:
        tiles.append((" PZR CRIT ", "bold white on red"))
    elif abs(core["prz_press"] - core["prz_press_op"]) > 15 or core["prz_fill"] < 40 or core["prz_fill"] > 78:
        tiles.append((" PZR DEV ", "bold black on yellow"))
    else:
        tiles.append((" PZR OK ", "bold black on green"))

    # 4. VACUUM & CRV INTERLOCK
    if cond["vac_on"] and cond["ret_valve"] > 1.0:
        tiles.append((" CRV+VAC! ", "bold white on red"))
    elif cond["ret_pct"] >= 92.0:
        tiles.append((" RET FULL ", "bold white on red"))
    elif cond["vac_pct"] < 99.0 or cond["press"] > 0.25 or cond["vac_mode"] == "STARTUP":
        tiles.append((f" VAC {cond['vac_pct']:.0f}% ", "bold black on yellow"))
    else:
        tiles.append((" VAC 99.9% ", "bold black on green"))

    # 5. TURBINES / GRID SYNC
    if grid["any_connected"]:
        if grid["compliance_pct"] > 110.0:
            tiles.append((f" GRID {grid['compliance_pct']:.0f}% ", "bold white on red"))
        elif grid["compliance_pct"] < 90.0:
            tiles.append((f" GRID {grid['compliance_pct']:.0f}% ", "bold black on yellow"))
        else:
            tiles.append((f" GRID {grid['compliance_pct']:.0f}% ", "bold black on green"))
    else:
        tiles.append((" GRID OPEN ", "bold black on yellow"))

    # 6. RESISTOR BANKS
    if grid["res_max_temp"] >= 380.0:
        tiles.append((" RES HOT! ", "bold white on red"))
    elif grid["res_mw"] > 2.0:
        tiles.append((f" RES {grid['res_mw']:.0f}MW ", "bold black on yellow"))
    else:
        tiles.append((" RES 0MW ", "bold black on green"))

    # 7. INTERNAL POWER
    if pwr["batt_kw"] > 0.5:
        tiles.append((" ON BATT! ", "bold white on red"))
    elif pwr["emg_gen_kw"] > 0.5:
        tiles.append((" BACKUP GEN ", "bold black on yellow"))
    elif pwr["external_kw"] > 0.5:
        tiles.append((" EXT PWR ", "bold black on yellow"))
    else:
        tiles.append((" INT TURB ", "bold black on green"))

    # 8. NN-MPC STATUS
    if mpc_plan is not None:
        nn = mpc_plan["nn_status"]
        m_mode = mpc_plan.get("mode", "grid")
        if m_mode == "recovery":
            tiles.append((f" MPC RECOV {nn['blend_pct']}% ", "bold black on cyan"))
        elif m_mode == "standby":
            tiles.append((f" NN STBY {nn['blend_pct']}% ", "bold white on blue"))
        else:
            tiles.append((f" NN-MPC {nn['blend_pct']}% ", "bold black on cyan"))

    row = Text()
    for i, (lbl, st) in enumerate(tiles):
        if i > 0:
            row.append(" ")
        row.append(lbl, style=st)
    return Panel(row, title="[bold dim]ANNUNCIATOR PANEL[/bold dim]", border_style="bright_black", box=box.SQUARE, padding=(0, 1))


def build_compact_synoptic(analysis: dict[str, Any]) -> Panel:
    """Sinottico compatto in tempo reale dell'impianto PWR (Core -> Loop A/B/C -> Rete / Condensatore)."""
    core = analysis["core"]
    cond = analysis["condenser"]
    grid = analysis["grid"]

    lines = Text()

    # Linea superiore: CORE <==> PRESSURIZER (tarata per rientrare bene anche in 80 colonne)
    t_st = _color_range(core["temp"], core["temp_op"] - 20, core["temp_op"] + 15, high_crit=core["temp_max"] - 35)
    p_st = _color_range(core["press"], core["press_op"] - 10, core["press_op"] + 18, high_crit=220)
    lines.append("╔CORE╗ ", style="bold cyan")
    lines.append(f"{core['temp']:5.1f}°C ", style=t_st)
    lines.append(f"{core['press']:5.1f}b ", style=p_st)
    lines.append(f"R:{core['rods']:3.0f}% ", style="bold white")
    lines.append("═► ", style="bold cyan" if core["prz_press"] > 10 else "dim")
    lines.append("[PZR] ", style="bold cyan")
    lines.append(f"F:{core['prz_fill']:2.0f}% ", style=_color_range(core["prz_fill"], 40, 78))
    lines.append("H:", style="dim")
    lines.append("ON " if core["prz_heaters"] else "OFF ", style="bold green" if core["prz_heaters"] else "dim")
    lines.append_text(_valve_chip("Vnt", core["prz_vent"]))
    lines.append(" ")
    lines.append_text(_valve_chip("Spr", core["prz_spray"]))
    lines.append(" ")
    lines.append_text(_valve_chip("CV", core["core_vent"]))
    lines.append("\n")

    # 3 Linee dei Loop A/B/C
    for lp in analysis["loops"]:
        pref = lp.get("scada_prefix", str(lp["num"]))
        if not lp["installed"]:
            lines.append(f"├─L{lp['num']}({pref}) ", style="dim")
            lines.append("┄┄┄┄┄┄┄┄┄┄┄ [ NON INSTALLATO ] ┄┄┄┄┄┄┄┄┄┄┄\n", style="dim")
            continue

        if lp["in_maintenance"]:
            pipe_st = "magenta"
            arrow = "╳►"
        elif lp["prim_pump"] > 0.5:
            pipe_st = "bold cyan"
            arrow = "═►"
        else:
            pipe_st = "dim"
            arrow = "─►"

        lines.append(f"├─L{lp['num']}({pref}) ", style="bold magenta" if lp["in_maintenance"] else "bold cyan")
        lines.append_text(_valve_chip(f"{pref}1", lp["v_core_in"]))
        lines.append_text(_valve_chip(f"{pref}2", lp["v_core_out"]))
        lines.append(f" P{lp['prim_pump']:2.0f}%{arrow}", style=pipe_st)

        # STG
        stg_p_st = _color_range(lp["sec_press"], 0.0, 82.0, high_crit=105.0)
        stg_h_st = _color_range(lp["fill_pct"], 40.0, 78.0, low_crit=25.0)
        lines.append("[STG ", style="bold blue")
        lines.append(f"{lp['sec_press']:4.1f}b ", style=stg_p_st)
        lines.append(f"{lp['fill_pct']:2.0f}%", style=stg_h_st)
        lines.append("] ", style="bold blue")

        # Flusso verso Turbina / Bypass
        lines.append_text(_valve_chip("M", lp["mscv"], show_pct=True))
        lines.append(" ")
        lines.append_text(_valve_chip("B", lp["bypass"], show_pct=True))
        steam_arrow = "═►" if lp["mscv"] > 0.5 else "─►"
        lines.append(steam_arrow, style="bold yellow" if lp["mscv"] > 0.5 else "dim")

        # Turbina & Breaker
        if lp["in_maintenance"]:
            lines.append("[MANUT. ISOL.]", style="bold magenta")
        else:
            rpm_st = "bold green" if 3055 <= lp["rpm"] <= 3065 else ("bold yellow" if lp["rpm"] > 100 else "dim")
            lines.append("[", style="white")
            lines.append(f"{lp['rpm']:4.0f}", style=rpm_st)
            lines.append(f" {lp['gen_kw'] / 1000.0:4.1f}MW]", style="bold green" if lp["connected"] else "dim")
            if lp["connected"]:
                lines.append("■SYNC", style="bold green")
            else:
                lines.append("□OPEN", style="bold red" if lp["rpm"] > 100 else "dim")
        lines.append("\n")

    # Linea inferiore: CONDENSATORE <== EJECTOR / RETENTION TANK + RESISTOR BANKS
    v_st = "bold green" if cond["vac_pct"] >= 99.0 and cond["press"] <= 0.2 else "bold yellow"
    lines.append("╚COND╝ ", style="bold blue")
    lines.append(f"{cond['vac_pct']:4.1f}%/{cond['press']:.2f}b ", style=v_st)
    lines.append(f"{cond['temp']:4.1f}° ", style=_color_range(cond["temp"], 18.0, 45.0))
    lines.append(f"CP:{cond['pump_spd']:2.0f}% ", style="cyan" if cond["pump_on"] else "dim")
    lines.append("◄═[EJ:", style="blue")
    lines.append(f"{cond['vac_mode'][:2]}", style="bold green" if cond["vac_mode"] == "OPERATIONAL" else "bold yellow")
    lines.append(" ")
    lines.append_text(_valve_chip("S", cond["smsi"]))
    lines.append_text(_valve_chip("O", cond["omsi"]))
    lines.append(" ")
    crv_st = "bold white on red" if (cond["vac_on"] and cond["ret_valve"] > 1.0) else _valve_style(cond["ret_valve"])
    lines.append(f"C:{cond['ret_valve']:.0f}%", style=crv_st)
    lines.append(f" R:{cond['ret_pct']:.0f}%]", style=_color_range(cond["ret_pct"], 15.0, 78.0, high_crit=92.0))
    lines.append(" ", style="dim")
    res_st = "bold red" if grid["res_max_temp"] >= 380 else ("bold yellow" if grid["res_mw"] > 2.0 else "green")
    lines.append(f"RES:{grid['res_mw']:.1f}MW", style=res_st)

    return Panel(
        lines,
        title="[bold cyan]SINOTTICO IMPIANTO LIVE  (●=100% ◐=Parz ○=0%  |  [D] Sinottici Estesi)[/bold cyan]",
        border_style="bright_blue",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def build_mpc_panel(mpc_plan: dict[str, Any] | None) -> Panel | None:
    """Costruisce il riquadro MPC + Rete Neurale (sempre visibile: Produzione, Recupero o Standby)."""
    if mpc_plan is None:
        return None

    mode = mpc_plan.get("mode", "grid")
    nn = mpc_plan["nn_status"]
    mpc_txt = Text()

    if mode == "standby" or not mpc_plan.get("loops"):
        mpc_txt.append("Stato MPC: ", style="bold blue")
        mpc_txt.append(
            "STANDBY (procedura Core / emergenza / tutti i loop in manutenzione — pesi Rete Neurale conservati su disco)\n",
            style="white",
        )
        title = "[bold blue]RETE NEURALE & MPC [STANDBY — MEMORIA ATTIVA][/bold blue]"
        border = "blue"
    else:
        moves: list[str] = []
        if abs(mpc_plan["d_rods"]) >= 0.5:
            moves.append(fmt_step("Rods", mpc_plan["rods_curr"], mpc_plan["d_rods"])[0])

        hold_mw_tot = 0.0
        best_mw_tot = 0.0
        hold_loop_strs: list[str] = []
        best_loop_strs: list[str] = []

        for lplan in mpc_plan["loops"]:
            ln = lplan["loop_num"]
            curr = lplan["curr"]
            act = lplan["act"]
            l_moves = []
            if abs(act["d_prim"]) >= 0.5:
                l_moves.append(fmt_step("Prim", curr["prim"], act["d_prim"])[0])
            if abs(act["d_sec"]) >= 0.5:
                l_moves.append(fmt_step("Sec", curr["sec"], act["d_sec"])[0])
            if abs(act["d_mscv"]) >= 0.5:
                l_moves.append(fmt_step("MSCV", curr["mscv"], act["d_mscv"])[0])
            if abs(act["d_byp"]) >= 0.5:
                l_moves.append(fmt_step("Byp", curr["byp"], act["d_byp"])[0])
            if l_moves:
                moves.append(f"L{ln}: " + ", ".join(l_moves))

            hp = lplan["hold_pred"]
            bp = lplan["best_pred"]
            hold_mw_tot += hp["mw"]
            best_mw_tot += bp["mw"]
            hold_loop_strs.append(f"L{ln} {hp['sec_press']:.0f}b/{hp['fill_pct']:.0f}%")
            best_loop_strs.append(f"L{ln} {bp['sec_press']:.0f}b/{bp['fill_pct']:.0f}%")

        if moves:
            mpc_txt.append("Manovra coordinata: ", style="bold cyan" if mode == "grid" else "bold yellow")
            mpc_txt.append("  |  ".join(moves) + "\n", style="bold white")
        else:
            mpc_txt.append("Manovra coordinata: ", style="bold green")
            hold_msg = (
                "HOLD (convergenza ottimale in produzione)\n"
                if mode == "grid"
                else "HOLD (Core & STG pronti per accelerazione / risincronizzazione turbina)\n"
            )
            mpc_txt.append(hold_msg, style="green")

        h_core = mpc_plan["loops"][0]["hold_pred"]["core_temp"]
        b_core = mpc_plan["loops"][0]["best_pred"]["core_temp"]

        if mode == "grid":
            dem = mpc_plan["demand_mw"]
            h_pct = (hold_mw_tot / dem * 100.0) if dem > 0 else 0.0
            b_pct = (best_mw_tot / dem * 100.0) if dem > 0 else 0.0
            mpc_txt.append("  Senza manovre (+60s): ", style="dim")
            mpc_txt.append(
                f"Core ~{h_core:.0f}°C  |  {' '.join(hold_loop_strs)}  |  {hold_mw_tot:.1f} MW ({h_pct:.0f}%)\n",
                style="dim white",
            )
            mpc_txt.append("  Con Piano MPC (+60s): ", style="bold green")
            mpc_txt.append(
                f"Core ~{b_core:.0f}°C  |  {' '.join(best_loop_strs)}  |  {best_mw_tot:.1f} MW ({b_pct:.0f}%)\n",
                style="green",
            )
            title = "[bold cyan]PIANO COORDINATO MPC + RETE NEURALE [PRODUZIONE RETE +60s][/bold cyan]"
            border = "cyan"
        else:
            mpc_txt.append("  Senza manovre (+60s): ", style="dim")
            mpc_txt.append(
                f"Core ~{h_core:.0f}°C  |  {' '.join(hold_loop_strs)}  |  [Turbine scollegate -> target STG ~68b / 55% H2O]\n",
                style="dim white",
            )
            mpc_txt.append("  Con Piano MPC (+60s): ", style="bold yellow")
            mpc_txt.append(
                f"Core ~{b_core:.0f}°C  |  {' '.join(best_loop_strs)}  |  [Pronto per ammissione MSCV & Sync]\n",
                style="yellow",
            )
            title = "[bold yellow]PIANO COORDINATO MPC + RETE NEURALE [RECUPERO / PREPARAZIONE SYNC +60s][/bold yellow]"
            border = "yellow"

    if nn["blend_pct"] > 0:
        nn_info = (
            f"Rete Neurale Residua: ATTIVA (blend {nn['blend_pct']}% | {nn['samples']} transizioni | "
            f"{nn['train_steps']} step Adam | MAE ±{nn['mae_temp']:.1f}°C, ±{nn['mae_press']:.1f}b, ±{nn['mae_mw']:.1f} MW)"
        )
    else:
        nn_info = (
            f"Rete Neurale Residua: raccolta dati ({nn['samples']}/6 transizioni per attivazione, base fisica attiva)"
        )
    mpc_txt.append("  " + nn_info, style="dim cyan")

    return Panel(mpc_txt, title=title, border_style=border, box=box.ROUNDED, padding=(0, 1))


def build_header_panel(
    analysis: dict[str, Any],
    valid_vars: int,
    missing_vars: list[str],
    view_mode: str,
) -> Panel:
    meta = analysis["meta"]
    core = analysis["core"]
    header_text = Text()
    header_text.append(" SCADA-DCS // NUCLEARES UNIT-1 ", style="bold white on blue")
    header_text.append(f"  G{meta['day']} {meta['time']} ", style="bold cyan")
    if meta["sim_speed"] <= 0.0:
        header_text.append(" PAUSA ", style="bold black on yellow")
    else:
        header_text.append(f" x{meta['sim_speed']:.0f} ", style="bold black on green")
    op_mode = core.get("op_mode", "NOMINAL")
    op_style = "bold black on green" if op_mode == "NOMINAL" else ("bold black on yellow" if op_mode == "SHUTDOWN" else "bold white on red")
    header_text.append(" ")
    header_text.append(f" {op_mode} ", style=op_style)
    if analysis["core_mode"] == "shutdown":
        header_text.append(" [SPEGN.CORE]", style="bold black on yellow")
    elif analysis["core_mode"] == "startup":
        header_text.append(" [ACC.CORE]", style="bold black on cyan")
    if analysis["maintenance_loops"]:
        m_list = ",".join(f"L{n}" for n in analysis["maintenance_loops"])
        header_text.append(f" [MANUT:{m_list}]", style="bold white on magenta")
    view_lbl = {"full": "PLANCIA+SINOTTICO", "synoptic": "SINOTTICI ESTESI", "compact": "PLANCIA COMPATTA"}.get(view_mode, view_mode)
    header_text.append(f"  |  Vista: {view_lbl}  |  {meta['version']} ({valid_vars} var)", style="dim")
    if missing_vars:
        header_text.append(f" | -{len(missing_vars)}", style="yellow")
    return Panel(header_text, box=box.HEAVY_HEAD, border_style="bright_blue", padding=(0, 1))


def build_full_synoptic_dashboard(
    analysis: dict[str, Any],
    valid_vars: int,
    missing_vars: list[str],
    refresh_s: float,
) -> Group:
    """Modalità dedicata SINOTTICI ESTESI (4 quadri SCADA + annunciatori + barra priorità P1)."""
    core = analysis["core"]
    cond = analysis["condenser"]
    grid = analysis["grid"]
    pwr = analysis["power"]

    renderables: list[Any] = [
        build_header_panel(analysis, valid_vars, missing_vars, "synoptic"),
        build_annunciator_wall(analysis),
    ]

    # Barra rapida P1 in testa così l'operatore non perde mai un'emergenza mentre guarda i sinottici
    master = analysis["master_checklist"]
    if master:
        top = master[0]
        p1_txt = Text("PRIORITÀ #1: ", style="bold white")
        p1_txt.append(f" {top['badge']} ", style=top["style"])
        p1_txt.append(f" {top['text']}", style="bold white")
        if len(master) > 1:
            p1_txt.append(f"  (+{len(master) - 1} altre in vista [D] Plancia)", style="dim")
        bdr = "bold red" if top["prio"] == "P1-EMERG" else "yellow"
        renderables.append(Panel(p1_txt, border_style=bdr, box=box.ROUNDED, padding=(0, 1)))

    # --- QUADRO 1: SINOTTICO CIRCUITO PRIMARIO & PRESSURIZER (2 pannelli perfettamente allineati) ---
    t_st = _color_range(core["temp"], core["temp_op"] - 20, core["temp_op"] + 15, high_crit=core["temp_max"] - 35)
    p_st = _color_range(core["press"], core["press_op"] - 10, core["press_op"] + 18, high_crit=220)
    sc_st = "bold red" if (core["temp"] > 120 and core["subcooling"] < 8) else ("bold yellow" if (core["temp"] > 120 and core["subcooling"] < 20) else "bold green")

    p1_core = Text()
    p1_core.append("Temp: ", style="cyan")
    p1_core.append(f"{core['temp']:5.1f}°C ", style=t_st)
    p1_core.append_text(render_bar(core["temp"], core["temp_max"], 10, t_st, core["temp_op"]))
    p1_core.append(f" (tgt {core['temp_op']:.0f}°)\n", style="dim")
    p1_core.append("Pres: ", style="cyan")
    p1_core.append(f"{core['press']:5.1f} b ", style=p_st)
    p1_core.append("SubC: ", style="dim")
    p1_core.append(f"{core['subcooling']:+5.1f}°C ", style=sc_st)
    p1_core.append(f"(Tsat {core['t_sat']:.0f}°)\n", style="dim")
    p1_core.append("Rods: ", style="cyan")
    p1_core.append(f"{core['rods']:5.1f}%  ", style="bold white")
    p1_core.append_text(render_bar(core["rods"], 100.0, 10, "magenta"))
    p1_core.append(f" Crit:{core['crit']:+5.2f}\n", style="white")
    p1_core.append("Prim: ", style="cyan")
    p1_core.append(f"{core['primary_lvl']:5.1f}%  ", style=_color_range(core["primary_lvl"], 75, 100, low_crit=60))
    p1_core.append("Vap:", style="dim")
    p1_core.append("SI! " if core["steam"] else "NO  ", style="bold red" if core["steam"] else "bold green")
    p1_core.append_text(_valve_chip("CV", core["core_vent"], show_pct=True))
    p1_core.append("\nInt:  ", style="cyan")
    p1_core.append(f"{core['integrity']:3.0f}%  ", style=_color_range(core["integrity"], 90, 100, low_crit=50))
    p1_core.append(f"Usura:{core['wear']:2.0f}%  Fuel:{core['fuel_avg']:2.0f}%", style="dim")

    p1_prz = Text()
    p1_prz.append("Pres: ", style="cyan")
    p1_prz.append(f"{core['prz_press']:5.1f} b ", style=p_st)
    p1_prz.append_text(render_bar(core["prz_press"], 220.0, 10, p_st, core["prz_press_op"]))
    p1_prz.append(f" ({core['prz_press_op']:.0f}b)\n", style="dim")
    p1_prz.append("Temp: ", style="cyan")
    p1_prz.append(f"{core['prz_temp']:5.1f}°C  ", style="white")
    p1_prz.append("Fill: ", style="dim")
    p1_prz.append(f"{core['prz_fill']:3.0f}% ", style=_color_range(core["prz_fill"], 40, 78))
    p1_prz.append_text(render_bar(core["prz_fill"], 100.0, 6, _color_range(core["prz_fill"], 40, 78), 58.0))
    p1_prz.append("\nHeat: ", style="cyan")
    p1_prz.append("ON  " if core["prz_heaters"] else "OFF ", style="bold green" if core["prz_heaters"] else "yellow")
    p1_prz.append(" | Integrità: ", style="dim")
    p1_prz.append(f"{core['prz_integrity']:3.0f}%\n", style=_color_range(core["prz_integrity"], 90, 100, low_crit=50))
    p1_prz.append("Valv: ", style="cyan")
    p1_prz.append_text(_valve_chip("Vent", core["prz_vent"], show_pct=True))
    p1_prz.append(" ")
    p1_prz.append_text(_valve_chip("Spray", core["prz_spray"], show_pct=True))
    p1_prz.append(" ")
    p1_prz.append_text(_valve_chip("Relief", core["prz_relief"], show_pct=True))
    p1_prz.append("\nLink: ", style="dim")
    p1_prz.append("CORE ◄═══► PRESSURIZER", style="bold cyan")

    # --- QUADRO 2: SINOTTICO LOOP SECONDARI A/B/C (VALVOLE, STG, TURBINE) ---
    p2 = Text()
    for idx_l, lp in enumerate(analysis["loops"]):
        pref = lp.get("scada_prefix", str(lp["num"]))
        if idx_l > 0:
            p2.append("\n")
        if not lp["installed"]:
            p2.append(f"  LOOP {lp['num']} ({pref}): [ NON INSTALLATO ]", style="dim")
            continue

        hdr_st = "bold magenta" if lp["in_maintenance"] else ("bold green" if lp["connected"] else "bold cyan")
        st_lbl = "MANUT." if lp["in_maintenance"] else ("SYNC" if lp["connected"] else ("AVVIO" if lp["rpm"] > 100 else "STBY"))
        p2.append(f"  L{lp['num']}({pref}) [{st_lbl}] ", style=hdr_st)
        p2.append_text(_valve_chip(f"{pref}1", lp["v_core_in"]))
        p2.append(" ")
        p2.append_text(_valve_chip(f"{pref}2", lp["v_core_out"]))
        p2.append(" ")
        p2.append_text(_valve_chip(f"{pref}3", lp["v_feed"]))
        p2.append(" ")
        p2.append_text(_valve_chip(f"{pref}4", lp["mscv"], show_pct=True))
        p2.append(" ")
        p2.append_text(_valve_chip(f"{pref}5", lp["v_cond_in"]))
        p2.append(" ")
        p2.append_text(_valve_chip(f"{pref}6", lp["v_cond_out"]))
        p2.append(" ")
        p2.append_text(_valve_chip("Byp", lp["bypass"], show_pct=True))
        p2.append(" ")
        p2.append_text(_valve_chip("Drn", lp["drain_pct"]))
        p2.append("\n")

        p2.append(f"   P:{lp['prim_pump']:3.0f}% ═► [STG {lp['sec_temp']:3.0f}° {lp['sec_press']:4.1f}b | H2O ", style="cyan")
        h_st = _color_range(lp["fill_pct"], 40.0, 78.0, low_crit=25.0)
        p2.append_text(render_bar(lp["fill_pct"], 100.0, 8, h_st, 55.0))
        p2.append(f" {lp['fill_pct']:2.0f}% ", style=h_st)
        p2.append_text(render_balance_meter(lp["inlet"], lp["outlet"], width=5))
        p2.append(f"] S:{lp['sec_pump']:3.0f}%\n", style="cyan")

        trq_st = "bold red" if lp["torque"] > 105 else ("bold yellow" if lp["torque"] > 95 else "white")
        brk_txt = "[■ CLOSED]" if lp["connected"] else "[□ OPEN]"
        brk_st = "bold green" if lp["connected"] else "bold red"
        p2.append("   ═► [TURB ", style="yellow" if lp["rpm"] > 10 else "dim")
        p2.append(f"{lp['rpm']:4.0f}RPM Tq:{lp['torque']:2.0f}% {lp['turb_temp']:3.0f}°", style=trq_st)
        p2.append("] ═► [GEN ", style="yellow" if lp["rpm"] > 10 else "dim")
        p2.append(f"{lp['gen_kw'] / 1000.0:4.1f}MW {lp['gen_v'] / 1000.0:4.1f}kV {lp['gen_hz']:4.1f}Hz", style="bold green" if lp["connected"] else "white")
        p2.append("] ", style="dim")
        p2.append(brk_txt, style=brk_st)

    # --- QUADRO 3: SINOTTICO CONDENSATORE & STEAM JET EJECTOR ---
    p3 = Text()
    v_st = "bold green" if cond["vac_pct"] >= 99.0 and cond["press"] <= 0.2 else "bold yellow"
    p3.append("  Vuoto: ", style="cyan")
    p3.append(f"{cond['vac_pct']:5.1f}% ", style=v_st)
    p3.append_text(render_bar(cond["vac_pct"], 100.0, 10, v_st, 99.9))
    p3.append(f" ({cond['press']:.2f} bar)  |  Temp: ", style="white")
    p3.append(f"{cond['temp']:.1f}°C\n", style=_color_range(cond["temp"], 18, 45))

    p3.append("  Acqua: ", style="cyan")
    p3.append(f"{cond['vol_pct']:5.1f}% ", style=_color_range(cond["vol_pct"], 15, 85))
    p3.append_text(render_bar(cond["vol_pct"], 100.0, 10, _color_range(cond["vol_pct"], 15, 85), 50.0))
    p3.append("  Flussi: ", style="dim")
    p3.append_text(render_balance_meter(cond["flow_in"], cond["flow_out"], width=7, left_lbl="C", right_lbl="E"))
    p3.append(f" ({cond['flow_in']:.0f}/{cond['flow_out']:.0f})\n", style="dim")

    p3.append("  CoolPump: ", style="cyan")
    p3.append(f"{'ON' if cond['pump_on'] else 'OFF'} {cond['pump_spd']:.0f}%  ", style="bold green" if cond["pump_on"] else "bold red")
    p3.append("VacPump: ", style="cyan")
    p3.append(f"{'ON' if cond['vac_on'] else 'OFF'} [{cond['vac_mode']}]\n", style="bold green" if cond["vac_mode"] == "OPERATIONAL" else "bold yellow")

    p3.append("  Valvole: ", style="cyan")
    p3.append_text(_valve_chip("SMSI", cond["smsi"], show_pct=True))
    p3.append(" ")
    p3.append_text(_valve_chip("OMSI", cond["omsi"], show_pct=True))
    p3.append(" ")
    crv_st = "bold white on red" if (cond["vac_on"] and cond["ret_valve"] > 1.0) else _valve_style(cond["ret_valve"])
    p3.append(f"CRV:{cond['ret_valve']:.0f}%", style=crv_st)
    p3.append(" ")
    p3.append_text(_valve_chip("Rel", cond["vac_relief"], show_pct=True))
    p3.append(" ")
    p3.append_text(_valve_chip("RVnt", cond["ret_vent"]))
    p3.append("\n")

    ret_st = _color_range(cond["ret_pct"], 15.0, 78.0, high_crit=92.0)
    p3.append("  Ret.Tank: ", style="cyan")
    p3.append(f"{cond['ret_pct']:4.0f}% ", style=ret_st)
    p3.append_text(render_bar(cond["ret_pct"], 100.0, 10, ret_st, 50.0))
    p3.append(f" ({cond['ret_vol']:.0f}/2000 L)", style="dim")

    # --- QUADRO 4: QUADRO ELETTRICO, RESISTOR BANKS & AUTOCONSUMO ---
    p4 = Text()
    c_st = _color_range(grid["compliance_pct"], 90.0, 110.0, high_crit=110.01) if grid["any_connected"] else "bold yellow"
    p4.append("  BUS RETE: ", style="bold cyan")
    p4.append(f"Lordo {grid['gen_mw']:.1f} MW ─► ", style="white")
    p4.append(f"Netto {grid['net_mw']:.1f} / {grid['demand_mw']:.1f} MW ", style=c_st)
    if grid["any_connected"] and grid["demand_mw"] > 0:
        p4.append_text(render_bar(grid["compliance_pct"], 120.0, 10, c_st, 100.0))
        p4.append(f" {grid['compliance_pct']:.0f}%\n", style=c_st)
    else:
        p4.append("[SCONNESSA]\n", style="bold yellow")

    p4.append("  RESISTOR: ", style="cyan")
    p4.append(f"{'ON' if grid['res_main'] else 'OFF'} ", style="bold green" if grid["res_main"] else "dim")
    p4.append(f"Diss:{grid['res_mw']:.1f}/{grid['res_cap_mw']:.0f}MW (Soglia {grid['res_divert_from']:.1f}MW)\n", style="white")
    p4.append("  Banchi:   ", style="cyan")
    for b in grid.get("res_banks", []):
        if not b["installed"]:
            p4.append(f"[B{b['idx']}:N/I] ", style="dim")
        else:
            bt_st = "bold white on red" if b["temp"] >= 380 else ("bold yellow" if b["temp"] >= 250 else ("bold green" if b["on"] else "dim"))
            p4.append(f"[B{b['idx']}:{'ON' if b['on'] else 'OF'} {b['temp']:.0f}°C] ", style=bt_st)
    p4.append("\n")

    p4.append("  INTERNA:  ", style="cyan")
    p4.append(f"Turb:{pwr['turbine_kw']:.0f}kW ", style="bold green" if pwr["turbine_kw"] > 0.5 else "dim")
    p4.append(f"Ext:{pwr['external_kw']:.0f}kW ", style="bold yellow" if pwr["external_kw"] > 0.5 else "dim")
    p4.append(f"Bkp:{pwr['emg_gen_kw']:.0f}kW ", style="bold yellow" if pwr["emg_gen_kw"] > 0.5 else "dim")
    p4.append(f"Batt:{pwr['batt_kw']:.0f}kW\n", style="bold white on red" if pwr["batt_kw"] > 0.5 else "dim")
    p4.append("  BACKUP:   ", style="cyan")
    p4.append(f"Gen1 [{pwr['gen1_mode']}] {pwr['gen1_fuel']:.0f}L   |   Gen2 [{pwr['gen2_mode']}] {pwr['gen2_fuel']:.0f}L", style="white")

    renderables.append(
        Columns(
            [
                Panel(p1_core, title="[bold cyan]SINOTTICO 1A — REATTORE (CORE)[/bold cyan]", border_style="cyan", box=box.ROUNDED, padding=(0, 1)),
                Panel(p1_prz, title="[bold cyan]SINOTTICO 1B — PRESSURIZER[/bold cyan]", border_style="cyan", box=box.ROUNDED, padding=(0, 1)),
            ],
            equal=True,
            expand=True,
        )
    )
    renderables.append(Panel(p2, title="[bold blue]SINOTTICO 2 — LOOP A/B/C (1:In 2:Out 3:Feed 4:MSCV 5:CIn 6:COut)[/bold blue]", border_style="blue", box=box.ROUNDED, padding=(0, 1)))
    renderables.append(
        Columns(
            [
                Panel(p3, title="[bold cyan]SINOTTICO 3 — CONDENSATORE & VUOTO[/bold cyan]", border_style="cyan", box=box.ROUNDED, padding=(0, 1)),
                Panel(p4, title="[bold cyan]SINOTTICO 4 — QUADRO ELETTRICO & BUSBAR[/bold cyan]", border_style="cyan", box=box.ROUNDED, padding=(0, 1)),
            ],
            equal=True,
            expand=True,
        )
    )

    mpc_panel = build_mpc_panel(analysis.get("mpc_plan"))
    if mpc_panel is not None:
        renderables.append(mpc_panel)

    renderables.append(
        Text(
            f"  Tasti: [D] Cambia Vista (Sinottici/Plancia) | [1][2][3] Manut. Loop | [S] Spegn. Core | [A] Accens. Core | [Q] Esci | {refresh_s:.1f}s",
            style="dim",
        )
    )
    return Group(*renderables)


def build_dashboard(
    analysis: dict[str, Any],
    valid_vars: int,
    missing_vars: list[str],
    refresh_s: float,
    view_mode: str = "full",
) -> Group:
    if view_mode == "synoptic":
        return build_full_synoptic_dashboard(analysis, valid_vars, missing_vars, refresh_s)

    core = analysis["core"]
    cond = analysis["condenser"]
    grid = analysis["grid"]
    pwr = analysis["power"]

    renderables: list[Any] = [
        build_header_panel(analysis, valid_vars, missing_vars, view_mode),
        build_annunciator_wall(analysis),
    ]

    # Banner allarmi attivi in-game (non chimici e non silenziati da manutenzione)
    if analysis["alarms"]:
        alarm_txt = Text(" ALLARMI IMPIANTO ", style="bold white on red")
        alarm_txt.append("  " + " | ".join(analysis["alarms"]), style="bold red")
        renderables.append(Panel(alarm_txt, border_style="red", box=box.HEAVY, padding=(0, 1)))

    # --- TELEMETRIA TOP (2 COLONNE CON BARRE SCADA) ---
    core_tbl = Table.grid(padding=(0, 1))
    core_tbl.add_column(style="cyan", no_wrap=True)
    core_tbl.add_column()
    t_style = _color_range(core["temp"], core["temp_op"] - 20, core["temp_op"] + 15, high_crit=core["temp_max"] - 35)
    p_style = _color_range(core["press"], core["press_op"] - 10, core["press_op"] + 18, high_crit=220)
    sc_style = "bold red" if (core["temp"] > 120 and core["subcooling"] < 8) else ("bold yellow" if (core["temp"] > 120 and core["subcooling"] < 20) else "bold green")

    core_row = Text.assemble((f"{core['temp']:5.1f}°C ", t_style))
    core_row.append_text(render_bar(core["temp"], core["temp_max"], 8, t_style, core["temp_op"]))
    core_row.append(f" tgt {core['temp_op']:.0f}° Crit {core['crit']:+.1f}", style="dim")
    core_tbl.add_row("Core Temp:", core_row)

    pres_row = Text.assemble((f"{core['press']:5.1f} b ", p_style))
    pres_row.append_text(render_bar(core["press"], 220.0, 8, p_style, core["press_op"]))
    pres_row.append(" SubC ", style="dim")
    pres_row.append(f"{core['subcooling']:+.0f}°", style=sc_style)
    pres_row.append(" Vap:", style="dim")
    pres_row.append("SI!" if core["steam"] else "NO", style="bold red" if core["steam"] else "green")
    core_tbl.add_row("Pressione:", pres_row)

    rods_row = Text.assemble((f"Rods {core['rods']:3.0f}% ", "bold white"))
    rods_row.append_text(render_bar(core["rods"], 100.0, 8, "magenta"))
    rods_row.append(f" Prim {core['primary_lvl']:.0f}% | Int {core['integrity']:.0f}%", style="dim")
    core_tbl.add_row("Barre/Prim:", rods_row)

    htr_str = "[bold green]ON[/bold green]" if core["prz_heaters"] else "[yellow]OFF[/yellow]"
    vent_str = f" [bold yellow]Vnt:{core['prz_vent']:.0f}%[/bold yellow]" if core["prz_vent"] > 0 else ""
    spr_str = f" [bold cyan]Spr:{core['prz_spray']:.0f}%[/bold cyan]" if core["prz_spray"] > 0 else ""
    core_tbl.add_row(
        "Pressurizer:",
        f"T {core['prz_temp']:.0f}°C | Fill {core['prz_fill']:.0f}% | Htr {htr_str}{vent_str}{spr_str}",
    )

    # Colonna destra: Condensatore + Rete + Alimentazione
    right_tbl = Table.grid(padding=(0, 1))
    right_tbl.add_column(style="cyan", no_wrap=True)
    right_tbl.add_column()
    v_style = "bold green" if cond["vac_pct"] >= 99.0 and cond["press"] <= 0.2 else "bold yellow"
    cond_row = Text.assemble((f"{cond['vac_pct']:4.1f}% ", v_style))
    cond_row.append_text(render_bar(cond["vac_pct"], 100.0, 8, v_style, 99.9))
    cond_row.append(f" {cond['press']:.2f}b | {cond['temp']:.1f}°C CP:{cond['pump_spd']:.0f}%", style="white")
    right_tbl.add_row("Condens.:", cond_row)

    ej_row = Text(f"{cond['vac_mode'][:4]} SM:{cond['smsi']:.0f}% OM:{cond['omsi']:.0f}% ", style="white")
    crv_st = "bold white on red" if (cond["vac_on"] and cond["ret_valve"] > 1.0) else "dim"
    ej_row.append(f"CRV:{cond['ret_valve']:.0f}% ", style=crv_st)
    ej_row.append(f"Ret:{cond['ret_pct']:.0f}% ", style=_color_range(cond["ret_pct"], 15, 78, high_crit=92))
    ej_row.append_text(render_balance_meter(cond["flow_in"], cond["flow_out"], width=5, left_lbl="C", right_lbl="E"))
    right_tbl.add_row("Eject/Tank:", ej_row)

    if grid["demand_mw"] > 0 and grid["any_connected"]:
        c_style = _color_range(grid["compliance_pct"], 90.0, 110.0, high_crit=110.01)
        grid_line = Text.assemble(
            (f"{grid['net_mw']:.1f}/{grid['demand_mw']:.1f}MW ", c_style),
        )
        grid_line.append_text(render_bar(grid["compliance_pct"], 120.0, 8, c_style, 100.0))
        grid_line.append(f" {grid['compliance_pct']:.0f}% (L:{grid['gen_mw']:.1f})", style=c_style)
    else:
        grid_line = Text(
            f"Lordo {grid['gen_mw']:.1f} MW | Domanda {grid['demand_mw']:.1f} MW [Sconnessa]",
            style="yellow",
        )
    right_tbl.add_row("Rete Città:", grid_line)

    res_status = "ON" if grid["res_main"] else "OFF"
    res_style = "bold red" if grid["res_max_temp"] >= 380 else ("yellow" if grid["res_mw"] > 2.0 else "green")
    right_tbl.add_row(
        "Resistor B.:",
        Text(
            f"{res_status} | Diss {grid['res_mw']:.1f}/{grid['res_cap_mw']:.0f} MW | Tmax {grid['res_max_temp']:.0f}°C",
            style=res_style,
        ),
    )

    if pwr["batt_kw"] > 0.5:
        src_txt = f"[bold red]BATTERIE ({pwr['batt_kw']:.0f} kW)[/bold red]"
    elif pwr["emg_gen_kw"] > 0.5:
        src_txt = f"[bold yellow]BACKUP GEN ({pwr['emg_gen_kw']:.0f} kW)[/bold yellow]"
    elif pwr["external_kw"] > 0.5:
        src_txt = f"[yellow]ESTERNA ({pwr['external_kw']:.0f} kW)[/yellow]"
    else:
        src_txt = f"[bold green]TURBINE ({pwr['turbine_kw']:.0f} kW)[/bold green]"
    right_tbl.add_row(
        "Alim. Int.:",
        f"{src_txt} | G1:{pwr['gen1_mode'][:4]}({pwr['gen1_fuel']:.0f}L) G2:{pwr['gen2_mode'][:4]}({pwr['gen2_fuel']:.0f}L)",
    )

    eff_pct = analysis["efficiency_pct"]
    if eff_pct is not None:
        eff_style = _color_range(eff_pct, 85.0, 100.0, low_crit=60.0)
        eff_label = "OTTIMALE" if eff_pct >= 92.0 else ("MIGLIORAB." if eff_pct >= 75.0 else "SPRECO")
        eff_row = Text.assemble((f"{eff_pct:.0f}% ", eff_style))
        eff_row.append_text(render_bar(eff_pct, 100.0, 8, eff_style, 92.0))
        eff_row.append(f" ({eff_label})", style=eff_style)
        core_tbl.add_row("Efficienza:", eff_row)

    ms = analysis.get("model_summary", {})
    if ms:
        eq_str = f"Rods eq ~{ms['rods_eq']:.1f}%" if ms.get("rods_eq") is not None else "Rods eq: app."
        core_tbl.add_row(
            "Prev. +45s:",
            f"Core ~[bold]{ms['proj_core_45']:.0f}°C[/bold] | {eq_str} [dim]({ms['samples']} camp.)[/dim]",
        )
        if ms.get("balanced_targets"):
            right_tbl.add_row(
                "Assetto Eq.:",
                Text(" | ".join(ms["balanced_targets"]), style="cyan"),
            )
        elif ms.get("ret_eta_min") is not None:
            right_tbl.add_row(
                "Prev. Tank:",
                Text(f"Retention Tank al 90% tra ~{ms['ret_eta_min']:.1f} min", style="yellow"),
            )

    renderables.append(
        Columns(
            [
                Panel(core_tbl, title="[bold]1. Core & Pressurizer[/bold]", border_style="cyan", box=box.ROUNDED),
                Panel(right_tbl, title="[bold]2. Condensatore, Rete & Alimentazione[/bold]", border_style="cyan", box=box.ROUNDED),
            ],
            equal=True,
            expand=True,
        )
    )

    # --- SINOTTICO COMPATTO LIVE (in vista 'full') ---
    if view_mode == "full":
        renderables.append(build_compact_synoptic(analysis))

    # --- TABELLA 3 LOOP & TURBINE (CON BILANCIAMENTO H2O <-> VAPORE) ---
    loop_tbl = Table(box=box.SIMPLE, expand=True, pad_edge=False, padding=(0, 1))
    loop_tbl.add_column("Lp", style="bold cyan", justify="left", no_wrap=True)
    loop_tbl.add_column("Stato", justify="center", no_wrap=True)
    loop_tbl.add_column("STG T/P", justify="right", no_wrap=True)
    loop_tbl.add_column("H2O/Bil", justify="right", no_wrap=True)
    loop_tbl.add_column("P/S", justify="right", no_wrap=True)
    loop_tbl.add_column("M/B", justify="right", no_wrap=True)
    loop_tbl.add_column("RPM/T", justify="right", no_wrap=True)
    loop_tbl.add_column("Gen", justify="right", no_wrap=True)

    for lp in analysis["loops"]:
        if not lp["installed"]:
            loop_tbl.add_row(
                f"L{lp['num']}",
                "[dim]N/INS[/dim]",
                "[dim]-[/dim]",
                "[dim]-[/dim]",
                "[dim]-[/dim]",
                "[dim]-[/dim]",
                "[dim]-[/dim]",
                "[dim]-[/dim]",
            )
            continue

        if lp["in_maintenance"]:
            st = "[bold magenta]MANUT[/bold magenta]"
        elif lp["connected"]:
            st = "[bold green]SYNC[/bold green]"
        elif lp["rpm"] > 100:
            st = "[bold yellow]AVVIO[/bold yellow]"
        elif lp["active"]:
            st = "[cyan]STBY[/cyan]"
        else:
            st = "[dim]OFF[/dim]"

        h2o_style = _color_range(lp["fill_pct"], 40.0, 78.0, low_crit=25.0)
        p_stg_style = _color_range(lp["sec_press"], 0.0, 82.0, high_crit=105.0)
        trq_style = "bold red" if lp["torque"] > 105 else ("yellow" if lp["torque"] > 95 else "white")

        h2o_cell = Text(f"{lp['fill_pct']:2.0f}% ", style=h2o_style)
        h2o_cell.append_text(render_balance_meter(lp["inlet"], lp["outlet"], width=3))

        gen_str = f"{lp['gen_kw'] / 1000.0:.1f}MW {lp['gen_v'] / 1000.0:.0f}kV"
        if lp["rpm"] > 100 and not lp["connected"]:
            gen_str = f"{lp['gen_v'] / 1000.0:.1f}kV {lp['gen_hz']:.0f}Hz"

        loop_tbl.add_row(
            f"L{lp['num']}",
            st,
            Text(f"{lp['sec_temp']:.0f}° {lp['sec_press']:.1f}b", style=p_stg_style),
            h2o_cell,
            f"{lp['prim_pump']:.0f}/{lp['sec_pump']:.0f}",
            f"{lp['mscv']:.0f}/{lp['bypass']:.0f}",
            Text(f"{lp['rpm']:.0f} {lp['torque']:.0f}%", style=trq_style),
            gen_str,
        )

    renderables.append(
        Panel(loop_tbl, title="[bold]3. Generatori di Vapore & Turbine (Loop A/B/C — Bilanciamento W◄─┃─►S)[/bold]", border_style="blue", box=box.ROUNDED, padding=(0, 1))
    )

    # --- CHECKLIST GENERALE PRIORITARIA (UNIFICATA: 1. STABILIZZAZIONE -> 2. MANUTENZIONE -> 3. EFFICIENZA) ---
    master = analysis["master_checklist"]
    if master:
        mc_txt = Text()
        has_emerg = any(item["prio"] == "P1-EMERG" for item in master)
        has_stab = any(item["prio"] == "P1-STAB" for item in master)
        for idx, item in enumerate(master, start=1):
            if idx > 1:
                mc_txt.append("\n")
            marker = ">> " if idx == 1 else "   "
            mc_txt.append(f"{marker}{idx}. ", style="bold white" if idx == 1 else "dim")
            mc_txt.append(f" {item['badge']} ", style=item["style"])
            mc_txt.append(" ", style="")
            text_style = (
                "bold white"
                if idx == 1 or item["prio"] == "P1-EMERG"
                else (
                    "green"
                    if item["prio"] == "P2-MPC-DONE"
                    else (
                        "bold cyan"
                        if item["prio"] in ("P2-MPC", "P2-MPC-WAIT")
                        else ("white" if item["prio"] in ("P1-STAB", "P2-MANUT") else "cyan")
                    )
                )
            )
            mc_txt.append(item["text"], style=text_style)

        border = "bold red" if has_emerg else ("yellow" if has_stab else "cyan")
        box_type = box.HEAVY if has_emerg else box.ROUNDED
        renderables.append(
            Panel(
                mc_txt,
                title="[bold white]CHECKLIST UNICA OPERATIVA  (1 Solo Modello PINN-MPC · Zero Contraddizioni)[/bold white]",
                border_style=border,
                box=box_type,
                padding=(0, 1),
            )
        )
    else:
        renderables.append(
            Panel(
                Text("TUTTI I PARAMETRI IN RANGE & EFFICIENZA OTTIMALE - IMPIANTO STABILE", style="bold green"),
                border_style="green",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    # --- PIANO COORDINATO MPC + RETE NEURALE (+60s) (SEMPRE VISIBILE: PRODUZIONE / RECUPERO / STANDBY) ---
    mpc_panel = build_mpc_panel(analysis.get("mpc_plan"))
    if mpc_panel is not None:
        renderables.append(mpc_panel)

    # --- SEZIONE CHECKLIST DETTAGLIATA MANUTENZIONE CORE (SPEGNIMENTO / ACCENSIONE) ---
    core_guide = analysis["core_guide"]
    if core_guide is not None:
        c_txt = Text()
        c_txt.append("Stato: ", style="bold white")
        c_txt.append(core_guide["status_badge"] + "\n", style=core_guide["badge_style"])
        c_txt.append("Procedura passo-passo:\n", style=f"bold {core_guide['border_style']}")
        first_pending = False
        for idx, (done, desc) in enumerate(core_guide["steps"], start=1):
            if done:
                c_txt.append(f"  [OK] {idx}. ", style="bold green")
                c_txt.append(desc + "\n", style="dim green")
            elif not first_pending:
                first_pending = True
                c_txt.append(f"  [>>] {idx}. ", style="bold yellow")
                c_txt.append(desc + "\n", style="bold white")
            else:
                c_txt.append(f"  [  ] {idx}. ", style="dim")
                c_txt.append(desc + "\n", style="dim white")
        c_txt.append("  Info: ", style="bold dim")
        c_txt.append(core_guide["extra_note"], style="dim")

        renderables.append(
            Panel(
                c_txt,
                title=f"[bold {core_guide['border_style']}]{core_guide['title']}[/bold {core_guide['border_style']}]",
                border_style=core_guide["border_style"],
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    # --- SEZIONE CHECKLIST MANUTENZIONE LOOP ---
    for guide in analysis["maintenance_guides"]:
        m_txt = Text()
        m_txt.append("Stato: ", style="bold white")
        m_txt.append(guide["status_badge"] + "\n", style=guide["badge_style"])

        if guide["comp_notes"]:
            m_txt.append("Compensazione altri loop:\n", style="bold cyan")
            for c_style, c_msg in guide["comp_notes"]:
                m_txt.append("  • ", style="cyan")
                m_txt.append(c_msg + "\n", style=c_style)

        m_txt.append("Checklist spegnimento in sicurezza:\n", style="bold magenta")
        first_pending_marked = False
        for idx, (done, desc) in enumerate(guide["steps"], start=1):
            if done:
                m_txt.append(f"  [OK] {idx}. ", style="bold green")
                m_txt.append(desc + "\n", style="dim green")
            elif not first_pending_marked:
                first_pending_marked = True
                m_txt.append(f"  [>>] {idx}. ", style="bold yellow")
                m_txt.append(desc + "\n", style="bold white")
            else:
                m_txt.append(f"  [  ] {idx}. ", style="dim")
                m_txt.append(desc + "\n", style="dim white")

        m_txt.append("  Nota: ", style="bold dim")
        m_txt.append(guide["drain_note"], style="dim")

        if analysis["silenced_alarms"]:
            m_txt.append("\n  Allarmi silenziati: ", style="dim magenta")
            m_txt.append(" | ".join(analysis["silenced_alarms"]), style="dim")

        renderables.append(
            Panel(
                m_txt,
                title=f"[bold magenta]MANUTENZIONE LOOP {guide['loop_num']} (allarmi operativi disattivati)[/bold magenta]",
                border_style="magenta",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    if analysis["ok_notes"]:
        ok_line = Text("OK: ", style="bold green")
        ok_line.append("  •  ".join(analysis["ok_notes"]), style="green")
        renderables.append(Panel(ok_line, border_style="dim green", box=box.ROUNDED, padding=(0, 1)))

    renderables.append(
        Text(
            f"  Tasti: [D] Sinottici | [1][2][3] Manut. Loop | [S] Spegn. Core | [A] Accens. Core | [Q] Esci | {refresh_s:.1f}s",
            style="dim",
        )
    )

    return Group(*renderables)


def build_offline_panel(err_msg: str, refresh_s: float) -> Panel:
    txt = Text()
    txt.append(f"Impossibile connettersi al webserver di Nucleares ({BASE_URL})\n\n", style="bold red")
    txt.append(f"Dettaglio: {err_msg}\n", style="yellow")
    txt.append("Controlla che il gioco sia aperto e il Webserver abilitato su localhost:8785.\n", style="white")
    txt.append(f"Nuovo tentativo tra {refresh_s:.1f}s... (CTRL+C per uscire)", style="dim")
    return Panel(txt, title="[bold red]SCADA-DCS // NUCLEARES UNIT-1 - OFFLINE[/bold red]", border_style="red", box=box.ROUNDED)


def parse_maint_arg(raw: str | None) -> set[int]:
    result: set[int] = set()
    if not raw:
        return result
    for token in raw.replace(";", ",").split(","):
        tok = token.strip()
        if tok in ("1", "2", "3"):
            result.add(int(tok))
    return result


VIEW_CYCLE = ("full", "synoptic", "compact")


def poll_hotkey(state: dict[str, Any]) -> tuple[bool, bool]:
    """Legge tasti non bloccanti su Windows. Ritorna (should_quit, state_changed)."""
    if msvcrt is None:
        return False, False
    changed = False
    maint: set[int] = state["maint"]
    while msvcrt.kbhit():
        ch = msvcrt.getwch()
        if ch in ("q", "Q", "\x03"):  # q o Ctrl+C
            return True, False
        if ch in ("1", "2", "3"):
            lp_num = int(ch)
            if lp_num in maint:
                maint.remove(lp_num)
            else:
                maint.add(lp_num)
            changed = True
        elif ch in ("s", "S"):
            state["core_mode"] = "normal" if state["core_mode"] == "shutdown" else "shutdown"
            changed = True
        elif ch in ("a", "A"):
            state["core_mode"] = "normal" if state["core_mode"] == "startup" else "startup"
            changed = True
        elif ch in ("d", "D"):
            cur = state.get("view_mode", "full")
            idx = VIEW_CYCLE.index(cur) if cur in VIEW_CYCLE else 0
            state["view_mode"] = VIEW_CYCLE[(idx + 1) % len(VIEW_CYCLE)]
            changed = True
    return False, changed


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Nucleares Real-Time SCADA Plant Advisor")
    parser.add_argument("--interval", type=float, default=DEFAULT_REFRESH_SECONDS, help="Intervallo di aggiornamento in secondi")
    parser.add_argument("--once", action="store_true", help="Stampa una singola schermata e termina")
    parser.add_argument(
        "--maint",
        type=str,
        default="",
        help="Loop in manutenzione all'avvio, separati da virgola (es. --maint 3 oppure --maint 2,3)",
    )
    parser.add_argument(
        "--core-mode",
        choices=("normal", "shutdown", "startup"),
        default="normal",
        help="Modalità Core all'avvio: normal, shutdown (spegnimento manutenzione), startup (accensione)",
    )
    parser.add_argument(
        "--view",
        choices=VIEW_CYCLE,
        default="compact",
        help="Vista terminale iniziale: compact (pulita), full (con mini-sinottico), synoptic (testuale)",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Avvia la plancia grafica SCADA-DCS nel browser con veri sinottici P&ID SVG (http://localhost:8790)",
    )
    parser.add_argument("--port", type=int, default=8790, help="Porta del server SCADA web (usato con --web)")
    args = parser.parse_args()

    if args.web:
        from nucleares_scada import run_scada_server

        run_scada_server(
            port=args.port,
            interval=args.interval,
            maint_loops=parse_maint_arg(args.maint),
            core_mode=args.core_mode,
            open_browser=True,
        )
        return

    app_state: dict[str, Any] = {
        "maint": parse_maint_arg(args.maint),
        "core_mode": args.core_mode,
        "view_mode": args.view,
    }
    tracker = AdaptiveTracker()
    plant_model = PlantModel()
    mpc_ctrl = HybridMPCController() if HybridMPCController is not None else None
    console = Console()

    if args.once:
        try:
            data, missing, res_json, loops_json, valves_json = fetch_plant_state()
            analysis = analyze_plant(
                data,
                res_json,
                loops_json,
                valves_json,
                app_state["maint"],
                app_state["core_mode"],
                tracker=tracker,
                model=plant_model,
                mpc=mpc_ctrl,
            )
            console.print(build_dashboard(analysis, len(data), missing, args.interval, view_mode=app_state["view_mode"]))
        except requests.exceptions.RequestException as exc:
            console.print(build_offline_panel(str(exc), args.interval))
            sys.exit(1)
        return

    try:
        with Live(
            Panel("Connessione a Nucleares in corso...", title="SCADA-DCS // NUCLEARES UNIT-1", border_style="cyan"),
            console=console,
            screen=True,
            refresh_per_second=4,
            vertical_overflow="visible",
        ) as live:
            while True:
                try:
                    data, missing, res_json, loops_json, valves_json = fetch_plant_state()
                    analysis = analyze_plant(
                        data,
                        res_json,
                        loops_json,
                        valves_json,
                        app_state["maint"],
                        app_state["core_mode"],
                        tracker=tracker,
                        model=plant_model,
                        mpc=mpc_ctrl,
                    )
                    live.update(build_dashboard(analysis, len(data), missing, args.interval, view_mode=app_state["view_mode"]))
                except requests.exceptions.RequestException as exc:
                    live.update(build_offline_panel(str(exc), args.interval))
                except Exception as exc:
                    live.update(
                        Panel(f"Errore imprevisto: {exc}", title="ERRORE", border_style="red")
                    )

                # Attesa reattiva: intercetta subito i tasti [D], [1][2][3], [S], [A] e [Q]
                deadline = time.monotonic() + max(0.1, args.interval)
                while time.monotonic() < deadline:
                    should_quit, changed = poll_hotkey(app_state)
                    if should_quit:
                        return
                    if changed:
                        break
                    time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        plant_model.save_if_due(force=True)
        if mpc_ctrl is not None:
            mpc_ctrl.save()


if __name__ == "__main__":
    main()
