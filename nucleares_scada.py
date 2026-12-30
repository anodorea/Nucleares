"""
Nucleares Graphical SCADA-DCS Web Console Server.

Avvia un server web locale (default http://localhost:8790) che legge in tempo reale
lo stato della centrale da Nucleares (http://localhost:8785) usando lo stesso motore
di analisi, PlantModel, AdaptiveTracker e HybridMPCController (Rete Neurale) di
nucleares_advisor.py, e serve una plancia grafica HMI/SCADA con sinottici P&ID SVG.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

import nucleares_advisor as adv

try:
    from nucleares_mpc import HybridMPCController
except Exception:
    HybridMPCController = None  # type: ignore[assignment,misc]

def _resolve_ui_file() -> Path:
    if getattr(sys, "frozen", False):
        bundle_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        return bundle_dir / "scada_ui.html"
    return Path(__file__).resolve().with_name("scada_ui.html")


UI_FILE = _resolve_ui_file()
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8790


class ScadaStateHub:
    """Thread-safe hub che interroga Nucleares, aggiorna MPC/NN e mantiene lo storico trend."""

    def __init__(
        self,
        interval: float = 1.0,
        maint_loops: set[int] | None = None,
        core_mode: str = "normal",
    ) -> None:
        self.interval = max(0.3, float(interval))
        self.lock = threading.Lock()
        self.maint_loops: set[int] = set(maint_loops or ())
        self.core_mode: str = core_mode if core_mode in ("normal", "shutdown", "startup") else "normal"
        self.max_power_event: bool = False
        self.linked_loops: bool = False
        self.auto_link_on_align: bool = True
        self._relink_after_align: bool = False
        self._manual_unlink: bool = False
        self._auto_linked_banner_until: float = 0.0

        self.tracker = adv.AdaptiveTracker()
        self.plant_model = adv.PlantModel()
        self.mpc_ctrl = HybridMPCController() if HybridMPCController is not None else None

        self.online: bool = False
        self.error: str = "Connessione iniziale in corso..."
        self.valid_vars: int = 0
        self.missing_vars: list[str] = []
        self.last_update_ts: float = 0.0
        self.analysis: dict[str, Any] | None = None
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=180)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._poll_lock = threading.Lock()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="NuclearesScadaPoller")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.5)
        with self.lock:
            self.plant_model.save_if_due(force=True)
            if self.mpc_ctrl is not None:
                self.mpc_ctrl.save()

    def _poll_once(self) -> None:
        with self._poll_lock:
            self._poll_once_locked()

    def _poll_once_locked(self) -> None:
        try:
            data, missing, res_json, loops_json, valves_json = adv.fetch_plant_state()
            with self.lock:
                maint_copy = set(self.maint_loops)
                core_mode_copy = self.core_mode
                analysis = adv.analyze_plant(
                    data,
                    res_json,
                    loops_json,
                    valves_json,
                    maint_copy,
                    core_mode_copy,
                    tracker=self.tracker,
                    model=self.plant_model,
                    mpc=self.mpc_ctrl,
                    max_power_event=self.max_power_event,
                    linked_loops=self.linked_loops,
                )
                al = analysis.get("loop_alignment") or {}
                al_phase = al.get("phase", "SINGLE")
                reanalyze = False
                if al_phase in ("STARTUP", "ALIGNING"):
                    self._manual_unlink = False
                    if self.auto_link_on_align:
                        self._relink_after_align = True
                if al.get("suspend_link") and self.linked_loops:
                    self._relink_after_align = True
                    self.linked_loops = False
                    self.tracker.reset_latches()
                    if self.mpc_ctrl is not None:
                        self.mpc_ctrl.force_replan()
                    reanalyze = True
                elif (
                    al_phase == "LINK_READY"
                    and not self.linked_loops
                    and not self._manual_unlink
                    and (self.auto_link_on_align or self._relink_after_align)
                ):
                    self.linked_loops = True
                    self._relink_after_align = False
                    self._auto_linked_banner_until = time.time() + 18.0
                    self.tracker.reset_latches()
                    if self.mpc_ctrl is not None:
                        self.mpc_ctrl.force_replan()
                    reanalyze = True
                if reanalyze:
                    analysis = adv.analyze_plant(
                        data,
                        res_json,
                        loops_json,
                        valves_json,
                        maint_copy,
                        core_mode_copy,
                        tracker=self.tracker,
                        model=self.plant_model,
                        mpc=self.mpc_ctrl,
                        max_power_event=self.max_power_event,
                        linked_loops=self.linked_loops,
                    )
                self.analysis = analysis
                self.valid_vars = len(data)
                self.missing_vars = missing
                self.online = True
                self.error = ""
                self.last_update_ts = time.time()

                # Aggiungi punto allo storico trend (solo 1 punto per tick)
                core = analysis["core"]
                cond = analysis["condenser"]
                grid = analysis["grid"]
                lps = {lp["num"]: lp for lp in analysis["loops"]}
                self.history.append(
                    {
                        "t": analysis["meta"]["time"],
                        "core_temp": round(core["temp"], 1),
                        "core_op": round(core["temp_op"], 1),
                        "t_sat": round(core["t_sat"], 1),
                        "core_press": round(core["press"], 1),
                        "rods": round(core["rods"], 1),
                        "demand_mw": round(grid["demand_mw"], 1),
                        "net_mw": round(grid["net_mw"], 1),
                        "gen_mw": round(grid["gen_mw"], 1),
                        "res_mw": round(grid["res_mw"], 1),
                        "vac_pct": round(cond["vac_pct"], 2),
                        "l1_p": round(lps[1]["sec_press"], 1) if 1 in lps else 0.0,
                        "l2_p": round(lps[2]["sec_press"], 1) if 2 in lps else 0.0,
                        "l3_p": round(lps[3]["sec_press"], 1) if 3 in lps else 0.0,
                    }
                )
        except requests.exceptions.RequestException as exc:
            with self.lock:
                self.online = False
                self.error = str(exc)
        except Exception as exc:
            with self.lock:
                self.online = False
                self.error = f"Errore interno analisi: {exc}"

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self._poll_once()
            self._wake_event.wait(timeout=self.interval)
            self._wake_event.clear()

    def apply_control(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip()
        changed = False
        with self.lock:
            if action == "toggle_maint":
                try:
                    lp = int(payload.get("loop", 0))
                except (TypeError, ValueError):
                    lp = 0
                if lp in (1, 2, 3):
                    if lp in self.maint_loops:
                        self.maint_loops.remove(lp)
                    else:
                        self.maint_loops.add(lp)
                    changed = True
            elif action == "core_mode":
                mode = str(payload.get("mode", "normal")).strip()
                if mode in ("normal", "shutdown", "startup"):
                    self.core_mode = "normal" if (self.core_mode == mode and mode != "normal") else mode
                    changed = True
            elif action == "save_models":
                self.plant_model.save_if_due(force=True)
                if self.mpc_ctrl is not None:
                    self.mpc_ctrl.save()
            elif action == "replan":
                self.tracker.reset_latches()
                if self.mpc_ctrl is not None:
                    self.mpc_ctrl.force_replan()
                changed = True
            elif action == "toggle_max_power":
                self.max_power_event = not self.max_power_event
                self.tracker.reset_latches()
                if self.mpc_ctrl is not None:
                    self.mpc_ctrl.force_replan()
                changed = True
            elif action == "toggle_linked_loops":
                self.linked_loops = not self.linked_loops
                self._manual_unlink = not self.linked_loops
                self._relink_after_align = False
                if self.linked_loops:
                    self._auto_linked_banner_until = 0.0
                self.tracker.reset_latches()
                if self.mpc_ctrl is not None:
                    self.mpc_ctrl.force_replan()
                changed = True
            elif action == "toggle_auto_link":
                self.auto_link_on_align = not self.auto_link_on_align
                if self.auto_link_on_align:
                    self._manual_unlink = False
                changed = True
        if changed:
            self._poll_once()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "backend_version": "4.0",
                "auto_link_on_align": self.auto_link_on_align,
                "auto_link_notice": time.time() < self._auto_linked_banner_until,
                "online": self.online,
                "error": self.error,
                "valid_vars": self.valid_vars,
                "missing_vars": self.missing_vars,
                "last_update_ts": self.last_update_ts,
                "controls": {
                    "maint_loops": sorted(self.maint_loops),
                    "core_mode": self.core_mode,
                    "max_power_event": self.max_power_event,
                    "linked_loops": self.linked_loops,
                    "auto_link_on_align": self.auto_link_on_align,
                },
                "analysis": self.analysis,
                "history": list(self.history),
            }


def make_handler(hub: ScadaStateHub, shutdown_cb: Any = None):
    class ScadaRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Silenzia log HTTP per ogni polling 1s
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                if not UI_FILE.exists():
                    self._send_bytes(b"scada_ui.html non trovato", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self._send_json(hub.snapshot())
            elif path == "/api/health":
                snap = hub.snapshot()
                self._send_json({"ok": True, "online": snap["online"], "valid_vars": snap["valid_vars"]})
            else:
                self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/control":
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    self._send_json({"error": "Content-Length non valido"}, HTTPStatus.BAD_REQUEST)
                    return
                if length < 0:
                    self._send_json({"error": "Content-Length non valido"}, HTTPStatus.BAD_REQUEST)
                    return
                raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json({"error": "JSON non valido"}, HTTPStatus.BAD_REQUEST)
                    return
                snap = hub.apply_control(payload if isinstance(payload, dict) else {})
                self._send_json(snap)
            elif path == "/api/shutdown":
                hub.apply_control({"action": "save_models"})
                self._send_json({"ok": True, "message": "Modelli salvati. Arresto server SCADA in corso..."})
                if shutdown_cb is not None:
                    threading.Timer(0.25, shutdown_cb).start()
            else:
                self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

    return ScadaRequestHandler


def run_scada_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    interval: float = 1.0,
    maint_loops: set[int] | None = None,
    core_mode: str = "normal",
    open_browser: bool = True,
    desktop: bool = True,
) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    hub = ScadaStateHub(interval=interval, maint_loops=maint_loops, core_mode=core_mode)
    hub.start()
    server_ref: list[ThreadingHTTPServer] = []
    window_ref: list[Any] = []

    def _trigger_shutdown() -> None:
        if window_ref:
            try:
                window_ref[0].destroy()
                return
            except Exception:
                pass
        if server_ref:
            server_ref[0].shutdown()

    handler_cls = make_handler(hub, shutdown_cb=_trigger_shutdown)
    try:
        server = ThreadingHTTPServer((host, port), handler_cls)
    except OSError:
        if port == 0:
            hub.stop()
            raise
        server = ThreadingHTTPServer((host, 0), handler_cls)
    server_ref.append(server)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    print(f"Nucleares Unit-1 DCS attivo su {url}")
    print(f"  Game server : {adv.BASE_URL}")
    print(f"  Manutenzione: {sorted(maint_loops) if maint_loops else 'nessuno'}")
    print(f"  Core mode   : {core_mode}")
    print("  CTRL+C per fermare e salvare modello e rete neurale.")

    webview_mod = None
    if desktop and open_browser:
        try:
            import webview as _webview
            webview_mod = _webview
        except Exception:
            webview_mod = None

    if webview_mod is not None:
        http_thread = threading.Thread(target=server.serve_forever, daemon=True, name="NuclearesHttpServer")
        http_thread.start()
        try:
            win = webview_mod.create_window(
                "Nucleares — Unit-1 DCS",
                url=url,
                width=1440,
                height=900,
                min_size=(1024, 680),
            )
            window_ref.append(win)
            try:
                webview_mod.start(private_mode=False)
            except TypeError:
                webview_mod.start()
            return
        except KeyboardInterrupt:
            print("\nArresto server e salvataggio modelli...")
            return
        except Exception as exc:
            print(f"Finestra desktop non disponibile ({exc}); apro il browser...")
            window_ref.clear()
            webbrowser.open(url)
            try:
                http_thread.join()
            except KeyboardInterrupt:
                print("\nArresto server e salvataggio modelli...")
            return
        finally:
            server.shutdown()
            server.server_close()
            hub.stop()
            print("Salvataggio completato.")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArresto server e salvataggio modelli...")
    finally:
        server.server_close()
        hub.stop()
        print("Salvataggio completato.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nucleares Graphical SCADA-DCS Web Console")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Indirizzo bind server (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Porta HTTP locale (default 8790)")
    parser.add_argument("--interval", type=float, default=1.0, help="Intervallo polling gioco in secondi")
    parser.add_argument("--maint", type=str, default="", help="Loop in manutenzione (es. --maint 3)")
    parser.add_argument(
        "--core-mode",
        choices=("normal", "shutdown", "startup"),
        default="normal",
        help="Modalità Core iniziale",
    )
    parser.add_argument("--browser", action="store_true", help="Apri nel browser di sistema invece della finestra desktop")
    parser.add_argument("--no-browser", action="store_true", help="Non aprire automaticamente il browser")
    args = parser.parse_args()

    run_scada_server(
        host=args.host,
        port=args.port,
        interval=args.interval,
        maint_loops=adv.parse_maint_arg(args.maint),
        core_mode=args.core_mode,
        open_browser=not args.no_browser,
        desktop=not args.browser,
    )


if __name__ == "__main__":
    main()
