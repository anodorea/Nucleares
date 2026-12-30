"""
Motore ibrido Fisica + Rete Neurale Residua + MPC Congiunto per Nucleares.

- Modello fisico PWR accoppiato (Core, Primario/Valvole, SG/Turbine, Pressurizer, Condensatore/D1).
- Rete neurale residua (ResidualMLP 32 -> 80 -> 80 [skip] -> 40 -> 10) in NumPy con Huber loss
  mascherata e Adam, retrocompatibile con transizioni legacy 17->4 e 24->7 in nucleares_dataset.jsonl.
- Ottimizzatore MPC congiunto su orizzonte 60s (4 x 15s, CEM a 2 passate) con supporto
  Link Loop, bilanciamento salva-usura e fase di allineamento.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


def _get_app_dirs() -> tuple[Path, Path]:
    if getattr(sys, "frozen", False):
        data_dir = Path(sys.executable).resolve().parent
        bundle_dir = Path(getattr(sys, "_MEIPASS", data_dir))
        return data_dir, bundle_dir
    base = Path(__file__).resolve().parent
    return base, base


DATA_DIR, BUNDLE_DIR = _get_app_dirs()
NN_WEIGHTS_FILE = DATA_DIR / "nucleares_nn.npz"
DATASET_FILE = DATA_DIR / "nucleares_dataset.jsonl"

STG_MAX_VOL_L = 60000.0
STEP_DT = 15.0  # Durata di 1 passo predittivo (secondi simulati)
HORIZON_STEPS = 4  # 4 * 15s = orizzonte predittivo 60 secondi


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _t_sat_water_vec(press_bar: np.ndarray) -> np.ndarray:
    """Temperatura di saturazione acqua vettorizzata (°C) per 0.1 - 260 bar."""
    p = np.maximum(0.1, press_bar)
    return 99.6 + 100.4 * (np.power(p, 0.245) - 1.0) + 3.2 * np.sin(np.minimum(p, 160.0) / 160.0 * np.pi)


def _pump_wear_penalty(
    pr: np.ndarray,
    sc: np.ndarray,
    p_wear: float,
    s_wear: float,
    core_temp: float,
    core_temp_op: float,
    w_t: float,
) -> np.ndarray:
    """Penalità quadratica salva-pompe sulle velocità alte, amplificata dal Wear % reale della pompa."""
    w_mult_p = 1.0 + 2.5 * (p_wear / 100.0)
    w_mult_s = 1.0 + 2.5 * (s_wear / 100.0)
    pen = w_t * (
        0.00045 * w_mult_p * np.maximum(0.0, pr - 35.0) ** 2
        + 0.00030 * w_mult_s * np.maximum(0.0, sc - 45.0) ** 2
    )
    if core_temp < core_temp_op + 22.0:
        if p_wear >= 75.0:
            pen = pen + w_t * 0.0030 * np.maximum(0.0, pr - 45.0) ** 2
        if s_wear >= 75.0:
            pen = pen + w_t * 0.0020 * np.maximum(0.0, sc - 55.0) ** 2
    return pen


def _encode_features(
    core_temp: np.ndarray,
    core_crit: np.ndarray,
    rods: np.ndarray,
    d_rods: np.ndarray,
    fuel_avg: np.ndarray,
    total_prim: np.ndarray,
    sec_press: np.ndarray,
    fill_pct: np.ndarray,
    prim: np.ndarray,
    sec: np.ndarray,
    mscv: np.ndarray,
    byp: np.ndarray,
    gen_mw: np.ndarray,
    d_prim: np.ndarray,
    d_sec: np.ndarray,
    d_mscv: np.ndarray,
    d_byp: np.ndarray,
    prz_press: np.ndarray | float = 160.0,
    prz_fill: np.ndarray | float = 55.0,
    prz_heaters: np.ndarray | float = 1.0,
    prz_spray_net: np.ndarray | float = 0.0,
    cond_temp: np.ndarray | float = 26.0,
    cond_pump_spd: np.ndarray | float = 10.0,
    cond_vac_pct: np.ndarray | float = 99.9,
    prim_chg_on: np.ndarray | float = 0.0,
    prim_letdown: np.ndarray | float = 0.0,
    prim_lvl: np.ndarray | float = 95.0,
    omsi_pct: np.ndarray | float = 0.0,
    ret_pct: np.ndarray | float = 50.0,
    cond_vol_pct: np.ndarray | float = 50.0,
    cond_chg_on: np.ndarray | float = 0.0,
    cond_drain: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Costruisce matrice feature normalizzate shape (N, 32) mantenendo 0..23 retrocompatibili."""
    shp = core_temp.shape
    p_prz = np.broadcast_to(np.asarray(prz_press, dtype=np.float64), shp)
    f_prz = np.broadcast_to(np.asarray(prz_fill, dtype=np.float64), shp)
    h_prz = np.broadcast_to(np.asarray(prz_heaters, dtype=np.float64), shp)
    s_prz = np.broadcast_to(np.asarray(prz_spray_net, dtype=np.float64), shp)
    t_cnd = np.broadcast_to(np.asarray(cond_temp, dtype=np.float64), shp)
    d1_sp = np.broadcast_to(np.asarray(cond_pump_spd, dtype=np.float64), shp)
    vac_c = np.broadcast_to(np.asarray(cond_vac_pct, dtype=np.float64), shp)
    p_chg = np.broadcast_to(np.asarray(prim_chg_on, dtype=np.float64), shp)
    p_ltd = np.broadcast_to(np.asarray(prim_letdown, dtype=np.float64), shp)
    p_lvl = np.broadcast_to(np.asarray(prim_lvl, dtype=np.float64), shp)
    oms_a = np.broadcast_to(np.asarray(omsi_pct, dtype=np.float64), shp)
    ret_a = np.broadcast_to(np.asarray(ret_pct, dtype=np.float64), shp)
    c_vol = np.broadcast_to(np.asarray(cond_vol_pct, dtype=np.float64), shp)
    c_chg = np.broadcast_to(np.asarray(cond_chg_on, dtype=np.float64), shp)
    c_drn = np.broadcast_to(np.asarray(cond_drain, dtype=np.float64), shp)

    feats = np.stack(
        [
            (core_temp - 300.0) / 100.0,
            core_crit / 5.0,
            (rods - 85.0) / 20.0,
            d_rods / 3.0,
            (fuel_avg - 80.0) / 30.0,
            total_prim / 100.0,
            (sec_press - 65.0) / 35.0,
            (fill_pct - 55.0) / 30.0,
            prim / 100.0,
            sec / 100.0,
            mscv / 50.0,
            byp / 100.0,
            gen_mw / 100.0,
            d_prim / 20.0,
            d_sec / 20.0,
            d_mscv / 10.0,
            d_byp / 20.0,
            (p_prz - 160.0) / 40.0,
            (f_prz - 55.0) / 30.0,
            h_prz,
            s_prz / 100.0,
            (t_cnd - 28.0) / 20.0,
            d1_sp / 100.0,
            (vac_c - 99.0) / 10.0,
            p_chg,
            p_ltd / 100.0,
            (p_lvl - 95.0) / 25.0,
            oms_a / 100.0,
            (ret_a - 50.0) / 50.0,
            (c_vol - 50.0) / 50.0,
            c_chg,
            c_drn / 100.0,
        ],
        axis=-1,
    )
    return np.clip(feats, -4.0, 4.0).astype(np.float64)


class ResidualMLP:
    """Rete neurale residua WP-PINN v4.0 (32 -> 80 -> 80 [skip] -> 40 -> 10) in NumPy con Huber loss mascherata e Adam."""

    IN_DIM = 32
    H1_DIM = 80
    H2_DIM = 80
    H3_DIM = 40
    OUT_DIM = 10
    ARCH_TAG = "WP-PINN 80-80-40 (32→10)"
    # [dT_core, dP_stg, dFill_stg, dMW, dP_prz, dFill_prz, dT_cond, dVac_pct, dCond_vol, dRet_pct]
    OUT_SCALES = np.array([18.0, 12.0, 8.0, 15.0, 10.0, 6.0, 8.0, 5.0, 8.0, 8.0], dtype=np.float64)
    DEFAULT_WP = np.array([0.32, 0.45, 4.5, 1.4, 2.2, 0.18, 1.8, 1.2, 1.6], dtype=np.float64)
    IN_NAMES = (
        "Core T", "Crit", "Rods", "ΔRods", "Fuel%", "ΣPrim",
        "SG Bar", "SG H2O", "Prim%", "Sec%", "MSCV%", "Bypass%",
        "Gen MW", "ΔPrim", "ΔSec", "ΔMSCV", "ΔByp",
        "PZR Bar", "PZR Fill", "PZR Htr", "PZR Spr", "Cond T", "Pump D1", "Vac%",
        "Prim Chg", "Letdown%", "Prim Lvl", "OMSI%", "Ret Tank%", "Cond H2O", "Cond Chg", "Cond Drn%",
    )
    OUT_NAMES = (
        "ΔT Core", "ΔP SG", "ΔH2O SG", "ΔMW", "ΔP PZR", "ΔFill PZR",
        "ΔT Cond", "ΔVac%", "ΔH2O Cnd", "ΔRet%",
    )
    IN_GROUPS = (
        ("Core T/Cr", (0, 1)),
        ("Rods/ΔR", (2, 3)),
        ("Fuel/ΣPr", (4, 5)),
        ("SG P/H2O", (6, 7)),
        ("Prim/Sec", (8, 9)),
        ("MSCV/Byp", (10, 11)),
        ("MW/ΔPr", (12, 13)),
        ("ΔSec/M/B", (14, 15, 16)),
        ("PZR P/Fl", (17, 18)),
        ("PZR H/Sp", (19, 20)),
        ("Prim C/L", (24, 25, 26)),
        ("Cond/D1", (21, 22)),
        ("Vac/OMSI", (23, 27, 28)),
        ("Cnd I/O", (29, 30, 31)),
    )

    def __init__(self, weights_path: Path = NN_WEIGHTS_FILE, seed: int = 42) -> None:
        self.weights_path = weights_path
        rng = np.random.default_rng(seed)
        # Xavier per hidden layer, zero sul layer finale per partire dal modello fisico puro
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / (self.IN_DIM + self.H1_DIM)), (self.IN_DIM, self.H1_DIM))
        self.b1 = np.zeros(self.H1_DIM, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / (self.H1_DIM + self.H2_DIM)), (self.H1_DIM, self.H2_DIM))
        self.b2 = np.zeros(self.H2_DIM, dtype=np.float64)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / (self.H2_DIM + self.H3_DIM)), (self.H2_DIM, self.H3_DIM))
        self.b3 = np.zeros(self.H3_DIM, dtype=np.float64)
        self.W4 = np.zeros((self.H3_DIM, self.OUT_DIM), dtype=np.float64)
        self.b4 = np.zeros(self.OUT_DIM, dtype=np.float64)

        self.train_steps = 0
        self.samples_seen = 0
        self.mae_ema = np.zeros(self.OUT_DIM, dtype=np.float64)
        self.val_mae = np.zeros(self.OUT_DIM, dtype=np.float64)
        self.wp_params = self.DEFAULT_WP.copy()

        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._adam_t = 0
        self._init_adam()
        self.loaded_ok = self.load()

    def _param_names(self) -> tuple[str, ...]:
        return ("W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4")

    def _init_adam(self) -> None:
        for name in self._param_names():
            arr = getattr(self, name)
            self._m[name] = np.zeros_like(arr)
            self._v[name] = np.zeros_like(arr)

    @property
    def blend(self) -> float:
        """Peso progressivo della rete neurale residua (0.0 -> 1.0 man mano che impara)."""
        if self.samples_seen < 6:
            return 0.0
        return float(min(1.0, (self.samples_seen - 5) / 60.0))

    def _forward_norm(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h1 = np.tanh(X @ self.W1 + self.b1)
        h2_pre = np.tanh(h1 @ self.W2 + self.b2)
        h2 = h2_pre + 0.5 * h1  # Residual skip connection
        h3 = np.tanh(h2 @ self.W3 + self.b3)
        y_hat = np.tanh(h3 @ self.W4 + self.b4)
        return h1, h2_pre, h2, h3, y_hat

    def predict_residual(self, X: np.ndarray) -> np.ndarray:
        """Forward pass vettorizzato. X shape (N, 32) -> residui shape (N, 10)."""
        if self.blend <= 0.0:
            return np.zeros((X.shape[0], self.OUT_DIM), dtype=np.float64)
        _, _, _, _, y_hat = self._forward_norm(X)
        return y_hat * self.OUT_SCALES * self.blend

    def inspect_forward(self, X: np.ndarray) -> dict[str, Any]:
        """Estrae attivazioni clusterizzate, connessioni principali W1..W4, skip e feature attribution."""
        if X.ndim == 1:
            x1 = X.reshape(1, -1)
        elif X.shape[0] > 1:
            x1 = np.mean(X, axis=0, keepdims=True)
        else:
            x1 = X
        h1, h2_pre, h2, h3, y_hat = self._forward_norm(x1)
        blend_f = self.blend
        out_phys = y_hat[0] * self.OUT_SCALES * blend_f

        in_clusters = [list(idxs) for _, idxs in self.IN_GROUPS]
        h1_clusters = [list(c) for c in np.array_split(np.arange(self.H1_DIM), 10)]
        h2_clusters = [list(c) for c in np.array_split(np.arange(self.H2_DIM), 10)]
        h3_clusters = [list(c) for c in np.array_split(np.arange(self.H3_DIM), 8)]
        out_clusters = [[i] for i in range(self.OUT_DIM)]

        def _agg(vec: np.ndarray, clusters: list[list[int]]) -> list[float]:
            return [round(float(np.mean(vec[idx])), 3) for idx in clusters]

        def _top_edges(W: np.ndarray, src_c: list[list[int]], dst_c: list[list[int]], top_k: int) -> list[list[Any]]:
            pairs: list[tuple[float, int, int, float]] = []
            for si, s_idx in enumerate(src_c):
                for di, d_idx in enumerate(dst_c):
                    w_val = float(np.mean(W[np.ix_(s_idx, d_idx)]))
                    pairs.append((abs(w_val), si, di, w_val))
            max_abs = max((p[0] for p in pairs), default=0.0)
            if max_abs < 1e-7:
                return []
            pairs.sort(key=lambda t: t[0], reverse=True)
            return [[si, di, round(w_val / max_abs, 3)] for _, si, di, w_val in pairs[:top_k] if abs(w_val) > max_abs * 0.14]

        in_vals = [round(float(np.tanh(np.mean(x1[0, list(idxs)]))), 3) for _, idxs in self.IN_GROUPS]
        h1_vals = _agg(h1[0], h1_clusters)
        h2_vals = _agg(h2[0], h2_clusters)
        h3_vals = _agg(h3[0], h3_clusters)
        skip_vals = [round(0.5 * v, 3) for v in h1_vals]
        out_norm = [round(float(v), 3) for v in y_hat[0]]
        out_phys_l = [round(float(v), 2) for v in out_phys]

        # Backprop analitica live di |y_hat| rispetto agli ingressi x1
        sign_y = np.where(np.abs(y_hat) > 1e-4, np.sign(y_hat), 1.0)
        g_y = sign_y * (1.0 - y_hat ** 2)
        d_h3 = (g_y @ self.W4.T) * (1.0 - h3 ** 2)
        d_h2 = d_h3 @ self.W3.T
        d_h1 = (d_h2 * (1.0 - h2_pre ** 2)) @ self.W2.T + 0.5 * d_h2
        d_x = (d_h1 * (1.0 - h1 ** 2)) @ self.W1.T
        imp = np.abs(d_x[0]) * np.maximum(0.25, np.abs(x1[0]))
        if float(np.max(imp)) < 1e-8:
            imp = np.mean(np.abs(self.W1), axis=1) * np.maximum(0.25, np.abs(x1[0]))
        max_imp = max(1e-8, float(np.max(imp)))
        top_idx = np.argsort(imp)[::-1][:8]
        attribution = [
            {
                "name": self.IN_NAMES[int(i)],
                "score": round(float(imp[int(i)] / max_imp * 100.0), 1),
                "val": round(float(x1[0, int(i)]), 2),
            }
            for i in top_idx
        ]

        return {
            "in_labels": [lbl for lbl, _ in self.IN_GROUPS],
            "out_labels": list(self.OUT_NAMES),
            "in_vals": in_vals,
            "h1_vals": h1_vals,
            "h2_vals": h2_vals,
            "h3_vals": h3_vals,
            "skip_vals": skip_vals,
            "out_norm": out_norm,
            "out_phys": out_phys_l,
            "edges": {
                "e1": _top_edges(self.W1, in_clusters, h1_clusters, 34),
                "e2": _top_edges(self.W2, h1_clusters, h2_clusters, 30),
                "e3": _top_edges(self.W3, h2_clusters, h3_clusters, 26),
                "e4": _top_edges(self.W4, h3_clusters, out_clusters, 28),
            },
            "attribution": attribution,
            "blend": round(float(blend_f), 3),
        }

    def eval_mae(self, X: np.ndarray, Y_residual: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if X.shape[0] == 0:
            return self.mae_ema
        _, _, _, _, y_hat = self._forward_norm(X)
        abs_e = np.abs(y_hat * self.OUT_SCALES - Y_residual)
        if mask is None:
            return np.mean(abs_e, axis=0)
        den = np.maximum(1.0, np.sum(mask, axis=0))
        return np.where(np.sum(mask, axis=0) > 0.5, np.sum(abs_e * mask, axis=0) / den, 0.0)

    def train_batch(
        self,
        X: np.ndarray,
        Y_residual: np.ndarray,
        lr: float = 0.0025,
        l2: float = 1.5e-4,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Un passo di backpropagation Adam con Huber loss mascherata (supporta campioni legacy 4D e WP 7D)."""
        n = X.shape[0]
        if n == 0:
            return self.mae_ema

        m_arr = mask if mask is not None else np.ones_like(Y_residual, dtype=np.float64)
        eff_n = np.maximum(1.0, np.sum(m_arr, axis=0))

        Y_norm = np.clip(Y_residual / self.OUT_SCALES, -0.95, 0.95)
        h1, h2_pre, h2, h3, y_hat = self._forward_norm(X)

        err = y_hat - Y_norm
        delta = 0.25
        huber_grad = np.where(np.abs(err) <= delta, err, delta * np.sign(err))
        d_z4 = (2.0 / eff_n) * (huber_grad * m_arr) * (1.0 - y_hat * y_hat)

        grads: dict[str, np.ndarray] = {}
        grads["W4"] = h3.T @ d_z4 + l2 * self.W4
        grads["b4"] = np.sum(d_z4, axis=0)

        d_h3 = d_z4 @ self.W4.T
        d_z3 = d_h3 * (1.0 - h3 * h3)
        grads["W3"] = h2.T @ d_z3 + l2 * self.W3
        grads["b3"] = np.sum(d_z3, axis=0)

        d_h2 = d_z3 @ self.W3.T
        d_z2 = d_h2 * (1.0 - h2_pre * h2_pre)
        grads["W2"] = h1.T @ d_z2 + l2 * self.W2
        grads["b2"] = np.sum(d_z2, axis=0)

        d_h1 = d_z2 @ self.W2.T + 0.5 * d_h2
        d_z1 = d_h1 * (1.0 - h1 * h1)
        grads["W1"] = X.T @ d_z1 + l2 * self.W1
        grads["b1"] = np.sum(d_z1, axis=0)

        total_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))
        if total_norm > 1.5:
            scale = 1.5 / total_norm
            for k in grads:
                grads[k] *= scale

        self._adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for name in self._param_names():
            g = grads[name]
            self._m[name] = beta1 * self._m[name] + (1.0 - beta1) * g
            self._v[name] = beta2 * self._v[name] + (1.0 - beta2) * (g * g)
            m_hat = self._m[name] / (1.0 - beta1 ** self._adam_t)
            v_hat = self._v[name] / (1.0 - beta2 ** self._adam_t)
            param = getattr(self, name)
            setattr(self, name, param - lr * m_hat / (np.sqrt(v_hat) + eps))

        self.train_steps += 1
        col_active = np.sum(m_arr, axis=0) > 0.5
        abs_col = np.abs((y_hat - Y_norm) * self.OUT_SCALES) * m_arr
        batch_mae = np.where(col_active, np.sum(abs_col, axis=0) / eff_n, self.mae_ema)
        if self.train_steps == 1:
            self.mae_ema = np.where(col_active, batch_mae, 0.0)
        else:
            self.mae_ema = np.where(col_active, self.mae_ema * 0.85 + batch_mae * 0.15, self.mae_ema)
        return self.mae_ema

    def save(self) -> None:
        tmp_path = self.weights_path.with_suffix(".tmp.npz")
        try:
            np.savez(
                tmp_path,
                W1=self.W1,
                b1=self.b1,
                W2=self.W2,
                b2=self.b2,
                W3=self.W3,
                b3=self.b3,
                W4=self.W4,
                b4=self.b4,
                meta=np.array([self.train_steps, self.samples_seen], dtype=np.int64),
                mae=self.mae_ema,
                val_mae=self.val_mae,
                wp_params=self.wp_params,
            )
            os.replace(tmp_path, self.weights_path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def load(self) -> bool:
        try:
            src = self.weights_path
            if not src.exists() and BUNDLE_DIR != DATA_DIR:
                bundled = BUNDLE_DIR / self.weights_path.name
                if bundled.exists():
                    try:
                        shutil.copy2(bundled, self.weights_path)
                    except OSError:
                        src = bundled
            if not src.exists():
                return False
            with np.load(src) as z:
                if "wp_params" in z and len(z["wp_params"]) > 0:
                    k = min(len(self.DEFAULT_WP), len(z["wp_params"]))
                    self.wp_params[:k] = z["wp_params"][:k].astype(np.float64)
                if (
                    "W4" not in z
                    or z["W1"].shape != (self.IN_DIM, self.H1_DIM)
                    or z["W3"].shape != (self.H2_DIM, self.H3_DIM)
                    or z["W4"].shape != (self.H3_DIM, self.OUT_DIM)
                ):
                    return False
                self.W1 = z["W1"].astype(np.float64)
                self.b1 = z["b1"].astype(np.float64)
                self.W2 = z["W2"].astype(np.float64)
                self.b2 = z["b2"].astype(np.float64)
                self.W3 = z["W3"].astype(np.float64)
                self.b3 = z["b3"].astype(np.float64)
                self.W4 = z["W4"].astype(np.float64)
                self.b4 = z["b4"].astype(np.float64)
                meta = z["meta"]
                self.train_steps = int(meta[0])
                self.samples_seen = int(meta[1])
                if "mae" in z and len(z["mae"]) == self.OUT_DIM:
                    self.mae_ema = z["mae"].astype(np.float64)
                if "val_mae" in z and len(z["val_mae"]) == self.OUT_DIM:
                    self.val_mae = z["val_mae"].astype(np.float64)
            self._init_adam()
            return True
        except Exception:
            return False


class HybridMPCController:
    """
    Controller predittivo Whole-Plant:
    - Registra transizioni 32->10 ogni 15s simulati in nucleares_dataset.jsonl
    - Addestra online ResidualMLP (32->80->80->40->10) su replay buffer (retrocompatibile 17->4 e 24->7)
    - Ottimizza loop attivi, barre, D1, PZR e condensatore
    """

    def __init__(
        self,
        weights_path: Path = NN_WEIGHTS_FILE,
        dataset_path: Path = DATASET_FILE,
    ) -> None:
        self.nn = ResidualMLP(weights_path=weights_path)
        self.dataset_path = dataset_path
        self.replay_X: deque[np.ndarray] = deque(maxlen=3000)
        self.replay_Y: deque[np.ndarray] = deque(maxlen=3000)
        self.replay_M: deque[np.ndarray] = deque(maxlen=3000)
        self._rng = np.random.default_rng(123)

        # Parametri accoppiati Whole-Plant persistiti in wp_params (9 parametri)
        self.prz_dp_dt: float = float(self.nn.wp_params[0])
        self.cond_steam_k: float = float(self.nn.wp_params[1])
        self.prz_spray_k: float = float(self.nn.wp_params[2])
        self.prz_htr_k: float = float(self.nn.wp_params[3])
        self.prz_charge_k: float = float(self.nn.wp_params[4])
        self.cond_cool_k: float = float(self.nn.wp_params[5])
        self.prz_letdown_k: float = float(self.nn.wp_params[6])
        self.cond_vac_k: float = float(self.nn.wp_params[7])
        self.cond_inv_k: float = float(self.nn.wp_params[8])

        self._load_recent_dataset()

        self._sim_clock: float = 0.0
        self._pending_snapshots: deque[tuple[float, dict[str, Any]]] = deque(maxlen=120)
        self._last_save_ts: float = time.monotonic()
        self._last_log_sim_t: float = -999.0
        self._prev_wp: dict[str, float] | None = None

        # Plan Latching & Assestamento (calmo: 28s blocco manovra, 18s assestamento termico)
        self.plan_hold_s: float = 28.0
        self.settle_s: float = 18.0
        self._latched: dict[str, Any] | None = None
        self._settle_until: float = 0.0
        self._settle_reason: str = ""
        self._last_ctrl_sig: dict[str, float] = {}

    def force_replan(self) -> None:
        """Sblocca subito il piano bloccato o l'attesa di assestamento."""
        self._latched = None
        self._settle_until = 0.0
        self._settle_reason = ""

    def _sync_wp_params(self) -> None:
        self.nn.wp_params[:] = [
            self.prz_dp_dt,
            self.cond_steam_k,
            self.prz_spray_k,
            self.prz_htr_k,
            self.prz_charge_k,
            self.cond_cool_k,
            self.prz_letdown_k,
            self.cond_vac_k,
            self.cond_inv_k,
        ]

    def _load_recent_dataset(self) -> None:
        """Ricarica fino a 3000 transizioni (17->4, 24->7, 32->10) e fa warm-start sicuro su WP-PINN."""
        try:
            if not self.dataset_path.exists():
                return
            lines = self.dataset_path.read_text(encoding="utf-8").splitlines()[-3000:]
            for line in lines:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    x_raw = np.array(rec["x"], dtype=np.float64)
                    y_raw = np.array(rec["y"], dtype=np.float64)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                if not (np.all(np.isfinite(x_raw)) and np.all(np.isfinite(y_raw))):
                    continue
                if x_raw.shape == (17,) and y_raw.shape == (4,):
                    if np.any(np.abs(y_raw) > 22.0):
                        continue
                    x = np.zeros(ResidualMLP.IN_DIM, dtype=np.float64)
                    x[:17] = x_raw
                    y = np.zeros(ResidualMLP.OUT_DIM, dtype=np.float64)
                    y[:4] = y_raw
                    m = np.zeros(ResidualMLP.OUT_DIM, dtype=np.float64)
                    m[:4] = 1.0
                elif x_raw.shape == (24,) and y_raw.shape == (7,):
                    if np.any(np.abs(y_raw[:4]) > 22.0) or np.any(np.abs(y_raw[4:]) > 35.0):
                        continue
                    x = np.zeros(ResidualMLP.IN_DIM, dtype=np.float64)
                    x[:24] = x_raw
                    y = np.zeros(ResidualMLP.OUT_DIM, dtype=np.float64)
                    y[:7] = y_raw
                    m = np.zeros(ResidualMLP.OUT_DIM, dtype=np.float64)
                    if "m" in rec and len(rec["m"]) == 7:
                        m[:7] = np.array(rec["m"], dtype=np.float64)
                    else:
                        m[:7] = 1.0
                elif x_raw.shape == (ResidualMLP.IN_DIM,) and y_raw.shape == (ResidualMLP.OUT_DIM,):
                    if np.any(np.abs(y_raw[:4]) > 22.0) or np.any(np.abs(y_raw[4:]) > 35.0):
                        continue
                    x = x_raw
                    y = y_raw
                    m = (
                        np.array(rec["m"], dtype=np.float64)
                        if ("m" in rec and len(rec["m"]) == ResidualMLP.OUT_DIM)
                        else np.ones(ResidualMLP.OUT_DIM, dtype=np.float64)
                    )
                else:
                    continue

                x[[3, 13, 14, 15, 16]] = 0.0
                self.replay_X.append(x)
                self.replay_Y.append(y)
                self.replay_M.append(m)

            if self.replay_X and self.nn.samples_seen < len(self.replay_X):
                self.nn.samples_seen = len(self.replay_X)

            if (not self.nn.loaded_ok or self.nn.train_steps == 0) and len(self.replay_X) >= 24:
                X_all = np.array(self.replay_X, dtype=np.float64)
                Y_all = np.array(self.replay_Y, dtype=np.float64)
                M_all = np.array(self.replay_M, dtype=np.float64)
                split = max(16, int(len(X_all) * 0.85))
                X_tr, Y_tr, M_tr = X_all[:split], Y_all[:split], M_all[:split]
                X_val, Y_val, M_val = X_all[split:], Y_all[split:], M_all[split:]
                batch_sz = min(64, len(X_tr))
                for step_i in range(180):
                    lr_i = 0.004 if step_i < 100 else 0.0015
                    idx = self._rng.choice(len(X_tr), size=batch_sz, replace=False)
                    self.nn.train_batch(X_tr[idx], Y_tr[idx], lr=lr_i, mask=M_tr[idx])
                if len(X_val) > 0:
                    self.nn.val_mae = self.nn.eval_mae(X_val, Y_val, mask=M_val)
                self._sync_wp_params()
                self.nn.save()
        except Exception:
            pass

    def _append_dataset(self, x: np.ndarray, y: np.ndarray, m: np.ndarray | None = None) -> None:
        try:
            rec: dict[str, Any] = {"x": np.round(x, 5).tolist(), "y": np.round(y, 4).tolist()}
            if m is not None and not np.all(m > 0.5):
                rec["m"] = m.astype(int).tolist()
            with self.dataset_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            pass

    def _physics_core_step(
        self,
        core_temp: np.ndarray,
        core_crit: np.ndarray,
        rods: np.ndarray,
        d_rods: np.ndarray,
        sum_eff_d_prim: np.ndarray,
        core_temp_op: float,
        rod_crit_gain: float,
        temp_per_crit: float,
        dt: float = STEP_DT,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aggiorna Reattore condiviso da TUTTI i loop."""
        new_rods = np.clip(rods + d_rods, 0.0, 100.0)
        doppler = -0.012 * (core_temp - core_temp_op)
        new_crit = np.clip(core_crit - rod_crit_gain * d_rods + doppler * (dt / 15.0), -12.0, 12.0)
        avg_crit = 0.5 * (core_crit + new_crit)
        cool_shift = -0.22 * sum_eff_d_prim * (dt / 15.0)
        new_core_temp = np.clip(core_temp + avg_crit * temp_per_crit * dt + cool_shift, 20.0, 1100.0)
        return new_core_temp, new_crit, new_rods

    def _physics_loop_step(
        self,
        core_temp_new: np.ndarray,
        sec_press: np.ndarray,
        fill_pct: np.ndarray,
        prim: np.ndarray,
        sec: np.ndarray,
        mscv: np.ndarray,
        byp: np.ndarray,
        gen_mw: np.ndarray,
        outlet: np.ndarray,
        d_prim: np.ndarray,
        d_sec: np.ndarray,
        d_mscv: np.ndarray,
        d_byp: np.ndarray,
        mscv_k: float,
        sec_flow_per_pct: float,
        dt: float = STEP_DT,
        prim_valv_k: float = 1.0,
        sec_valv_k: float = 1.0,
        inlet: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Aggiorna singolo SG/Turbina con conduttanza reale valvole primarie e secondarie."""
        new_prim = np.clip(prim + d_prim, 0.0, 100.0)
        new_sec = np.clip(sec + d_sec, 0.0, 100.0)
        new_mscv = np.clip(mscv + d_mscv, 0.0, 100.0)
        new_byp = np.clip(byp + d_byp, 0.0, 100.0)

        eff_d_prim = d_prim * prim_valv_k
        eff_new_prim = new_prim * prim_valv_k

        steam_old = np.maximum(1.0, mscv + 0.65 * byp)
        steam_new = np.maximum(1.0, new_mscv + 0.65 * new_byp)
        eq_p_target = np.clip(
            35.0
            + 38.0 * np.tanh((eff_new_prim / np.maximum(6.0, steam_new * 1.45) - 0.65) * 1.2)
            + 0.18 * (core_temp_new - 290.0),
            5.0,
            115.0,
        )
        dp_relax = (eq_p_target - sec_press) * (dt / 45.0)
        dp_direct = (0.45 * eff_d_prim - 0.55 * d_mscv - 0.30 * d_byp) * (dt / 15.0)
        new_sec_press = np.clip(sec_press + dp_relax + dp_direct, 1.0, 125.0)

        p_ratio_new = np.power(np.maximum(10.0, new_sec_press) / 70.0, 0.75)
        pred_mw = mscv_k * np.power(np.maximum(0.0, new_mscv), 0.92) * p_ratio_new
        p_ratio_old = np.power(np.maximum(10.0, sec_press) / 70.0, 0.75)
        pred_mw_old = mscv_k * np.power(np.maximum(0.0, mscv), 0.92) * p_ratio_old
        mw_offset = gen_mw - pred_mw_old
        new_mw = np.clip(pred_mw + mw_offset * 0.65, 0.0, 450.0)

        if inlet is not None:
            eff_sec_k = np.where((sec >= 2.0) & (inlet > 0.2), inlet / np.maximum(1.0, sec), sec_flow_per_pct * sec_valv_k)
            new_inlet = np.maximum(0.0, new_sec * eff_sec_k)
        else:
            new_inlet = new_sec * sec_flow_per_pct * sec_valv_k
        out_ratio = (steam_new / steam_old) * np.sqrt(np.maximum(5.0, new_sec_press) / np.maximum(5.0, sec_press))
        new_outlet = np.maximum(0.0, outlet * out_ratio)
        est_out = np.where(new_outlet > 0.2, new_outlet, np.maximum(0.5, new_mw * 0.28))
        dfill = ((new_inlet - est_out) / STG_MAX_VOL_L) * 100.0 * dt
        new_fill = np.clip(fill_pct + dfill, 0.0, 100.0)
        return new_sec_press, new_fill, new_mw, new_inlet, est_out

    def _physics_wp_step(
        self,
        p_prz: np.ndarray,
        fl_prz: np.ndarray,
        t_cond: np.ndarray,
        vac_pct: np.ndarray,
        cond_vol: np.ndarray,
        ret_pct: np.ndarray,
        dt_core: np.ndarray,
        htr_on: np.ndarray,
        spray_pct: np.ndarray,
        vent_pct: np.ndarray,
        charging_on: np.ndarray | float,
        letdown_pct: np.ndarray | float,
        steam_tot: np.ndarray,
        d1_spd: np.ndarray,
        omsi_pct: np.ndarray | float,
        cond_chg_on: np.ndarray | float,
        cond_drain_pct: np.ndarray | float,
        prz_temp: float,
        prz_temp_op: float,
        vac_active: float = 1.0,
        dt: float = STEP_DT,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Aggiorna PZR (P/Fill incl. Charging/Letdown) e Condensatore (T, Vac%, H2O%, Ret%) con guadagni appresi."""
        scale = dt / 15.0
        htr_gain = self.prz_htr_k if prz_temp < (prz_temp_op + 12.0) else (0.35 * self.prz_htr_k)
        ltd_arr = np.asarray(letdown_pct, dtype=np.float64)
        chg_arr = np.asarray(charging_on, dtype=np.float64)
        omsi_arr = np.asarray(omsi_pct, dtype=np.float64)
        cchg_arr = np.asarray(cond_chg_on, dtype=np.float64)
        cdrn_arr = np.asarray(cond_drain_pct, dtype=np.float64)

        dp_prz = (
            dt_core * self.prz_dp_dt
            + (htr_on * htr_gain - 0.15) * scale
            - (spray_pct / 100.0) * self.prz_spray_k * scale
            - (vent_pct / 100.0) * (self.prz_spray_k * 1.6) * scale
            - (ltd_arr / 100.0) * (self.prz_letdown_k * 0.45) * scale
        )
        new_p_prz = np.clip(p_prz + dp_prz, 1.0, 260.0)

        dfl_prz = (
            dt_core * 0.14
            + chg_arr * self.prz_charge_k * scale
            - (ltd_arr / 100.0) * self.prz_letdown_k * scale
            - (vent_pct / 100.0) * 3.0 * scale
        )
        new_fl_prz = np.clip(fl_prz + dfl_prz, 0.0, 100.0)

        dt_cond = (steam_tot * self.cond_steam_k - d1_spd) * self.cond_cool_k * scale
        new_t_cond = np.clip(t_cond + dt_cond, 12.0, 98.0)

        if vac_active > 0.5:
            ret_headroom = np.clip((92.0 - ret_pct) / 40.0, 0.0, 1.0)
            dvac = ((omsi_arr / 100.0) * self.cond_vac_k * (0.35 + 0.65 * ret_headroom) - 0.08 - 0.0015 * steam_tot) * scale
            d_ret = (omsi_arr / 100.0) * self.cond_vac_k * 0.42 * scale
        else:
            dvac = -(0.06 + 0.002 * steam_tot) * scale
            d_ret = np.zeros_like(ret_pct, dtype=np.float64)
        new_vac_pct = np.clip(vac_pct + dvac, 0.0, 100.0)
        new_ret_pct = np.clip(ret_pct + d_ret, 0.0, 100.0)

        d_cvol = (cchg_arr * self.cond_inv_k - (cdrn_arr / 100.0) * (self.cond_inv_k * 1.4)) * scale
        new_cond_vol = np.clip(cond_vol + d_cvol, 0.0, 100.0)
        return new_p_prz, new_fl_prz, new_t_cond, new_vac_pct, new_cond_vol, new_ret_pct

    def _physics_step_vec(
        self,
        core_temp: np.ndarray,
        core_crit: np.ndarray,
        rods: np.ndarray,
        d_rods: np.ndarray,
        core_temp_op: float,
        fuel_avg: float,
        sec_press: np.ndarray,
        fill_pct: np.ndarray,
        prim: np.ndarray,
        sec: np.ndarray,
        mscv: np.ndarray,
        byp: np.ndarray,
        gen_mw: np.ndarray,
        inlet: np.ndarray,
        outlet: np.ndarray,
        d_prim: np.ndarray,
        d_sec: np.ndarray,
        d_mscv: np.ndarray,
        d_byp: np.ndarray,
        other_prim_sum: float,
        rod_crit_gain: float,
        temp_per_crit: float,
        mscv_k: float,
        sec_flow_per_pct: float,
        prim_per_mw: float,
        dt: float = STEP_DT,
        prim_valv_k: float = 1.0,
        sec_valv_k: float = 1.0,
        prz_press: float = 160.0,
        prz_fill: float = 55.0,
        prz_heaters: float = 1.0,
        prz_spray_net: float = 0.0,
        cond_temp: float = 26.0,
        cond_pump_spd: float = 10.0,
        cond_vac_pct: float = 99.9,
        prim_chg_on: np.ndarray | float = 0.0,
        prim_letdown: np.ndarray | float = 0.0,
        prim_lvl: np.ndarray | float = 95.0,
        omsi_pct: np.ndarray | float = 0.0,
        ret_pct: np.ndarray | float = 50.0,
        cond_vol_pct: np.ndarray | float = 50.0,
        cond_chg_on: np.ndarray | float = 0.0,
        cond_drain: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Wrapper compatibile a singolo loop con correzione WP-PINN v4.0."""
        new_core_temp, new_crit, new_rods = self._physics_core_step(
            core_temp, core_crit, rods, d_rods, d_prim * prim_valv_k, core_temp_op, rod_crit_gain, temp_per_crit, dt
        )
        new_sec_press, new_fill, new_mw, new_inlet, est_out = self._physics_loop_step(
            new_core_temp,
            sec_press,
            fill_pct,
            prim,
            sec,
            mscv,
            byp,
            gen_mw,
            outlet,
            d_prim,
            d_sec,
            d_mscv,
            d_byp,
            mscv_k,
            sec_flow_per_pct,
            dt,
            prim_valv_k,
            sec_valv_k,
            inlet,
        )
        zeros_nn = np.zeros_like(core_temp)
        X = _encode_features(
            core_temp=core_temp,
            core_crit=core_crit,
            rods=rods,
            d_rods=zeros_nn,
            fuel_avg=np.full_like(core_temp, fuel_avg),
            total_prim=prim + other_prim_sum,
            sec_press=sec_press,
            fill_pct=fill_pct,
            prim=prim,
            sec=sec,
            mscv=mscv,
            byp=byp,
            gen_mw=gen_mw,
            d_prim=zeros_nn,
            d_sec=zeros_nn,
            d_mscv=zeros_nn,
            d_byp=zeros_nn,
            prz_press=prz_press,
            prz_fill=prz_fill,
            prz_heaters=prz_heaters,
            prz_spray_net=prz_spray_net,
            cond_temp=cond_temp,
            cond_pump_spd=cond_pump_spd,
            cond_vac_pct=cond_vac_pct,
            prim_chg_on=prim_chg_on,
            prim_letdown=prim_letdown,
            prim_lvl=prim_lvl,
            omsi_pct=omsi_pct,
            ret_pct=ret_pct,
            cond_vol_pct=cond_vol_pct,
            cond_chg_on=cond_chg_on,
            cond_drain=cond_drain,
        )
        res = self.nn.predict_residual(X)
        new_core_temp = np.clip(new_core_temp + res[:, 0], 20.0, 1100.0)
        new_sec_press = np.clip(new_sec_press + res[:, 1], 1.0, 125.0)
        new_fill = np.clip(new_fill + res[:, 2], 0.0, 100.0)
        new_mw = np.clip(new_mw + res[:, 3], 0.0, 450.0)
        return new_core_temp, new_crit, new_rods, new_sec_press, new_fill, new_mw, new_inlet, est_out

    def observe_and_train(
        self,
        sim_dt: float,
        core_temp: float,
        core_temp_op: float,
        core_crit: float,
        rods_pos: float,
        fuel_avg: float,
        loops_info: list[dict[str, Any]],
        model_params: dict[str, Any],
        prz_press: float = 160.0,
        prz_temp: float = 350.0,
        prz_temp_op: float = 350.0,
        prz_fill: float = 55.0,
        prz_heaters: bool = True,
        prz_spray: float = 0.0,
        prz_vent: float = 0.0,
        prim_charging_on: bool = False,
        cond_temp: float = 26.0,
        cond_pump_spd: float = 10.0,
        cond_pump_on: bool = True,
        cond_vac_pct: float = 99.9,
        prim_letdown_pct: float = 0.0,
        primary_lvl: float = 95.0,
        omsi_pct: float = 0.0,
        ret_pct: float = 50.0,
        cond_vol_pct: float = 50.0,
        cond_charging_on: bool = False,
        cond_drain_pct: float = 0.0,
        vac_pump_on: bool = False,
        vac_mode: str = "IDLE",
    ) -> None:
        """Registra stati whole-plant, impara le relazioni fisiche reali (32->10) e addestra WP-PINN online."""
        if sim_dt <= 0.01:
            return
        self._sim_clock += sim_dt

        synced = [lp for lp in loops_info if lp["connected"] and not lp["in_maintenance"]]
        if not synced:
            return

        if (self._sim_clock - self._last_log_sim_t) >= 3.0:
            self._last_log_sim_t = self._sim_clock
            snap = {
                "core_temp": core_temp,
                "core_temp_op": core_temp_op,
                "core_crit": core_crit,
                "rods": rods_pos,
                "fuel_avg": fuel_avg,
                "prz_press": prz_press,
                "prz_temp": prz_temp,
                "prz_temp_op": prz_temp_op,
                "prz_fill": prz_fill,
                "prz_heaters": 1.0 if prz_heaters else 0.0,
                "prz_spray": prz_spray,
                "prz_vent": prz_vent,
                "prim_charging": 1.0 if prim_charging_on else 0.0,
                "prim_letdown": prim_letdown_pct,
                "prim_lvl": primary_lvl,
                "cond_temp": cond_temp,
                "cond_pump_spd": cond_pump_spd if cond_pump_on else 0.0,
                "cond_vac_pct": cond_vac_pct,
                "omsi": omsi_pct,
                "ret_pct": ret_pct,
                "cond_vol_pct": cond_vol_pct,
                "cond_charging": 1.0 if cond_charging_on else 0.0,
                "cond_drain": cond_drain_pct,
                "vac_active": 1.0 if (vac_pump_on and vac_mode == "OPERATIONAL") else 0.0,
                "loops": {
                    lp["num"]: {
                        "sec_press": lp["sec_press"],
                        "fill_pct": lp["fill_pct"],
                        "prim": lp["prim_pump"],
                        "sec": lp["sec_pump"],
                        "mscv": lp["mscv"],
                        "byp": lp["bypass"],
                        "gen_mw": lp["gen_kw"] / 1000.0,
                        "inlet": lp["inlet"],
                        "outlet": lp["outlet"],
                        "pv_k": _clamp(
                            min(float(lp.get("v_core_in", 100.0)), float(lp.get("v_core_out", 100.0)), float(lp.get("v_feed", 100.0))) / 100.0,
                            0.0,
                            1.0,
                        ),
                        "sv_k": _clamp(
                            min(float(lp.get("v_cond_in", 100.0)), float(lp.get("v_cond_out", 100.0))) / 100.0,
                            0.0,
                            1.0,
                        ),
                    }
                    for lp in synced
                },
            }
            self._pending_snapshots.append((self._sim_clock, snap))

        trained_any = False
        while self._pending_snapshots and (self._sim_clock - self._pending_snapshots[0][0]) >= STEP_DT:
            old_t, old_snap = self._pending_snapshots.popleft()
            dt_obs = self._sim_clock - old_t
            if dt_obs > STEP_DT * 1.5:
                continue

            rod_gain = float(model_params.get("rod_crit_gain", 1.2))
            tpc = float(model_params.get("temp_per_crit", 0.35))
            d_rods = rods_pos - old_snap["rods"]
            if abs(d_rods) > 15.0:
                continue

            # Apprendimento online guadagni PZR & Condensatore & Ejector sul passo da 15s
            scale_obs = max(0.2, dt_obs / 15.0)
            avg_spray = 0.5 * (old_snap["prz_spray"] + prz_spray)
            avg_vent = 0.5 * (old_snap["prz_vent"] + prz_vent)
            avg_htr = 0.5 * (old_snap["prz_heaters"] + (1.0 if prz_heaters else 0.0))
            avg_chg = 0.5 * (old_snap["prim_charging"] + (1.0 if prim_charging_on else 0.0))
            avg_letdown = 0.5 * (old_snap["prim_letdown"] + prim_letdown_pct)
            avg_omsi = 0.5 * (old_snap["omsi"] + omsi_pct)
            avg_ret = 0.5 * (old_snap["ret_pct"] + ret_pct)
            avg_cond_chg = 0.5 * (old_snap["cond_charging"] + (1.0 if cond_charging_on else 0.0))
            avg_cond_drn = 0.5 * (old_snap["cond_drain"] + cond_drain_pct)
            vac_eff_obs = 1.0 if (old_snap["vac_active"] > 0.5 and vac_pump_on and vac_mode == "OPERATIONAL") else 0.0

            dp_obs = prz_press - old_snap["prz_press"]
            dt_core_obs = core_temp - old_snap["core_temp"]
            dfl_obs = prz_fill - old_snap["prz_fill"]
            dvac_obs = cond_vac_pct - old_snap["cond_vac_pct"]
            dcvol_obs = cond_vol_pct - old_snap["cond_vol_pct"]

            if avg_spray >= 8.0 and avg_vent < 1.0 and abs(dt_core_obs) < 2.0 and dp_obs < -0.2:
                obs_sk = _clamp((-dp_obs / scale_obs) / (avg_spray / 100.0), 0.8, 18.0)
                self.prz_spray_k = self.prz_spray_k * 0.88 + obs_sk * 0.12
            if avg_htr >= 0.8 and avg_spray < 1.0 and avg_vent < 1.0 and abs(dt_core_obs) < 1.5 and dp_obs > 0.15:
                obs_hk = _clamp(dp_obs / scale_obs + 0.15, 0.2, 6.0)
                self.prz_htr_k = self.prz_htr_k * 0.90 + obs_hk * 0.10
            if old_snap["prim_charging"] > 0.5 and prim_charging_on and avg_vent < 1.0 and avg_letdown < 2.0 and dfl_obs > 0.1:
                obs_ck = _clamp((dfl_obs - dt_core_obs * 0.14) / scale_obs, 0.2, 8.0)
                self.prz_charge_k = self.prz_charge_k * 0.90 + obs_ck * 0.10
            if avg_letdown >= 8.0 and avg_chg < 0.2 and abs(dt_core_obs) < 1.5 and dfl_obs < -0.1:
                obs_lk = _clamp((-dfl_obs / scale_obs) / (avg_letdown / 100.0), 0.2, 8.0)
                self.prz_letdown_k = self.prz_letdown_k * 0.90 + obs_lk * 0.10

            steam_sum_old = sum(olp["mscv"] + 0.8 * olp["byp"] for olp in old_snap["loops"].values())
            steam_sum_now = sum(lp["mscv"] + 0.8 * lp["bypass"] for lp in synced)
            avg_steam_w = 0.5 * (steam_sum_old + steam_sum_now)
            avg_d1_w = 0.5 * (old_snap["cond_pump_spd"] + (cond_pump_spd if cond_pump_on else 0.0))
            imbal_d1 = avg_steam_w * self.cond_steam_k - avg_d1_w
            dt_cnd_obs = cond_temp - old_snap["cond_temp"]
            if abs(imbal_d1) >= 4.0 and (imbal_d1 * dt_cnd_obs) > 0.05:
                obs_cck = _clamp((dt_cnd_obs / scale_obs) / imbal_d1, 0.04, 0.60)
                self.cond_cool_k = self.cond_cool_k * 0.90 + obs_cck * 0.10
            if vac_eff_obs > 0.5 and avg_omsi >= 8.0 and avg_ret < 85.0 and dvac_obs > 0.02:
                obs_vk = _clamp(((dvac_obs / scale_obs) + 0.08 + 0.0015 * avg_steam_w) / (avg_omsi / 100.0), 0.2, 8.0)
                self.cond_vac_k = self.cond_vac_k * 0.90 + obs_vk * 0.10
            if avg_cond_chg > 0.7 and avg_cond_drn < 2.0 and dcvol_obs > 0.1:
                obs_ik = _clamp(dcvol_obs / scale_obs, 0.2, 10.0)
                self.cond_inv_k = self.cond_inv_k * 0.90 + obs_ik * 0.10
            elif avg_cond_drn >= 8.0 and avg_cond_chg < 0.2 and dcvol_obs < -0.1:
                obs_ik = _clamp((-dcvol_obs / scale_obs) / (1.4 * avg_cond_drn / 100.0), 0.2, 10.0)
                self.cond_inv_k = self.cond_inv_k * 0.90 + obs_ik * 0.10

            # Baseline fisica PZR + Condensatore + Vuoto/Ejector (con NN disabilitata)
            saved_samples = self.nn.samples_seen
            self.nn.samples_seen = 0
            p_prz_phys, fl_prz_phys, t_cond_phys, vac_phys, cvol_phys, ret_phys = self._physics_wp_step(
                p_prz=np.array([old_snap["prz_press"]]),
                fl_prz=np.array([old_snap["prz_fill"]]),
                t_cond=np.array([old_snap["cond_temp"]]),
                vac_pct=np.array([old_snap["cond_vac_pct"]]),
                cond_vol=np.array([old_snap["cond_vol_pct"]]),
                ret_pct=np.array([old_snap["ret_pct"]]),
                dt_core=np.array([dt_core_obs]),
                htr_on=np.array([avg_htr]),
                spray_pct=np.array([avg_spray]),
                vent_pct=np.array([avg_vent]),
                charging_on=avg_chg,
                letdown_pct=avg_letdown,
                steam_tot=np.array([avg_steam_w]),
                d1_spd=np.array([avg_d1_w]),
                omsi_pct=avg_omsi,
                cond_chg_on=avg_cond_chg,
                cond_drain_pct=avg_cond_drn,
                prz_temp=old_snap["prz_temp"],
                prz_temp_op=old_snap["prz_temp_op"],
                vac_active=vac_eff_obs,
                dt=dt_obs,
            )
            self.nn.samples_seen = saved_samples

            res_prz_p = float(prz_press - p_prz_phys[0])
            res_prz_f = float(prz_fill - fl_prz_phys[0])
            res_cnd_t = float(cond_temp - t_cond_phys[0])
            res_vac_p = float(cond_vac_pct - vac_phys[0])
            res_cvol = float(cond_vol_pct - cvol_phys[0])
            res_ret = float(ret_pct - ret_phys[0])
            if (
                abs(res_prz_p) > 25.0
                or abs(res_prz_f) > 20.0
                or abs(res_cnd_t) > 20.0
                or abs(res_vac_p) > 20.0
                or abs(res_cvol) > 25.0
                or abs(res_ret) > 25.0
            ):
                continue

            for lp in synced:
                n = lp["num"]
                if n not in old_snap["loops"]:
                    continue
                olp = old_snap["loops"][n]
                k_id = str(n)
                mscv_k = float(model_params.get("loop_mscv_k", {}).get(k_id, 6.0))
                sec_flow = float(model_params.get("loop_sec_flow_per_pct", {}).get(k_id, 0.60))
                prim_ratio = float(model_params.get("loop_prim_per_mw", {}).get(k_id, 0.42))

                d_prim = lp["prim_pump"] - olp["prim"]
                d_sec = lp["sec_pump"] - olp["sec"]
                d_mscv = lp["mscv"] - olp["mscv"]
                d_byp = lp["bypass"] - olp["byp"]
                other_prim = sum(o["prim_pump"] for o in synced if o["num"] != n)

                saved_samples = self.nn.samples_seen
                self.nn.samples_seen = 0
                p_t, _, _, p_p, p_f, p_mw, _, _ = self._physics_step_vec(
                    core_temp=np.array([old_snap["core_temp"]]),
                    core_crit=np.array([old_snap["core_crit"]]),
                    rods=np.array([old_snap["rods"]]),
                    d_rods=np.array([d_rods]),
                    core_temp_op=old_snap["core_temp_op"],
                    fuel_avg=old_snap["fuel_avg"],
                    sec_press=np.array([olp["sec_press"]]),
                    fill_pct=np.array([olp["fill_pct"]]),
                    prim=np.array([olp["prim"]]),
                    sec=np.array([olp["sec"]]),
                    mscv=np.array([olp["mscv"]]),
                    byp=np.array([olp["byp"]]),
                    gen_mw=np.array([olp["gen_mw"]]),
                    inlet=np.array([olp["inlet"]]),
                    outlet=np.array([olp["outlet"]]),
                    d_prim=np.array([d_prim]),
                    d_sec=np.array([d_sec]),
                    d_mscv=np.array([d_mscv]),
                    d_byp=np.array([d_byp]),
                    other_prim_sum=other_prim,
                    rod_crit_gain=rod_gain,
                    temp_per_crit=tpc,
                    mscv_k=mscv_k,
                    sec_flow_per_pct=sec_flow,
                    prim_per_mw=prim_ratio,
                    dt=dt_obs,
                    prim_valv_k=float(olp.get("pv_k", 1.0)),
                    sec_valv_k=float(olp.get("sv_k", 1.0)),
                    prz_press=old_snap["prz_press"],
                    prz_fill=old_snap["prz_fill"],
                    prz_heaters=old_snap["prz_heaters"],
                    prz_spray_net=old_snap["prz_spray"] - old_snap["prz_vent"],
                    cond_temp=old_snap["cond_temp"],
                    cond_pump_spd=old_snap["cond_pump_spd"],
                    cond_vac_pct=old_snap["cond_vac_pct"],
                    prim_chg_on=old_snap["prim_charging"],
                    prim_letdown=old_snap["prim_letdown"],
                    prim_lvl=old_snap["prim_lvl"],
                    omsi_pct=old_snap["omsi"],
                    ret_pct=old_snap["ret_pct"],
                    cond_vol_pct=old_snap["cond_vol_pct"],
                    cond_chg_on=old_snap["cond_charging"],
                    cond_drain=old_snap["cond_drain"],
                )
                self.nn.samples_seen = saved_samples

                actual_mw = lp["gen_kw"] / 1000.0
                residual_y = np.array(
                    [
                        core_temp - float(p_t[0]),
                        lp["sec_press"] - float(p_p[0]),
                        lp["fill_pct"] - float(p_f[0]),
                        actual_mw - float(p_mw[0]),
                        res_prz_p,
                        res_prz_f,
                        res_cnd_t,
                        res_vac_p,
                        res_cvol,
                        res_ret,
                    ],
                    dtype=np.float64,
                )
                if np.any(np.abs(residual_y[:4]) > 22.0) or np.any(np.abs(residual_y[4:]) > 30.0):
                    continue

                x_feat = _encode_features(
                    core_temp=np.array([old_snap["core_temp"]]),
                    core_crit=np.array([old_snap["core_crit"]]),
                    rods=np.array([old_snap["rods"]]),
                    d_rods=np.array([0.0]),
                    fuel_avg=np.array([old_snap["fuel_avg"]]),
                    total_prim=np.array([olp["prim"] + other_prim]),
                    sec_press=np.array([olp["sec_press"]]),
                    fill_pct=np.array([olp["fill_pct"]]),
                    prim=np.array([olp["prim"]]),
                    sec=np.array([olp["sec"]]),
                    mscv=np.array([olp["mscv"]]),
                    byp=np.array([olp["byp"]]),
                    gen_mw=np.array([olp["gen_mw"]]),
                    d_prim=np.array([0.0]),
                    d_sec=np.array([0.0]),
                    d_mscv=np.array([0.0]),
                    d_byp=np.array([0.0]),
                    prz_press=old_snap["prz_press"],
                    prz_fill=old_snap["prz_fill"],
                    prz_heaters=old_snap["prz_heaters"],
                    prz_spray_net=old_snap["prz_spray"] - old_snap["prz_vent"],
                    cond_temp=old_snap["cond_temp"],
                    cond_pump_spd=old_snap["cond_pump_spd"],
                    cond_vac_pct=old_snap["cond_vac_pct"],
                    prim_chg_on=old_snap["prim_charging"],
                    prim_letdown=old_snap["prim_letdown"],
                    prim_lvl=old_snap["prim_lvl"],
                    omsi_pct=old_snap["omsi"],
                    ret_pct=old_snap["ret_pct"],
                    cond_vol_pct=old_snap["cond_vol_pct"],
                    cond_chg_on=old_snap["cond_charging"],
                    cond_drain=old_snap["cond_drain"],
                )[0]

                m_vec = np.ones(ResidualMLP.OUT_DIM, dtype=np.float64)
                self.replay_X.append(x_feat)
                self.replay_Y.append(residual_y)
                self.replay_M.append(m_vec)
                self.nn.samples_seen += 1
                self._append_dataset(x_feat, residual_y, m_vec)
                trained_any = True

        if trained_any and len(self.replay_X) >= 8:
            buf_n = len(self.replay_X)
            batch_sz = min(32, buf_n)
            X_all = np.array(self.replay_X, dtype=np.float64)
            Y_all = np.array(self.replay_Y, dtype=np.float64)
            M_all = np.array(self.replay_M, dtype=np.float64)
            for _ in range(3):
                idx = self._rng.choice(buf_n, size=batch_sz, replace=False)
                self.nn.train_batch(X_all[idx], Y_all[idx], lr=0.003, mask=M_all[idx])

            if (time.monotonic() - self._last_save_ts) >= 25.0:
                self._sync_wp_params()
                self.nn.save()
                self._last_save_ts = time.monotonic()

    def status_dict(self) -> dict[str, Any]:
        return {
            "arch": self.nn.ARCH_TAG,
            "samples": self.nn.samples_seen,
            "train_steps": self.nn.train_steps,
            "blend_pct": round(self.nn.blend * 100.0),
            "mae_temp": float(self.nn.mae_ema[0]),
            "mae_press": float(self.nn.mae_ema[1]),
            "mae_fill": float(self.nn.mae_ema[2]),
            "mae_mw": float(self.nn.mae_ema[3]),
            "mae_prz": float(self.nn.mae_ema[4]),
            "mae_cond": float(self.nn.mae_ema[6]),
            "mae_vac": float(self.nn.mae_ema[7]),
            "mae_cvol": float(self.nn.mae_ema[8]),
            "mae_ret": float(self.nn.mae_ema[9]),
            "val_temp": float(self.nn.val_mae[0]),
            "val_press": float(self.nn.val_mae[1]),
            "val_mw": float(self.nn.val_mae[3]),
            "prz_dp_dt": float(self.prz_dp_dt),
            "cond_steam_k": float(self.cond_steam_k),
            "prz_spray_k": float(self.prz_spray_k),
            "prz_htr_k": float(self.prz_htr_k),
            "prz_charge_k": float(self.prz_charge_k),
            "cond_cool_k": float(self.cond_cool_k),
            "prz_letdown_k": float(self.prz_letdown_k),
            "cond_vac_k": float(self.cond_vac_k),
            "cond_inv_k": float(self.cond_inv_k),
            "joint_multi_loop": True,
        }

    def optimize_plan(
        self,
        core_temp: float,
        core_temp_op: float,
        core_temp_max: float,
        core_crit: float,
        rods_pos: float,
        fuel_avg: float,
        demand_mw: float,
        loops_info: list[dict[str, Any]],
        model_params: dict[str, Any],
        max_power_event: bool = False,
        prz_press: float = 160.0,
        prz_press_op: float = 160.0,
        prz_temp: float = 350.0,
        prz_temp_op: float = 350.0,
        prz_fill: float = 55.0,
        prz_heaters: bool = True,
        primary_lvl: float = 95.0,
        cond_temp: float = 26.0,
        cond_press: float = 0.10,
        cond_pump_spd: float = 10.0,
        cond_pump_on: bool = True,
        linked_loops: bool = False,
        cond_pump_wear: float = 0.0,
        prz_spray: float = 0.0,
        prz_vent: float = 0.0,
        cond_vac_pct: float = 99.9,
        prim_charging_on: bool = False,
        align_mode: bool = False,
        prim_letdown_pct: float = 0.0,
        omsi_pct: float = 0.0,
        ret_pct: float = 50.0,
        cond_vol_pct: float = 50.0,
        cond_charging_on: bool = False,
        cond_drain_pct: float = 0.0,
        vac_pump_on: bool = False,
        vac_mode: str = "IDLE",
        prz_fill_op: float = 55.0,
        cond_vol_op: float = 50.0,
    ) -> dict[str, Any] | None:
        """
        Ottimizzatore MPC Congiunto Whole-Plant v4.0 (60s) con GERARCHIA PWR (Barre per ultime!):
        - Ottimizza TUTTI i loop attivi + Barre + Pump D1 + PZR (Spray/Heaters/Relief/Charging/Letdown) + Condensatore (OMSI/Charging/Drain).
        - Supporta sia LINK LOOP: ON, sia LINK LOOP: OFF (salva-usura), sia ALLINEAMENTO inter-loop prima del Link!
        """
        synced = [lp for lp in loops_info if lp["connected"] and not lp["in_maintenance"]]
        if synced and (demand_mw > 0.5 or max_power_event):
            mode = "max_power" if max_power_event else "grid"
            target_loops = synced
        else:
            avail = [lp for lp in loops_info if lp["installed"] and not lp["in_maintenance"] and lp["active"]]
            if not avail:
                avail = [lp for lp in loops_info if lp["installed"] and not lp["in_maintenance"]]
            if not avail:
                return {
                    "mode": "standby",
                    "rods_curr": rods_pos,
                    "d_rods": 0.0,
                    "d_cond_pump": 0.0,
                    "cond_pump_curr": cond_pump_spd,
                    "loops": [],
                    "demand_mw": demand_mw,
                    "linked_loops": False,
                    "align_mode": False,
                    "wear_load_split": {},
                    "nn_status": self.status_dict(),
                }
            mode = "recovery"
            target_loops = avail

        use_linked = bool(linked_loops and len(target_loops) >= 2)
        eff_align = bool(align_mode and (not use_linked) and len(target_loops) >= 2 and mode == "grid")
        tag_loops = "/".join(f"L{lp['num']}" for lp in target_loops)
        n_tgt = len(target_loops)

        target_mw_each = (demand_mw / n_tgt) if (mode == "grid" and demand_mw > 0.5) else 0.0
        loop_target_mw: dict[int, float] = {lp["num"]: target_mw_each for lp in target_loops}
        wear_load_split: dict[int, float] = {}
        if mode == "grid" and (not use_linked) and (not eff_align) and n_tgt >= 2 and demand_mw > 0.5:
            lw_map = {
                lp["num"]: max(float(lp.get("prim_wear") or 0.0), float(lp.get("sec_wear") or 0.0))
                for lp in target_loops
            }
            if (max(lw_map.values()) - min(lw_map.values())) >= 8.0:
                raw_w = {n: max(0.35, 1.0 - 0.0085 * lw_map[n]) for n in lw_map}
                sum_w = sum(raw_w.values())
                lo_s, hi_s = (0.30, 0.70) if n_tgt == 2 else (0.20, 0.55)
                shares = {n: _clamp(raw_w[n] / sum_w, lo_s, hi_s) for n in raw_w}
                sum_s = sum(shares.values())
                for n in shares:
                    loop_target_mw[n] = demand_mw * (shares[n] / sum_s)
                    wear_load_split[n] = round(loop_target_mw[n], 1)

        rod_gain = float(model_params.get("rod_crit_gain", 1.2))
        tpc = float(model_params.get("temp_per_crit", 0.35))

        # Impara dP/dT termico PZR e rapporto D1/vapore in tempo reale
        total_steam_now = sum(lp["mscv"] + 0.8 * lp["bypass"] for lp in target_loops)
        if cond_pump_on and 22.0 <= cond_temp <= 34.0 and total_steam_now >= 4.0 and cond_pump_spd >= 4.0:
            obs_ck = _clamp(cond_pump_spd / total_steam_now, 0.25, 2.5)
            self.cond_steam_k = self.cond_steam_k * 0.94 + obs_ck * 0.06
        if self._prev_wp is not None:
            dt_c = core_temp - self._prev_wp["core_temp"]
            dp_p = prz_press - self._prev_wp["prz_press"]
            if abs(dt_c) >= 3.0 and (dt_c * dp_p) > 0.3:
                obs_dp = _clamp(dp_p / dt_c, 0.12, 0.85)
                self.prz_dp_dt = self.prz_dp_dt * 0.90 + obs_dp * 0.10
                self._prev_wp = {"core_temp": core_temp, "prz_press": prz_press}
        else:
            self._prev_wp = {"core_temp": core_temp, "prz_press": prz_press}

        subcooling_now = float(_t_sat_water_vec(np.array([prz_press], dtype=np.float64))[0]) - core_temp
        allow_rods = (
            abs(core_temp - core_temp_op) > 16.0
            or abs(core_crit) > 0.9
            or core_temp > (core_temp_max - 90.0)
            or (core_temp > 120.0 and subcooling_now < 15.0)
        )
        big_rods = (
            abs(core_temp - core_temp_op) > 32.0
            or abs(core_crit) > 2.2
            or (core_temp > 120.0 and subcooling_now < 6.0)
        )

        # Limiti fisici per ciascun loop e valori medi peer (usati in LINK e in ALIGN)
        mean_prim = sum(lp["prim_pump"] for lp in target_loops) / n_tgt
        mean_sec = sum(lp["sec_pump"] for lp in target_loops) / n_tgt
        mean_mscv = sum(lp["mscv"] for lp in target_loops) / n_tgt
        mean_byp = sum(lp["bypass"] for lp in target_loops) / n_tgt
        prim_lo = 5.0 if core_temp > 80.0 else 0.0

        lp_bounds: list[dict[str, float]] = []
        for lp in target_loops:
            n = lp["num"]
            k_id = str(n)
            lp_tgt_mw = loop_target_mw.get(n, target_mw_each)
            if mode == "grid":
                allow_byp = (
                    (lp["sec_press"] > 80.0)
                    or (lp["torque"] > 92.0)
                    or ((lp["gen_kw"] / 1000.0) > lp_tgt_mw * 1.10)
                )
            elif mode == "max_power":
                allow_byp = (lp["sec_press"] > 84.0) or (lp["torque"] > 98.0)
            else:
                allow_byp = (lp["sec_press"] > 76.0) or (core_temp > core_temp_op + 18.0)
            lp_bounds.append(
                {
                    "prim_lo": prim_lo,
                    "prim_hi": lp["prim_pump"] if (lp["sec_press"] > 80.0 and core_temp < core_temp_op + 25.0) else 100.0,
                    "sec_lo": 0.0,
                    "sec_hi": 100.0,
                    "mscv_lo": 1.0 if mode in ("grid", "max_power") else float(lp["mscv"]),
                    "mscv_hi": (
                        float(lp["mscv"])
                        if (mode == "max_power" and (lp["torque"] >= 94.0 or lp["sec_press"] < 58.0))
                        else (100.0 if mode in ("grid", "max_power") else float(lp["mscv"]))
                    ),
                    "byp_lo": 0.0,
                    "byp_hi": 100.0 if allow_byp else float(lp["bypass"]),
                    "mscv_k": float(model_params.get("loop_mscv_k", {}).get(k_id, 6.0)),
                    "sec_flow": float(model_params.get("loop_sec_flow_per_pct", {}).get(k_id, 0.60)),
                    "prim_valv_k": _clamp(
                        min(float(lp.get("v_core_in", 100.0)), float(lp.get("v_core_out", 100.0)), float(lp.get("v_feed", 100.0))) / 100.0,
                        0.0,
                        1.0,
                    ),
                    "sec_valv_k": _clamp(
                        min(float(lp.get("v_cond_in", 100.0)), float(lp.get("v_cond_out", 100.0))) / 100.0,
                        0.0,
                        1.0,
                    ),
                }
            )

        if use_linked:
            lnk_p_hi = max(prim_lo, min(b["prim_hi"] for b in lp_bounds))
            lnk_m_hi = max(1.0, min(b["mscv_hi"] for b in lp_bounds))
            lnk_b_hi = max(0.0, min(b["byp_hi"] for b in lp_bounds))
            for b in lp_bounds:
                b["prim_hi"] = lnk_p_hi
                b["mscv_hi"] = lnk_m_hi if mode in ("grid", "max_power") else round(mean_mscv)
                b["byp_hi"] = lnk_b_hi

        # Costruzione candidati globali deterministici + multi-loop congiunti (Pass 1: N=360)
        det_rng = np.random.default_rng(777)
        n_cand = 360
        d_rods_grid = np.array([0.0]) if not allow_rods else (np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) if big_rods else np.array([-1.0, 0.0, 1.0]))
        c_rods = det_rng.choice(d_rods_grid, size=n_cand)
        c_rods = np.clip(rods_pos + c_rods, 0.0, 100.0) - rods_pos if allow_rods else np.zeros(n_cand, dtype=np.float64)

        d1_curr = cond_pump_spd if cond_pump_on else 0.0
        d1_needs_cool = (cond_temp > 34.0) or (cond_press > 0.16)
        d1_too_cold = bool(cond_pump_on and (cond_temp < 19.0) and (d1_curr > 10.0))
        if d1_needs_cool:
            d_d1_grid = np.array([-4.0, 0.0, 4.0, 8.0]) if cond_pump_on else np.array([0.0, 15.0])
        elif d1_too_cold:
            d_d1_grid = np.array([-6.0, -3.0, 0.0])
        else:
            d_d1_grid = np.array([0.0])
        c_td1 = (
            np.clip(d1_curr + det_rng.choice(d_d1_grid, size=n_cand), 0.0, 100.0)
            if len(d_d1_grid) > 1
            else np.full(n_cand, d1_curr, dtype=np.float64)
        )

        # Candidati PZR & Inventario Primario & Condensatore (filtrati da interlock deterministici)
        htr_curr = 1.0 if prz_heaters else 0.0
        p_chg_curr = 1.0 if prim_charging_on else 0.0
        c_chg_curr = 1.0 if cond_charging_on else 0.0
        primary_full_lock = (primary_lvl >= 98.0 and prz_fill >= 58.0)
        vac_eff_f = 1.0 if (vac_pump_on and vac_mode == "OPERATIONAL") else 0.0
        omsi_tunable = bool(vac_eff_f > 0.5 and ret_pct < 82.0)

        spray_grid = np.array([0.0, 10.0, 25.0, 50.0]) if (prz_press > prz_press_op + 8.0 or prz_spray > 0.5) else np.array([0.0])
        vent_grid = np.array([0.0, 15.0, 35.0]) if (prz_press > prz_press_op + 22.0 or prz_vent > 0.5) else np.array([0.0])
        htr_grid = np.array([0.0, 1.0]) if abs(prz_press - prz_press_op) > 8.0 else np.array([htr_curr])
        pchg_grid = (
            np.array([0.0, 1.0])
            if (not primary_full_lock and (prz_fill < prz_fill_op - 4.0 or primary_lvl < 92.0 or prim_charging_on))
            else np.array([0.0])
        )
        pltd_grid = (
            np.array([0.0, 10.0, 25.0, 50.0])
            if (prz_fill > prz_fill_op + 6.0 or primary_lvl > 99.5 or prim_letdown_pct > 0.5)
            else np.array([0.0])
        )
        omsi_grid = (
            np.array([0.0, 15.0, 35.0, 60.0])
            if (omsi_tunable and (cond_vac_pct < 98.5 or omsi_pct > 0.5))
            else np.array([omsi_pct])
        )
        cchg_grid = (
            np.array([0.0, 1.0])
            if (cond_vol_pct < cond_vol_op - 5.0 or cond_charging_on)
            else np.array([0.0])
        )
        cdrn_grid = (
            np.array([0.0, 15.0, 35.0, 60.0])
            if (cond_vol_pct > cond_vol_op + 6.0 or cond_drain_pct > 0.5)
            else np.array([0.0])
        )

        c_tspr = det_rng.choice(spray_grid, size=n_cand)
        c_tvent = det_rng.choice(vent_grid, size=n_cand)
        c_thtr = det_rng.choice(htr_grid, size=n_cand)
        c_tpchg = det_rng.choice(pchg_grid, size=n_cand)
        c_tpltd = det_rng.choice(pltd_grid, size=n_cand)
        c_tomsi = det_rng.choice(omsi_grid, size=n_cand)
        c_tcchg = det_rng.choice(cchg_grid, size=n_cand)
        c_tcdrn = det_rng.choice(cdrn_grid, size=n_cand)

        tp_mat = np.zeros((n_cand, n_tgt), dtype=np.float64)
        ts_mat = np.zeros((n_cand, n_tgt), dtype=np.float64)
        tm_mat = np.zeros((n_cand, n_tgt), dtype=np.float64)
        tb_mat = np.zeros((n_cand, n_tgt), dtype=np.float64)

        d_prim_grid = np.array([-5.0, -2.0, 0.0, 2.0, 5.0])
        d_sec_grid = np.array([-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0])
        d_mscv_grid = np.array([-3.0, -1.0, 0.0, 1.0, 3.0]) if mode in ("grid", "max_power") else np.array([0.0])
        d_byp_grid = np.array([-8.0, -4.0, 0.0, 4.0]) if mode in ("grid", "max_power") else np.array([-10.0, -4.0, 0.0, 4.0, 10.0])

        if use_linked:
            bp0 = lp_bounds[0]
            col_p = np.clip(round(mean_prim) + det_rng.choice(d_prim_grid, size=n_cand), bp0["prim_lo"], bp0["prim_hi"])
            col_s = np.clip(round(mean_sec) + det_rng.choice(d_sec_grid, size=n_cand), 0.0, 100.0)
            col_m = (
                np.clip(round(mean_mscv) + det_rng.choice(d_mscv_grid, size=n_cand), 1.0, bp0["mscv_hi"])
                if mode in ("grid", "max_power")
                else np.full(n_cand, round(mean_mscv), dtype=np.float64)
            )
            col_b = np.clip(round(mean_byp) + det_rng.choice(d_byp_grid, size=n_cand), 0.0, bp0["byp_hi"])
            for j in range(n_tgt):
                tp_mat[:, j] = col_p
                ts_mat[:, j] = col_s
                tm_mat[:, j] = col_m
                tb_mat[:, j] = col_b
        else:
            for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                p_ctr = lp["prim_pump"] + (0.45 * (mean_prim - lp["prim_pump"]) if eff_align else 0.0)
                s_ctr = lp["sec_pump"] + (0.45 * (mean_sec - lp["sec_pump"]) if eff_align else 0.0)
                m_ctr = lp["mscv"] + (0.55 * (mean_mscv - lp["mscv"]) if (eff_align and mode == "grid") else 0.0)
                b_ctr = lp["bypass"] + (0.55 * (mean_byp - lp["bypass"]) if eff_align else 0.0)
                tp_mat[:, j] = np.clip(np.round(p_ctr) + det_rng.choice(d_prim_grid, size=n_cand), bd["prim_lo"], bd["prim_hi"])
                ts_mat[:, j] = np.clip(np.round(s_ctr) + det_rng.choice(d_sec_grid, size=n_cand), 0.0, 100.0)
                if mode in ("grid", "max_power"):
                    tm_mat[:, j] = np.clip(np.round(m_ctr) + det_rng.choice(d_mscv_grid, size=n_cand), 1.0, bd["mscv_hi"])
                else:
                    tm_mat[:, j] = lp["mscv"]
                tb_mat[:, j] = np.clip(np.round(b_ctr) + det_rng.choice(d_byp_grid, size=n_cand), 0.0, bd["byp_hi"])

            # Aggiungi mosse coordinate esplicite verso convergenza peer quando eff_align == True
            if eff_align:
                for k_al in range(1, min(32, n_cand)):
                    frac = 0.25 + 0.75 * (k_al / 32.0)
                    for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                        tp_mat[k_al, j] = _clamp(round(lp["prim_pump"] + frac * (mean_prim - lp["prim_pump"])), bd["prim_lo"], bd["prim_hi"])
                        ts_mat[k_al, j] = _clamp(round(lp["sec_pump"] + frac * (mean_sec - lp["sec_pump"])), 0.0, 100.0)
                        tm_mat[k_al, j] = _clamp(round(lp["mscv"] + frac * (mean_mscv - lp["mscv"])), 1.0, bd["mscv_hi"])
                        tb_mat[k_al, j] = _clamp(round(lp["bypass"] + frac * (mean_byp - lp["bypass"])), 0.0, bd["byp_hi"])

        # Indices 1..120 = candidati SPARSIFIED puliti (1-2 leve sole da HOLD per evitare piani rumorosi)
        n_sp = min(120, n_cand - 1)
        c_rods[1 : 1 + n_sp] = 0.0
        c_td1[1 : 1 + n_sp] = d1_curr
        c_tspr[1 : 1 + n_sp] = prz_spray
        c_tvent[1 : 1 + n_sp] = prz_vent
        c_thtr[1 : 1 + n_sp] = htr_curr
        c_tpchg[1 : 1 + n_sp] = p_chg_curr
        c_tpltd[1 : 1 + n_sp] = prim_letdown_pct
        c_tomsi[1 : 1 + n_sp] = omsi_pct
        c_tcchg[1 : 1 + n_sp] = c_chg_curr
        c_tcdrn[1 : 1 + n_sp] = cond_drain_pct
        for j, lp in enumerate(target_loops):
            tp_mat[1 : 1 + n_sp, j] = lp["prim_pump"]
            ts_mat[1 : 1 + n_sp, j] = lp["sec_pump"]
            tm_mat[1 : 1 + n_sp, j] = lp["mscv"]
            tb_mat[1 : 1 + n_sp, j] = lp["bypass"]

        for k_s in range(1, 1 + n_sp):
            if k_s <= 25:
                # Solo pompa secondaria (bilancio portata WATER IN vs STEAM OUT)
                if use_linked:
                    bd0 = lp_bounds[0]
                    v_s = _clamp(round(mean_sec + det_rng.choice([-8.0, -5.0, -3.0, -2.0, 2.0, 3.0, 5.0, 8.0])), 0.0, 100.0)
                    ts_mat[k_s, :] = v_s
                else:
                    j_pick = int(det_rng.integers(0, n_tgt)) if k_s <= 18 else -1
                    for j, lp in enumerate(target_loops):
                        if j_pick == -1 or j == j_pick:
                            ts_mat[k_s, j] = _clamp(round(lp["sec_pump"] + det_rng.choice([-8.0, -5.0, -3.0, -2.0, 2.0, 3.0, 5.0, 8.0])), 0.0, 100.0)
            elif k_s <= 45:
                # Solo pompa primaria
                if use_linked:
                    bd0 = lp_bounds[0]
                    v_p = _clamp(round(mean_prim + det_rng.choice([-6.0, -4.0, -2.0, 2.0, 4.0, 6.0])), bd0["prim_lo"], bd0["prim_hi"])
                    tp_mat[k_s, :] = v_p
                else:
                    j_pick = int(det_rng.integers(0, n_tgt)) if k_s <= 38 else -1
                    for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                        if j_pick == -1 or j == j_pick:
                            tp_mat[k_s, j] = _clamp(round(lp["prim_pump"] + det_rng.choice([-6.0, -4.0, -2.0, 2.0, 4.0, 6.0])), bd["prim_lo"], bd["prim_hi"])
            elif k_s <= 60 and mode in ("grid", "max_power"):
                # Solo MSCV
                if use_linked:
                    bd0 = lp_bounds[0]
                    v_m = _clamp(round(mean_mscv + det_rng.choice([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])), 1.0, bd0["mscv_hi"])
                    tm_mat[k_s, :] = v_m
                else:
                    j_pick = int(det_rng.integers(0, n_tgt)) if k_s <= 54 else -1
                    for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                        if j_pick == -1 or j == j_pick:
                            tm_mat[k_s, j] = _clamp(round(lp["mscv"] + det_rng.choice([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])), 1.0, bd["mscv_hi"])
            elif k_s <= 88:
                # 2 leve coordinate (Prim+Sec o Sec+MSCV)
                if use_linked:
                    bd0 = lp_bounds[0]
                    ts_mat[k_s, :] = _clamp(round(mean_sec + det_rng.choice([-6.0, -3.0, 3.0, 6.0])), 0.0, 100.0)
                    if k_s <= 74 or mode not in ("grid", "max_power"):
                        tp_mat[k_s, :] = _clamp(round(mean_prim + det_rng.choice([-5.0, -2.0, 2.0, 5.0])), bd0["prim_lo"], bd0["prim_hi"])
                    else:
                        tm_mat[k_s, :] = _clamp(round(mean_mscv + det_rng.choice([-2.0, -1.0, 1.0, 2.0])), 1.0, bd0["mscv_hi"])
                else:
                    for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                        ts_mat[k_s, j] = _clamp(round(lp["sec_pump"] + det_rng.choice([-6.0, -3.0, 0.0, 3.0, 6.0])), 0.0, 100.0)
                        if k_s <= 74 or mode not in ("grid", "max_power"):
                            tp_mat[k_s, j] = _clamp(round(lp["prim_pump"] + det_rng.choice([-4.0, -2.0, 0.0, 2.0, 4.0])), bd["prim_lo"], bd["prim_hi"])
                        else:
                            tm_mat[k_s, j] = _clamp(round(lp["mscv"] + det_rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0])), 1.0, bd["mscv_hi"])
            elif k_s <= 104 and mode in ("grid", "max_power"):
                # 2 leve Prim+MSCV
                for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                    tp_mat[k_s, j] = _clamp(round(lp["prim_pump"] + det_rng.choice([-4.0, -2.0, 2.0, 4.0])), bd["prim_lo"], bd["prim_hi"])
                    tm_mat[k_s, j] = _clamp(round(lp["mscv"] + det_rng.choice([-2.0, -1.0, 1.0, 2.0])), 1.0, bd["mscv_hi"])
            else:
                # Singola leva ausiliaria (se abilitata)
                pick_aux = k_s % 5
                if pick_aux == 0 and allow_rods:
                    dr_a = float(det_rng.choice(d_rods_grid))
                    c_rods[k_s] = _clamp(rods_pos + dr_a, 0.0, 100.0) - rods_pos
                elif pick_aux == 1 and len(d_d1_grid) > 1:
                    c_td1[k_s] = _clamp(d1_curr + float(det_rng.choice(d_d1_grid)), 0.0, 100.0)
                elif pick_aux == 2 and (len(spray_grid) > 1 or len(htr_grid) > 1 or len(vent_grid) > 1):
                    c_tspr[k_s] = float(det_rng.choice(spray_grid))
                    c_thtr[k_s] = float(det_rng.choice(htr_grid))
                    c_tvent[k_s] = float(det_rng.choice(vent_grid))
                elif pick_aux == 3 and (len(pchg_grid) > 1 or len(pltd_grid) > 1):
                    c_tpchg[k_s] = float(det_rng.choice(pchg_grid))
                    c_tpltd[k_s] = float(det_rng.choice(pltd_grid))
                elif pick_aux == 4 and (len(omsi_grid) > 1 or len(cchg_grid) > 1 or len(cdrn_grid) > 1):
                    c_tomsi[k_s] = float(det_rng.choice(omsi_grid))
                    c_tcchg[k_s] = float(det_rng.choice(cchg_grid))
                    c_tcdrn[k_s] = float(det_rng.choice(cdrn_grid))

        # Indice 0: hold su tutto l'impianto
        c_rods[0] = 0.0
        c_td1[0] = d1_curr
        c_tspr[0] = prz_spray
        c_tvent[0] = prz_vent
        c_thtr[0] = htr_curr
        c_tpchg[0] = p_chg_curr
        c_tpltd[0] = prim_letdown_pct
        c_tomsi[0] = omsi_pct
        c_tcchg[0] = c_chg_curr
        c_tcdrn[0] = cond_drain_pct
        for j, lp in enumerate(target_loops):
            tp_mat[0, j] = lp["prim_pump"]
            ts_mat[0, j] = lp["sec_pump"]
            tm_mat[0, j] = lp["mscv"]
            tb_mat[0, j] = lp["bypass"]

        def _eval_joint(
            vr: np.ndarray,
            tp_m: np.ndarray,
            ts_m: np.ndarray,
            tm_m: np.ndarray,
            tb_m: np.ndarray,
            td1: np.ndarray,
            tspr: np.ndarray,
            thtr: np.ndarray,
            tvent: np.ndarray,
            tpchg: np.ndarray,
            tpltd: np.ndarray,
            tomsi: np.ndarray,
            tcchg: np.ndarray,
            tcdrn: np.ndarray,
        ) -> tuple[np.ndarray, dict[str, Any]]:
            m = vr.shape[0]
            zeros = np.zeros(m, dtype=np.float64)
            c_core = np.zeros(m, dtype=np.float64)
            c_prz = np.zeros(m, dtype=np.float64)
            c_cond = np.zeros(m, dtype=np.float64)
            c_sg = np.zeros(m, dtype=np.float64)
            c_wear = np.zeros(m, dtype=np.float64)
            c_grid = np.zeros(m, dtype=np.float64)
            c_align = np.zeros(m, dtype=np.float64)
            c_effort = np.zeros(m, dtype=np.float64)

            t_c = np.full(m, core_temp, dtype=np.float64)
            cr = np.full(m, core_crit, dtype=np.float64)
            rd = np.full(m, rods_pos, dtype=np.float64)
            p_prz = np.full(m, prz_press, dtype=np.float64)
            fl_prz = np.full(m, prz_fill, dtype=np.float64)
            t_cnd = np.full(m, cond_temp, dtype=np.float64)
            vac_c = np.full(m, cond_vac_pct, dtype=np.float64)
            c_vol = np.full(m, cond_vol_pct, dtype=np.float64)
            ret_c = np.full(m, ret_pct, dtype=np.float64)

            sp_l = [np.full(m, lp["sec_press"], dtype=np.float64) for lp in target_loops]
            fl_l = [np.full(m, lp["fill_pct"], dtype=np.float64) for lp in target_loops]
            mw_l = [np.full(m, lp["gen_kw"] / 1000.0, dtype=np.float64) for lp in target_loops]
            pr_l = [np.full(m, lp["prim_pump"], dtype=np.float64) for lp in target_loops]
            sc_l = [np.full(m, lp["sec_pump"], dtype=np.float64) for lp in target_loops]
            ms_l = [np.full(m, lp["mscv"], dtype=np.float64) for lp in target_loops]
            by_l = [np.full(m, lp["bypass"], dtype=np.float64) for lp in target_loops]
            in_l = [np.full(m, lp["inlet"], dtype=np.float64) for lp in target_loops]
            out_l = [np.full(m, lp["outlet"], dtype=np.float64) for lp in target_loops]
            ev_l = [np.full(m, float(lp.get("evaporated", 0.0)), dtype=np.float64) for lp in target_loops]

            vp_l = [tp_m[:, j] - target_loops[j]["prim_pump"] for j in range(n_tgt)]
            vs_l = [ts_m[:, j] - target_loops[j]["sec_pump"] for j in range(n_tgt)]
            vm_l = [
                (tm_m[:, j] - target_loops[j]["mscv"]) if mode in ("grid", "max_power") else zeros
                for j in range(n_tgt)
            ]
            vb_l = [tb_m[:, j] - target_loops[j]["bypass"] for j in range(n_tgt)]

            for step_i in range(HORIZON_STEPS):
                dr_s = vr if step_i == 0 else zeros
                sum_eff_dp = np.zeros(m, dtype=np.float64)
                if step_i == 0:
                    for j in range(n_tgt):
                        sum_eff_dp += vp_l[j] * lp_bounds[j]["prim_valv_k"]

                t_c_prev = t_c
                t_c, cr, rd = self._physics_core_step(
                    t_c, cr, rd, dr_s, sum_eff_dp, core_temp_op, rod_gain, tpc, STEP_DT
                )

                total_prim_now = np.zeros(m, dtype=np.float64)
                for j in range(n_tgt):
                    total_prim_now += pr_l[j]

                tot_steam_s = np.zeros(m, dtype=np.float64)
                res_tc_acc = np.zeros(m, dtype=np.float64)
                res_prz_p_acc = np.zeros(m, dtype=np.float64)
                res_prz_f_acc = np.zeros(m, dtype=np.float64)
                res_cnd_t_acc = np.zeros(m, dtype=np.float64)
                res_vac_acc = np.zeros(m, dtype=np.float64)
                res_cvol_acc = np.zeros(m, dtype=np.float64)
                res_ret_acc = np.zeros(m, dtype=np.float64)
                d1_step = td1 if step_i >= 0 else zeros

                for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                    dp_s = vp_l[j] if step_i == 0 else zeros
                    ds_s = vs_l[j] if step_i == 0 else zeros
                    dm_s = vm_l[j] if step_i == 0 else zeros
                    db_s = vb_l[j] if step_i == 0 else zeros

                    sp_n, fl_n, mw_n, in_n, out_n = self._physics_loop_step(
                        t_c,
                        sp_l[j],
                        fl_l[j],
                        pr_l[j],
                        sc_l[j],
                        ms_l[j],
                        by_l[j],
                        mw_l[j],
                        out_l[j],
                        dp_s,
                        ds_s,
                        dm_s,
                        db_s,
                        bd["mscv_k"],
                        bd["sec_flow"],
                        STEP_DT,
                        bd["prim_valv_k"],
                        bd["sec_valv_k"],
                        in_l[j],
                    )
                    # Passa i controlli ausiliari baseline correnti alla NN per evitare sfruttamenti spuri su D1/PZR
                    X_j = _encode_features(
                        core_temp=t_c_prev,
                        core_crit=cr,
                        rods=rd,
                        d_rods=zeros,
                        fuel_avg=np.full(m, fuel_avg, dtype=np.float64),
                        total_prim=total_prim_now,
                        sec_press=sp_l[j],
                        fill_pct=fl_l[j],
                        prim=pr_l[j],
                        sec=sc_l[j],
                        mscv=ms_l[j],
                        byp=by_l[j],
                        gen_mw=mw_l[j],
                        d_prim=zeros,
                        d_sec=zeros,
                        d_mscv=zeros,
                        d_byp=zeros,
                        prz_press=p_prz,
                        prz_fill=fl_prz,
                        prz_heaters=htr_curr,
                        prz_spray_net=prz_spray - prz_vent,
                        cond_temp=t_cnd,
                        cond_pump_spd=d1_curr,
                        cond_vac_pct=vac_c,
                        prim_chg_on=p_chg_curr,
                        prim_letdown=prim_letdown_pct,
                        prim_lvl=primary_lvl,
                        omsi_pct=omsi_pct,
                        ret_pct=ret_c,
                        cond_vol_pct=c_vol,
                        cond_chg_on=c_chg_curr,
                        cond_drain=cond_drain_pct,
                    )
                    res_j = self.nn.predict_residual(X_j)
                    res_tc_acc += res_j[:, 0]
                    res_prz_p_acc += res_j[:, 4]
                    res_prz_f_acc += res_j[:, 5]
                    res_cnd_t_acc += res_j[:, 6]
                    res_vac_acc += res_j[:, 7]
                    res_cvol_acc += res_j[:, 8]
                    res_ret_acc += res_j[:, 9]

                    sp_l[j] = np.clip(sp_n + res_j[:, 1], 1.0, 125.0)
                    fl_l[j] = np.clip(fl_n + res_j[:, 2], 0.0, 100.0)
                    mw_l[j] = np.clip(mw_n + res_j[:, 3], 0.0, 450.0)
                    in_l[j] = in_n
                    out_l[j] = out_n

                    if step_i == 0:
                        pr_l[j] = np.clip(pr_l[j] + vp_l[j], bd["prim_lo"], bd["prim_hi"])
                        sc_l[j] = np.clip(sc_l[j] + vs_l[j], 0.0, 100.0)
                        if mode in ("grid", "max_power"):
                            ms_l[j] = np.clip(ms_l[j] + vm_l[j], 1.0, bd["mscv_hi"])
                        by_l[j] = np.clip(by_l[j] + vb_l[j], 0.0, bd["byp_hi"])
                        if lp.get("evaporated", 0.0) > 0.2 and lp["prim_pump"] >= 2.0:
                            ev_l[j] = np.maximum(0.0, ev_l[j] * (pr_l[j] / max(2.0, lp["prim_pump"])))

                    tot_steam_s += ms_l[j] + 0.8 * by_l[j]

                t_c = np.clip(t_c + res_tc_acc / n_tgt, 20.0, 1100.0)
                p_prz_raw, fl_prz_raw, t_cnd_raw, vac_raw, cvol_raw, ret_raw = self._physics_wp_step(
                    p_prz,
                    fl_prz,
                    t_cnd,
                    vac_c,
                    c_vol,
                    ret_c,
                    t_c - t_c_prev,
                    thtr,
                    tspr,
                    tvent,
                    tpchg,
                    tpltd,
                    tot_steam_s,
                    d1_step,
                    tomsi,
                    tcchg,
                    tcdrn,
                    prz_temp,
                    prz_temp_op,
                    vac_active=vac_eff_f,
                    dt=STEP_DT,
                )
                p_prz = np.clip(p_prz_raw + res_prz_p_acc / n_tgt, 1.0, 260.0)
                fl_prz = np.clip(fl_prz_raw + res_prz_f_acc / n_tgt, 0.0, 100.0)
                t_cnd = np.clip(t_cnd_raw + res_cnd_t_acc / n_tgt, 12.0, 98.0)
                vac_c = np.clip(vac_raw + res_vac_acc / n_tgt, 0.0, 100.0)
                c_vol = np.clip(cvol_raw + res_cvol_acc / n_tgt, 0.0, 100.0)
                ret_c = np.clip(ret_raw + res_ret_acc / n_tgt, 0.0, 100.0)

                w_t = 0.5 + 0.5 * step_i
                core_w = 0.05 if mode in ("grid", "max_power") else 0.09
                crit_w = 1.9 if mode in ("grid", "max_power") else 2.8
                c_core += w_t * (core_w * (t_c - core_temp_op) ** 2 + crit_w * (cr ** 2))
                c_core += 250.0 * np.maximum(0.0, t_c - (core_temp_max - 80.0)) ** 2

                # Pressurizer, Livello PZR & Subcooling Margin
                if core_temp > 120.0:
                    subc = _t_sat_water_vec(p_prz) - t_c
                    c_prz += w_t * (
                        1.8 * np.maximum(0.0, 20.0 - subc) ** 2
                        + 12.0 * np.maximum(0.0, 10.0 - subc) ** 2
                    )
                c_prz += w_t * (
                    0.045 * (p_prz - prz_press_op) ** 2
                    + 1.4 * np.maximum(0.0, p_prz - 190.0) ** 2
                    + 0.06 * (fl_prz - prz_fill_op) ** 2
                    + 1.2 * np.maximum(0.0, fl_prz - 78.0) ** 2
                    + 1.2 * np.maximum(0.0, 28.0 - fl_prz) ** 2
                )
                if primary_full_lock:
                    c_prz += 90.0 * np.maximum(0.0, primary_lvl - 97.5) * tpchg

                # Condenser Temp, Vuoto, Inventario C2 & D1 wear
                cnd_tgt = 34.0 if cond_pump_wear >= 60.0 else 33.0
                c_cond += w_t * (
                    0.04 * np.maximum(0.0, t_cnd - cnd_tgt) ** 2
                    + 0.35 * np.maximum(0.0, t_cnd - 38.0) ** 2
                    + 0.025 * np.maximum(0.0, 19.0 - t_cnd) ** 2
                    + 0.35 * np.maximum(0.0, 99.0 - vac_c) ** 2
                    + 0.05 * (c_vol - cond_vol_op) ** 2
                    + 0.12 * np.maximum(0.0, ret_c - 80.0) ** 2
                )
                d1_w_mult = 1.0 + 2.5 * (cond_pump_wear / 100.0)
                c_cond += w_t * 0.00035 * d1_w_mult * np.maximum(0.0, d1_step - 35.0) ** 2

                # Per-loop SG + MW + Wear
                sum_mw = np.zeros(m, dtype=np.float64)
                for j, lp in enumerate(target_loops):
                    sp_j, fl_j, mw_j = sp_l[j], fl_l[j], mw_l[j]
                    in_j, out_j = in_l[j], out_l[j]
                    pr_j, sc_j, by_j = pr_l[j], sc_l[j], by_l[j]
                    sum_mw += mw_j

                    tgt_inl = out_j * np.clip(1.0 + (50.0 - fl_j) * 0.012, 0.60, 1.40)
                    c_sg += w_t * (0.95 * (in_j - tgt_inl) ** 2)
                    if mode == "grid" and core_temp <= core_temp_op + 16.0:
                        c_sg += w_t * 0.08 * np.maximum(0.0, ev_l[j] - np.maximum(4.0, out_j * 1.5)) ** 2

                    if mode == "grid":
                        lp_tgt = loop_target_mw.get(lp["num"], target_mw_each)
                        if wear_load_split:
                            c_grid += w_t * (0.14 * (mw_j - lp_tgt) ** 2)
                        c_sg += w_t * (0.04 * (sp_j - 72.0) ** 2)
                        c_sg += w_t * 1.5 * np.maximum(0.0, 48.0 - sp_j) ** 2
                        c_sg += w_t * 3.0 * np.maximum(0.0, sp_j - 82.0) ** 2
                        c_sg += w_t * (0.05 * (fl_j - 50.0) ** 2)
                        c_sg += w_t * 2.5 * np.maximum(0.0, 38.0 - fl_j) ** 2
                        c_sg += w_t * 2.0 * np.maximum(0.0, fl_j - 68.0) ** 2
                        c_sg += w_t * (0.22 * by_j + 0.015 * (by_j ** 2))
                    elif mode == "max_power":
                        c_grid += w_t * (-0.55 * mw_j)
                        c_sg += w_t * (0.05 * (sp_j - 75.0) ** 2)
                        c_sg += w_t * 2.5 * np.maximum(0.0, 56.0 - sp_j) ** 2
                        c_sg += w_t * 4.0 * np.maximum(0.0, sp_j - 84.0) ** 2
                        c_sg += w_t * (0.06 * (fl_j - 50.0) ** 2)
                        c_sg += w_t * 3.0 * np.maximum(0.0, 38.0 - fl_j) ** 2
                        c_sg += w_t * 2.0 * np.maximum(0.0, fl_j - 68.0) ** 2
                        c_sg += w_t * (0.35 * by_j + 0.02 * (by_j ** 2))
                    else:
                        c_sg += w_t * (0.09 * (sp_j - 68.0) ** 2)
                        c_sg += w_t * 2.0 * np.maximum(0.0, 52.0 - sp_j) ** 2
                        c_sg += w_t * 4.0 * np.maximum(0.0, sp_j - 80.0) ** 2
                        c_sg += w_t * (0.07 * (fl_j - 50.0) ** 2)
                        c_sg += w_t * 2.5 * np.maximum(0.0, 38.0 - fl_j) ** 2
                        c_sg += w_t * 2.2 * np.maximum(0.0, fl_j - 68.0) ** 2
                        if lp_bounds[j]["byp_hi"] <= lp["bypass"]:
                            c_sg += w_t * (0.12 * by_j + 0.008 * (by_j ** 2))

                    c_wear += _pump_wear_penalty(
                        pr_j,
                        sc_j,
                        float(lp.get("prim_wear") or 0.0),
                        float(lp.get("sec_wear") or 0.0),
                        core_temp,
                        core_temp_op,
                        w_t,
                    )

                # Rete elettrica congiunta totale (MW di tutti i loop sommati)
                if mode == "grid":
                    mw_err = sum_mw - demand_mw
                    c_grid += w_t * (0.48 * (mw_err ** 2))
                    c_grid += w_t * 4.5 * np.maximum(0.0, demand_mw * 0.90 - sum_mw) ** 2
                    c_grid += w_t * 6.5 * np.maximum(0.0, sum_mw - demand_mw * 1.10) ** 2
                    c_grid += w_t * 0.40 * np.maximum(0.0, sum_mw - demand_mw)

                # Convergenza inter-loop in fase align prima del link
                if eff_align and n_tgt >= 2:
                    p_stack = np.stack(pr_l, axis=1)
                    s_stack = np.stack(sc_l, axis=1)
                    m_stack = np.stack(ms_l, axis=1)
                    b_stack = np.stack(by_l, axis=1)
                    sp_stack = np.stack(sp_l, axis=1)
                    fl_stack = np.stack(fl_l, axis=1)
                    c_align += w_t * (
                        0.28 * np.sum((p_stack - np.mean(p_stack, axis=1, keepdims=True)) ** 2, axis=1)
                        + 0.18 * np.sum((s_stack - np.mean(s_stack, axis=1, keepdims=True)) ** 2, axis=1)
                        + 0.90 * np.sum((m_stack - np.mean(m_stack, axis=1, keepdims=True)) ** 2, axis=1)
                        + 0.16 * np.sum((b_stack - np.mean(b_stack, axis=1, keepdims=True)) ** 2, axis=1)
                        + 0.06 * np.sum((sp_stack - np.mean(sp_stack, axis=1, keepdims=True)) ** 2, axis=1)
                        + 0.04 * np.sum((fl_stack - np.mean(fl_stack, axis=1, keepdims=True)) ** 2, axis=1)
                    )

            # Penalità ampiezza manovra + sparsità L0 (evita piani affollati)
            n_moved = (
                (np.abs(vr) >= 0.5).astype(np.float64)
                + (np.abs(td1 - d1_curr) >= 2.5).astype(np.float64)
                + (np.abs(tspr - prz_spray) >= 3.0).astype(np.float64)
                + (np.abs(tvent - prz_vent) >= 3.0).astype(np.float64)
                + (np.abs(thtr - htr_curr) >= 0.5).astype(np.float64)
                + (np.abs(tpchg - p_chg_curr) >= 0.5).astype(np.float64)
                + (np.abs(tpltd - prim_letdown_pct) >= 3.0).astype(np.float64)
                + (np.abs(tomsi - omsi_pct) >= 4.0).astype(np.float64)
                + (np.abs(tcchg - c_chg_curr) >= 0.5).astype(np.float64)
                + (np.abs(tcdrn - cond_drain_pct) >= 4.0).astype(np.float64)
            )
            c_effort += (
                16.0 * (vr ** 2)
                + 0.14 * (td1 - d1_curr) ** 2
                + 0.08 * (tspr - prz_spray) ** 2
                + 0.20 * (tvent - prz_vent) ** 2
                + 1.8 * np.abs(thtr - htr_curr)
                + 1.8 * np.abs(tpchg - p_chg_curr)
                + 0.06 * (tpltd - prim_letdown_pct) ** 2
                + 0.04 * (tomsi - omsi_pct) ** 2
                + 1.6 * np.abs(tcchg - c_chg_curr)
                + 0.06 * (tcdrn - cond_drain_pct) ** 2
            )
            for j in range(n_tgt):
                c_effort += (
                    0.45 * (vp_l[j] ** 2)
                    + 0.055 * (vs_l[j] ** 2)
                    + 0.22 * (vm_l[j] ** 2)
                    + 0.075 * (vb_l[j] ** 2)
                )
                if (not use_linked) or j == 0:
                    n_moved = n_moved + (
                        (np.abs(vp_l[j]) >= 1.5).astype(np.float64)
                        + (np.abs(vs_l[j]) >= 1.5).astype(np.float64)
                        + (np.abs(vm_l[j]) >= 0.5).astype(np.float64)
                        + (np.abs(vb_l[j]) >= 2.0).astype(np.float64)
                    )
            c_effort += 8.0 * n_moved + 25.0 * np.maximum(0.0, n_moved - 3.0)

            tot_cost = c_core + c_prz + c_cond + c_sg + c_wear + c_grid + c_align + c_effort
            return tot_cost, {
                "t_c": t_c,
                "p_prz": p_prz,
                "fl_prz": fl_prz,
                "t_cnd": t_cnd,
                "vac_c": vac_c,
                "c_vol": c_vol,
                "ret_c": ret_c,
                "sp_l": sp_l,
                "fl_l": fl_l,
                "mw_l": mw_l,
                "breakdown": {
                    "core": c_core,
                    "grid": c_grid,
                    "sg": c_sg,
                    "prz": c_prz,
                    "cond": c_cond,
                    "wear": c_wear,
                    "align": c_align,
                    "effort": c_effort,
                },
            }

        # Pass 1: valutazione congiunta globale
        costs, p1 = _eval_joint(
            c_rods, tp_mat, ts_mat, tm_mat, tb_mat, c_td1, c_tspr, c_thtr, c_tvent,
            c_tpchg, c_tpltd, c_tomsi, c_tcchg, c_tcdrn,
        )

        # Pass 2 (CEM raffinamento locale attorno ai Top-16 congiunti)
        top_idx = np.argsort(costs)[:16]
        ref_n = 120
        bp_pick = det_rng.choice(top_idx, size=ref_n)
        r_rods = (
            np.clip(
                rods_pos + np.round(np.clip(c_rods[bp_pick] + det_rng.choice([-1.0, 0.0, 1.0], size=ref_n), -2.0 if big_rods else -1.0, 2.0 if big_rods else 1.0)),
                0.0,
                100.0,
            ) - rods_pos
            if allow_rods
            else np.zeros(ref_n, dtype=np.float64)
        )
        r_td1 = (
            np.round(np.clip(c_td1[bp_pick] + det_rng.choice([-3.0, 0.0, 3.0], size=ref_n), 0.0, 100.0))
            if len(d_d1_grid) > 1
            else np.full(ref_n, d1_curr, dtype=np.float64)
        )
        r_tspr = det_rng.choice(spray_grid, size=ref_n)
        r_tvent = det_rng.choice(vent_grid, size=ref_n)
        r_thtr = c_thtr[bp_pick].copy()
        r_tpchg = c_tpchg[bp_pick].copy()
        r_tpltd = det_rng.choice(pltd_grid, size=ref_n)
        r_tomsi = det_rng.choice(omsi_grid, size=ref_n)
        r_tcchg = c_tcchg[bp_pick].copy()
        r_tcdrn = det_rng.choice(cdrn_grid, size=ref_n)

        rtp_mat = np.zeros((ref_n, n_tgt), dtype=np.float64)
        rts_mat = np.zeros((ref_n, n_tgt), dtype=np.float64)
        rtm_mat = np.zeros((ref_n, n_tgt), dtype=np.float64)
        rtb_mat = np.zeros((ref_n, n_tgt), dtype=np.float64)
        def _refine_vec(base: np.ndarray, curr_ref: float, step_choices: list[float], lo: float, hi: float) -> np.ndarray:
            delta = det_rng.choice(step_choices, size=ref_n)
            unchanged = np.abs(base - curr_ref) < 0.5
            delta = np.where(unchanged, 0.0, delta)
            return np.round(np.clip(base + delta, lo, hi))

        if use_linked:
            bd0 = lp_bounds[0]
            col_p = _refine_vec(tp_mat[bp_pick, 0], round(mean_prim), [-2.0, -1.0, 0.0, 1.0, 2.0], bd0["prim_lo"], bd0["prim_hi"])
            col_s = _refine_vec(ts_mat[bp_pick, 0], round(mean_sec), [-3.0, -1.0, 0.0, 1.0, 3.0], 0.0, 100.0)
            col_m = (
                _refine_vec(tm_mat[bp_pick, 0], round(mean_mscv), [-1.0, 0.0, 1.0], 1.0, bd0["mscv_hi"])
                if mode in ("grid", "max_power")
                else tm_mat[bp_pick, 0].copy()
            )
            col_b = _refine_vec(tb_mat[bp_pick, 0], round(mean_byp), [-3.0, -1.0, 0.0, 1.0, 3.0], 0.0, bd0["byp_hi"])
            for j in range(n_tgt):
                rtp_mat[:, j] = col_p
                rts_mat[:, j] = col_s
                rtm_mat[:, j] = col_m
                rtb_mat[:, j] = col_b
        else:
            for j, (lp, bd) in enumerate(zip(target_loops, lp_bounds)):
                rtp_mat[:, j] = _refine_vec(tp_mat[bp_pick, j], lp["prim_pump"], [-2.0, -1.0, 0.0, 1.0, 2.0], bd["prim_lo"], bd["prim_hi"])
                rts_mat[:, j] = _refine_vec(ts_mat[bp_pick, j], lp["sec_pump"], [-3.0, -1.0, 0.0, 1.0, 3.0], 0.0, 100.0)
                if mode in ("grid", "max_power"):
                    rtm_mat[:, j] = _refine_vec(tm_mat[bp_pick, j], lp["mscv"], [-1.0, 0.0, 1.0], 1.0, bd["mscv_hi"])
                else:
                    rtm_mat[:, j] = tm_mat[bp_pick, j].copy()
                rtb_mat[:, j] = _refine_vec(tb_mat[bp_pick, j], lp["bypass"], [-3.0, -1.0, 0.0, 1.0, 3.0], 0.0, bd["byp_hi"])

        rcosts, p2 = _eval_joint(
            r_rods, rtp_mat, rts_mat, rtm_mat, rtb_mat, r_td1, r_tspr, r_thtr, r_tvent,
            r_tpchg, r_tpltd, r_tomsi, r_tcchg, r_tcdrn,
        )

        hold_cost = float(costs[0])
        best_p1 = int(np.argmin(costs))
        best_p2 = int(np.argmin(rcosts))
        if float(rcosts[best_p2]) < float(costs[best_p1]):
            best_cost = float(rcosts[best_p2])
            use_p2, bi = True, best_p2
            b_rods = float(r_rods[bi])
            b_td1, b_tspr, b_thtr, b_tvent = float(r_td1[bi]), float(r_tspr[bi]), float(r_thtr[bi]), float(r_tvent[bi])
            b_tpchg, b_tpltd, b_tomsi, b_tcchg, b_tcdrn = (
                float(r_tpchg[bi]), float(r_tpltd[bi]), float(r_tomsi[bi]), float(r_tcchg[bi]), float(r_tcdrn[bi])
            )
            b_tp, b_ts, b_tm, b_tb = rtp_mat[bi], rts_mat[bi], rtm_mat[bi], rtb_mat[bi]
            bp_pred = p2
        else:
            best_cost = float(costs[best_p1])
            use_p2, bi = False, best_p1
            b_rods = float(c_rods[bi])
            b_td1, b_tspr, b_thtr, b_tvent = float(c_td1[bi]), float(c_tspr[bi]), float(c_thtr[bi]), float(c_tvent[bi])
            b_tpchg, b_tpltd, b_tomsi, b_tcchg, b_tcdrn = (
                float(c_tpchg[bi]), float(c_tpltd[bi]), float(c_tomsi[bi]), float(c_tcchg[bi]), float(c_tcdrn[bi])
            )
            b_tp, b_ts, b_tm, b_tb = tp_mat[bi], ts_mat[bi], tm_mat[bi], tb_mat[bi]
            bp_pred = p1

        hold_thresh = hold_cost * (0.90 if eff_align else 0.80)
        is_hold_win = (best_cost >= hold_thresh) or (not use_p2 and bi == 0)

        if is_hold_win:
            b_rods = 0.0
            d_cond_pump = 0.0
            d_prz_spray = 0.0
            d_prz_vent = 0.0
            tgt_htr_bool = bool(prz_heaters)
            tgt_pchg_bool = bool(prim_charging_on) and (not primary_full_lock)
            d_prim_letdown = 0.0
            d_omsi = 0.0
            tgt_cchg_bool = bool(cond_charging_on)
            d_cond_drain = 0.0
        else:
            d_cond_pump = (b_td1 - d1_curr) if (len(d_d1_grid) > 1 and abs(b_td1 - d1_curr) >= 4.0) else 0.0
            d_prz_spray = (b_tspr - prz_spray) if (abs(b_tspr - prz_spray) >= 4.0) else 0.0
            d_prz_vent = (b_tvent - prz_vent) if (abs(b_tvent - prz_vent) >= 4.0) else 0.0
            tgt_htr_bool = bool(b_thtr >= 0.5) if (abs(b_thtr - htr_curr) >= 0.5) else bool(prz_heaters)
            tgt_pchg_bool = (
                (bool(b_tpchg >= 0.5) if (abs(b_tpchg - p_chg_curr) >= 0.5) else bool(prim_charging_on))
                and (not primary_full_lock)
            )
            d_prim_letdown = (b_tpltd - prim_letdown_pct) if (abs(b_tpltd - prim_letdown_pct) >= 4.0) else 0.0
            d_omsi = (b_tomsi - omsi_pct) if (omsi_tunable and abs(b_tomsi - omsi_pct) >= 5.0) else 0.0
            tgt_cchg_bool = bool(b_tcchg >= 0.5) if (abs(b_tcchg - c_chg_curr) >= 0.5) else bool(cond_charging_on)
            d_cond_drain = (b_tcdrn - cond_drain_pct) if (abs(b_tcdrn - cond_drain_pct) >= 5.0) else 0.0

        per_loop_plans: list[dict[str, Any]] = []
        for j, lp in enumerate(target_loops):
            hold_pred = {
                "core_temp": float(p1["t_c"][0]),
                "sec_press": float(p1["sp_l"][j][0]),
                "fill_pct": float(p1["fl_l"][j][0]),
                "mw": float(p1["mw_l"][j][0]) if mode in ("grid", "max_power") else 0.0,
            }
            if is_hold_win:
                dp_j = ds_j = dm_j = db_j = 0.0
                best_pred = hold_pred
            else:
                dp_j = float(b_tp[j] - lp["prim_pump"])
                ds_j = float(b_ts[j] - lp["sec_pump"])
                dm_j = float(b_tm[j] - lp["mscv"]) if mode in ("grid", "max_power") else 0.0
                db_j = float(b_tb[j] - lp["bypass"])
                min_dp = 1.0 if eff_align else 2.0
                if abs(dp_j) < min_dp:
                    dp_j = 0.0
                if abs(ds_j) < min_dp:
                    ds_j = 0.0
                if abs(dm_j) < 0.5:
                    dm_j = 0.0
                if abs(db_j) < (2.0 if eff_align else 3.0):
                    db_j = 0.0
                if (
                    abs(b_rods) < 0.5
                    and abs(d_cond_pump) < 1.0
                    and abs(d_prz_spray) < 1.0
                    and abs(d_prz_vent) < 1.0
                    and (tgt_htr_bool == bool(prz_heaters))
                    and (tgt_pchg_bool == bool(prim_charging_on))
                    and abs(d_prim_letdown) < 1.0
                    and abs(d_omsi) < 1.0
                    and (tgt_cchg_bool == bool(cond_charging_on))
                    and abs(d_cond_drain) < 1.0
                    and abs(dp_j) < 0.5
                    and abs(ds_j) < 0.5
                    and abs(dm_j) < 0.5
                    and abs(db_j) < 0.5
                ):
                    best_pred = hold_pred
                else:
                    best_pred = {
                        "core_temp": float(bp_pred["t_c"][bi]),
                        "sec_press": float(bp_pred["sp_l"][j][bi]),
                        "fill_pct": float(bp_pred["fl_l"][j][bi]),
                        "mw": float(bp_pred["mw_l"][j][bi]) if mode in ("grid", "max_power") else 0.0,
                    }

            per_loop_plans.append(
                {
                    "loop_num": lp["num"],
                    "curr": {
                        "prim": lp["prim_pump"],
                        "sec": lp["sec_pump"],
                        "mscv": lp["mscv"],
                        "byp": lp["bypass"],
                    },
                    "act": {
                        "d_rods": b_rods,
                        "d_prim": dp_j,
                        "d_sec": ds_j,
                        "d_mscv": dm_j,
                        "d_byp": db_j,
                    },
                    "hold_pred": hold_pred,
                    "best_pred": best_pred,
                }
            )

        h_core60 = float(p1["t_c"][0])
        h_prz60 = float(p1["p_prz"][0])
        h_cond60 = float(p1["t_cnd"][0])
        h_vac60 = float(p1["vac_c"][0])
        h_cvol60 = float(p1["c_vol"][0])
        b_core60 = float(bp_pred["t_c"][bi]) if not is_hold_win else h_core60
        b_prz60 = float(bp_pred["p_prz"][bi]) if not is_hold_win else h_prz60
        b_cond60 = float(bp_pred["t_cnd"][bi]) if not is_hold_win else h_cond60
        b_vac60 = float(bp_pred["vac_c"][bi]) if not is_hold_win else h_vac60
        b_cvol60 = float(bp_pred["c_vol"][bi]) if not is_hold_win else h_cvol60

        # Payload explain per grafici rete, costi e CEM
        total_prim_now_sc = sum(lp["prim_pump"] for lp in target_loops)
        X_rows = []
        for j, lp in enumerate(target_loops):
            lp_act = per_loop_plans[j]["act"]
            X_rows.append(
                _encode_features(
                    core_temp=np.array([core_temp]),
                    core_crit=np.array([core_crit]),
                    rods=np.array([rods_pos]),
                    d_rods=np.array([b_rods]),
                    fuel_avg=np.array([fuel_avg]),
                    total_prim=np.array([total_prim_now_sc]),
                    sec_press=np.array([lp["sec_press"]]),
                    fill_pct=np.array([lp["fill_pct"]]),
                    prim=np.array([lp["prim_pump"]]),
                    sec=np.array([lp["sec_pump"]]),
                    mscv=np.array([lp["mscv"]]),
                    byp=np.array([lp["bypass"]]),
                    gen_mw=np.array([lp["gen_kw"] / 1000.0]),
                    d_prim=np.array([lp_act["d_prim"]]),
                    d_sec=np.array([lp_act["d_sec"]]),
                    d_mscv=np.array([lp_act["d_mscv"]]),
                    d_byp=np.array([lp_act["d_byp"]]),
                    prz_press=np.array([prz_press]),
                    prz_fill=np.array([prz_fill]),
                    prz_heaters=np.array([1.0 if tgt_htr_bool else 0.0]),
                    prz_spray_net=np.array([(prz_spray + d_prz_spray) - (prz_vent + d_prz_vent)]),
                    cond_temp=np.array([cond_temp]),
                    cond_pump_spd=np.array([d1_curr + d_cond_pump]),
                    cond_vac_pct=np.array([cond_vac_pct]),
                    prim_chg_on=np.array([1.0 if tgt_pchg_bool else 0.0]),
                    prim_letdown=np.array([prim_letdown_pct + d_prim_letdown]),
                    prim_lvl=np.array([primary_lvl]),
                    omsi_pct=np.array([omsi_pct + d_omsi]),
                    ret_pct=np.array([ret_pct]),
                    cond_vol_pct=np.array([cond_vol_pct]),
                    cond_chg_on=np.array([1.0 if tgt_cchg_bool else 0.0]),
                    cond_drain=np.array([cond_drain_pct + d_cond_drain]),
                )[0]
            )
        X_explain = np.stack(X_rows, axis=0)
        nn_graph = self.nn.inspect_forward(X_explain)

        cb_keys = ["core", "grid", "sg", "prz", "cond", "wear", "align", "effort"]
        cb_labels = ["Core T/Crit", "Rete MW", "SG P/H2O/Bal", "PZR/SubC", "Cond/D1", "Usura Pompe", "Allin. Loop", "Sforzo/Rods"]
        h_bk = [round(float(p1["breakdown"][k][0]), 2) for k in cb_keys]
        if is_hold_win:
            b_bk = list(h_bk)
            eff_best_cost = hold_cost
        else:
            b_bk = [round(float(bp_pred["breakdown"][k][bi]), 2) for k in cb_keys]
            eff_best_cost = best_cost
        gain_pct = round(max(0.0, (hold_cost - eff_best_cost) / max(1e-6, abs(hold_cost)) * 100.0), 1)
        if is_hold_win:
            rationale = "HOLD ottimale: nessuna manovra riduce il costo oltre la soglia di stabilità"
        else:
            diffs = sorted(
                [(h_bk[k_i] - b_bk[k_i], cb_labels[k_i]) for k_i in range(len(cb_keys))],
                key=lambda t: t[0],
                reverse=True,
            )
            top_reasons = [lbl for dv, lbl in diffs[:2] if dv > 0.05]
            rationale = (
                f"Riduce {' + '.join(top_reasons)} (-{gain_pct:.1f}% costo)"
                if top_reasons
                else f"Ottimizzazione fine (-{gain_pct:.1f}% costo)"
            )
        if abs(b_rods) < 0.5:
            rationale += " · Barre protette (Rods-Last)"

        all_costs = np.sort(np.concatenate([costs, rcosts]))
        q_idx = np.linspace(0, max(0, int(len(all_costs) * 0.92) - 1), 24, dtype=int)
        cem_curve = [round(float(all_costs[idx]), 2) for idx in q_idx] if len(all_costs) > 0 else [round(hold_cost, 2)]
        explain_payload = {
            "nn_graph": nn_graph,
            "cost_breakdown": {
                "keys": cb_keys,
                "labels": cb_labels,
                "hold": h_bk,
                "best": b_bk,
                "hold_total": round(hold_cost, 2),
                "best_total": round(eff_best_cost, 2),
                "threshold": round(hold_thresh, 2),
                "gain_pct": gain_pct,
                "is_hold": bool(is_hold_win),
                "rationale": rationale,
            },
            "cem": {
                "curve": cem_curve,
                "n_p1": int(len(costs)),
                "n_p2": int(len(rcosts)),
                "hold_rank_pct": round(float(np.mean(all_costs < hold_cost) * 100.0), 1) if len(all_costs) else 0.0,
                "best_from_p2": bool(use_p2 and not is_hold_win),
            },
        }

        fresh_plan = {
            "mode": mode,
            "rods_curr": rods_pos,
            "d_rods": b_rods,
            "d_cond_pump": d_cond_pump,
            "cond_pump_curr": d1_curr,
            "d_prz_spray": d_prz_spray,
            "prz_spray_curr": prz_spray,
            "d_prz_vent": d_prz_vent,
            "prz_vent_curr": prz_vent,
            "prz_heaters_target": tgt_htr_bool,
            "prim_charging_target": tgt_pchg_bool,
            "d_prim_letdown": d_prim_letdown,
            "prim_letdown_curr": prim_letdown_pct,
            "d_omsi": d_omsi,
            "omsi_curr": omsi_pct,
            "cond_charging_target": tgt_cchg_bool,
            "d_cond_drain": d_cond_drain,
            "cond_drain_curr": cond_drain_pct,
            "loops": per_loop_plans,
            "demand_mw": demand_mw,
            "linked_loops": use_linked,
            "align_mode": eff_align,
            "wear_load_split": wear_load_split,
            "plant_pred": {
                "hold": {"core_temp": h_core60, "prz_press": h_prz60, "cond_temp": h_cond60, "cond_vac": h_vac60, "cond_vol": h_cvol60},
                "best": {"core_temp": b_core60, "prz_press": b_prz60, "cond_temp": b_cond60, "cond_vac": b_vac60, "cond_vol": b_cvol60},
            },
            "nn_status": self.status_dict(),
            "explain": explain_payload,
        }

        # Plan latching
        now = time.monotonic()
        lp_map = {lp["num"]: lp for lp in target_loops}
        loop_nums = sorted(lp_map.keys())
        is_emerg = (
            (core_temp >= core_temp_max - 45.0)
            or any(lp["sec_press"] > 102.0 or lp["fill_pct"] < 24.0 or lp["torque"] > 104.0 for lp in target_loops)
        )

        curr_sig: dict[str, float] = {
            "rods": rods_pos,
            "d1": d1_curr,
            "spr": prz_spray,
            "vnt": prz_vent,
            "htr": htr_curr,
            "pchg": p_chg_curr,
            "pltd": prim_letdown_pct,
            "omsi": omsi_pct,
            "cchg": c_chg_curr,
            "cdrn": cond_drain_pct,
        }
        for n, lp in lp_map.items():
            curr_sig[f"p{n}"] = lp["prim_pump"]
            curr_sig[f"s{n}"] = lp["sec_pump"]
            curr_sig[f"m{n}"] = lp["mscv"]
            curr_sig[f"b{n}"] = lp["bypass"]

        manual_changed = False
        if self._last_ctrl_sig and self._latched is None:
            for k, val in curr_sig.items():
                if k in self._last_ctrl_sig and abs(val - self._last_ctrl_sig[k]) >= 1.5:
                    manual_changed = True
                    break
        self._last_ctrl_sig = curr_sig

        if is_emerg:
            self._latched = None
            self._settle_until = 0.0
        elif manual_changed and now >= self._settle_until:
            self._settle_until = now + 10.0
            self._settle_reason = "Modifica rilevata: attendo risposta impianto..."

        # 1. Mantieni piano bloccato se valido
        if (
            self._latched is not None
            and not is_emerg
            and self._latched["mode"] == mode
            and self._latched["loop_nums"] == loop_nums
            and self._latched.get("linked_loops", False) == use_linked
            and abs(demand_mw - float(self._latched.get("demand_mw", demand_mw))) <= max(5.0, 0.12 * max(1.0, float(self._latched.get("demand_mw", demand_mw))))
            and now < self._latched["expires_ts"]
        ):
            lt = self._latched
            steps_ui: list[dict[str, Any]] = []
            all_done = True

            t_rods = lt["targets"]["rods"]
            if t_rods is not None:
                r_done = abs(rods_pos - t_rods) <= 0.6
                if not r_done:
                    all_done = False
                steps_ui.append({"label": "Rods", "curr": rods_pos, "target": t_rods, "done": r_done, "reason": "Temperatura Core & Sottoraffreddamento"})
                eff_d_rods = 0.0 if r_done else (t_rods - rods_pos)
            else:
                eff_d_rods = 0.0

            t_d1 = lt["targets"].get("cond_pump")
            if t_d1 is not None:
                d1_done = abs(d1_curr - t_d1) <= 1.5
                if not d1_done:
                    all_done = False
                steps_ui.append({"label": "Pump D1 (Cond)", "curr": d1_curr, "target": t_d1, "done": d1_done, "reason": "Temperatura Condensatore"})
                eff_d_d1 = 0.0 if d1_done else (t_d1 - d1_curr)
            else:
                eff_d_d1 = 0.0

            t_spr = lt["targets"].get("prz_spray")
            if t_spr is not None:
                sp_done = abs(prz_spray - t_spr) <= 2.0
                if not sp_done:
                    all_done = False
                steps_ui.append({"label": "PZR Spray", "curr": prz_spray, "target": t_spr, "done": sp_done, "reason": "Pressione Pressurizer"})

            t_vnt = lt["targets"].get("prz_vent")
            if t_vnt is not None:
                vn_done = abs(prz_vent - t_vnt) <= 2.0
                if not vn_done:
                    all_done = False
                steps_ui.append({"label": "PZR Relief", "curr": prz_vent, "target": t_vnt, "done": vn_done, "reason": "Sfogo sovrapressione PZR"})

            t_htr = lt["targets"].get("prz_heaters")
            if t_htr is not None:
                ht_done = bool(prz_heaters) == bool(t_htr)
                if not ht_done:
                    all_done = False
                steps_ui.append(
                    {
                        "label": "PZR Heaters",
                        "curr": 100.0 if prz_heaters else 0.0,
                        "target": 100.0 if t_htr else 0.0,
                        "done": ht_done,
                        "kind": "bool",
                        "reason": "Pressione Pressurizer",
                    }
                )

            t_pchg = lt["targets"].get("prim_charging")
            if t_pchg is True and primary_full_lock:
                t_pchg = False
            if t_pchg is not None:
                pc_done = bool(prim_charging_on) == bool(t_pchg)
                if not pc_done:
                    all_done = False
                steps_ui.append(
                    {
                        "label": "Charging Prim",
                        "curr": 100.0 if prim_charging_on else 0.0,
                        "target": 100.0 if t_pchg else 0.0,
                        "done": pc_done,
                        "kind": "bool",
                        "reason": "Inventario & Livello PZR",
                    }
                )

            t_pltd = lt["targets"].get("prim_letdown")
            if t_pltd is not None:
                pl_done = abs(prim_letdown_pct - t_pltd) <= 2.5
                if not pl_done:
                    all_done = False
                steps_ui.append({"label": "Letdown Prim", "curr": prim_letdown_pct, "target": t_pltd, "done": pl_done, "reason": "Scarico eccesso PZR"})

            t_omsi = lt["targets"].get("omsi")
            if t_omsi is not None and omsi_tunable:
                om_done = abs(omsi_pct - t_omsi) <= 3.0
                if not om_done:
                    all_done = False
                steps_ui.append({"label": "OMSI (Ejector)", "curr": omsi_pct, "target": t_omsi, "done": om_done, "reason": "Vuoto Condensatore"})

            t_cchg = lt["targets"].get("cond_charging")
            if t_cchg is not None:
                cc_done = bool(cond_charging_on) == bool(t_cchg)
                if not cc_done:
                    all_done = False
                steps_ui.append(
                    {
                        "label": "Cond Charging",
                        "curr": 100.0 if cond_charging_on else 0.0,
                        "target": 100.0 if t_cchg else 0.0,
                        "done": cc_done,
                        "kind": "bool",
                        "reason": "Inventario H2O Condensatore",
                    }
                )

            t_cdrn = lt["targets"].get("cond_drain")
            if t_cdrn is not None:
                cd_done = abs(cond_drain_pct - t_cdrn) <= 3.0
                if not cd_done:
                    all_done = False
                steps_ui.append({"label": "Cond Drain", "curr": cond_drain_pct, "target": t_cdrn, "done": cd_done, "reason": "Drenaggio eccesso H2O Cond."})

            locked_loops: list[dict[str, Any]] = []
            for base_lp in lt["base_loops"]:
                ln = base_lp["loop_num"]
                lp_now = lp_map[ln]
                t_lp = lt["targets"]["loops"][ln]
                act_l = {"d_rods": eff_d_rods, "d_prim": 0.0, "d_sec": 0.0, "d_mscv": 0.0, "d_byp": 0.0}
                for key_t, key_d, cur_v, lbl, tol, rsn in (
                    ("prim", "d_prim", lp_now["prim_pump"], f"Pompa Prim {ln}", 1.2, "Allineamento & scambio Core" if eff_align else "Pressione SG & scambio Core"),
                    ("sec", "d_sec", lp_now["sec_pump"], f"Pompa Sec {ln}", 1.2, "Allineamento & H2O 50%" if eff_align else "Bilancio SG & H2O 50%"),
                    ("mscv", "d_mscv", lp_now["mscv"], f"MSCV {ln}", 0.6, "Allineamento carico MW" if eff_align else "Potenza Rete MW"),
                    ("byp", "d_byp", lp_now["bypass"], f"Bypass {ln}", 2.0, "Efficienza / sfogo SG"),
                ):
                    tv = t_lp.get(key_t)
                    if tv is not None:
                        s_done = abs(cur_v - tv) <= tol
                        if not s_done:
                            all_done = False
                        act_l[key_d] = 0.0 if s_done else (tv - cur_v)
                        if not use_linked:
                            steps_ui.append({"label": lbl, "curr": cur_v, "target": tv, "done": s_done, "reason": rsn})

                locked_loops.append(
                    {
                        "loop_num": ln,
                        "curr": {
                            "prim": lp_now["prim_pump"],
                            "sec": lp_now["sec_pump"],
                            "mscv": lp_now["mscv"],
                            "byp": lp_now["bypass"],
                        },
                        "act": act_l,
                        "hold_pred": base_lp["hold_pred"],
                        "best_pred": base_lp["best_pred"],
                    }
                )

            if use_linked:
                first_t = lt["targets"]["loops"][lt["base_loops"][0]["loop_num"]]
                for key_t, lp_field, lbl, tol, rsn in (
                    ("prim", "prim_pump", f"Pompe Prim {tag_loops}", 1.2, "Pressione SG & scambio Core"),
                    ("sec", "sec_pump", f"Pompe Sec {tag_loops}", 1.2, "Bilancio SG & H2O 50%"),
                    ("mscv", "mscv", f"MSCV {tag_loops}", 0.6, "Potenza Rete MW"),
                    ("byp", "bypass", f"Bypass {tag_loops}", 2.0, "Efficienza / sfogo SG"),
                ):
                    tv = first_t.get(key_t)
                    if tv is not None:
                        vals_now = [lp_map[n][lp_field] for n in loop_nums]
                        cur_avg = sum(vals_now) / len(vals_now)
                        s_done = all(abs(v - tv) <= tol for v in vals_now)
                        rsn_full = rsn + (" (sincronizza)" if (max(vals_now) - min(vals_now)) >= 3.0 else "")
                        if key_t == "sec":
                            fills_now = [lp_map[n]["fill_pct"] for n in loop_nums]
                            if (max(fills_now) - min(fills_now)) > 18.0:
                                rsn_full += " · nota: H2O sfalsati"
                        steps_ui.append({"label": lbl, "curr": cur_avg, "target": tv, "done": s_done, "reason": rsn_full})

            if all_done:
                self._latched = None
                self._settle_until = now + self.settle_s
                self._settle_reason = "Manovra completata — attendo assestamento termico impianto..."
            else:
                return {
                    "mode": mode,
                    "rods_curr": rods_pos,
                    "d_rods": eff_d_rods,
                    "d_cond_pump": eff_d_d1,
                    "cond_pump_curr": d1_curr,
                    "d_prz_spray": 0.0 if t_spr is None else (t_spr - prz_spray),
                    "d_prz_vent": 0.0 if t_vnt is None else (t_vnt - prz_vent),
                    "prz_heaters_target": bool(prz_heaters) if t_htr is None else bool(t_htr),
                    "prim_charging_target": (bool(prim_charging_on) if t_pchg is None else bool(t_pchg)) and (not primary_full_lock),
                    "d_prim_letdown": 0.0 if t_pltd is None else (t_pltd - prim_letdown_pct),
                    "d_omsi": 0.0 if (t_omsi is None or not omsi_tunable) else (t_omsi - omsi_pct),
                    "cond_charging_target": bool(cond_charging_on) if t_cchg is None else bool(t_cchg),
                    "d_cond_drain": 0.0 if t_cdrn is None else (t_cdrn - cond_drain_pct),
                    "loops": locked_loops,
                    "demand_mw": lt["demand_mw"],
                    "linked_loops": use_linked,
                    "align_mode": eff_align,
                    "wear_load_split": lt.get("wear_load_split", wear_load_split),
                    "plant_pred": lt["plant_pred"],
                    "nn_status": self.status_dict(),
                    "explain": {
                        "nn_graph": nn_graph,
                        "cost_breakdown": (lt.get("explain") or explain_payload)["cost_breakdown"],
                        "cem": (lt.get("explain") or explain_payload)["cem"],
                    },
                    "latch": {
                        "state": "ACTIVE",
                        "remaining_s": max(1, int(round(lt["expires_ts"] - now))),
                        "reason": "Target congiunti whole-plant bloccati — esegui con calma",
                        "steps": steps_ui,
                    },
                }

        # 2. Finestra di assestamento
        if not is_emerg and now < self._settle_until:
            hold_loops = [
                {
                    "loop_num": lp["loop_num"],
                    "curr": lp["curr"],
                    "act": {"d_rods": 0.0, "d_prim": 0.0, "d_sec": 0.0, "d_mscv": 0.0, "d_byp": 0.0},
                    "hold_pred": lp["hold_pred"],
                    "best_pred": lp["hold_pred"],
                }
                for lp in per_loop_plans
            ]
            settle_cb = dict(explain_payload["cost_breakdown"])
            settle_cb["best"] = list(settle_cb["hold"])
            settle_cb["best_total"] = settle_cb["hold_total"]
            settle_cb["gain_pct"] = 0.0
            settle_cb["is_hold"] = True
            settle_cb["rationale"] = self._settle_reason or "Assestamento termico in corso — HOLD"
            return {
                "mode": mode,
                "rods_curr": rods_pos,
                "d_rods": 0.0,
                "d_cond_pump": 0.0,
                "cond_pump_curr": d1_curr,
                "d_prz_spray": 0.0,
                "d_prz_vent": 0.0,
                "prz_heaters_target": bool(prz_heaters),
                "prim_charging_target": bool(prim_charging_on) and (not primary_full_lock),
                "d_prim_letdown": 0.0,
                "d_omsi": 0.0,
                "cond_charging_target": bool(cond_charging_on),
                "d_cond_drain": 0.0,
                "loops": hold_loops,
                "demand_mw": demand_mw,
                "linked_loops": use_linked,
                "align_mode": eff_align,
                "wear_load_split": wear_load_split,
                "plant_pred": {"hold": fresh_plan["plant_pred"]["hold"], "best": fresh_plan["plant_pred"]["hold"]},
                "nn_status": self.status_dict(),
                "explain": {
                    "nn_graph": nn_graph,
                    "cost_breakdown": settle_cb,
                    "cem": explain_payload["cem"],
                },
                "latch": {
                    "state": "SETTLING",
                    "remaining_s": max(1, int(round(self._settle_until - now))),
                    "reason": self._settle_reason or "Assestamento termico in corso...",
                    "steps": [],
                },
            }

        # 3. Nuovo piano congiunto: costruisci e blocca i target
        targets_loops: dict[int, dict[str, float | None]] = {}
        steps_new: list[dict[str, Any]] = []
        t_rods_new: float | None = None
        if abs(b_rods) >= 0.5:
            t_rods_new = float(round(_clamp(rods_pos + b_rods, 0.0, 100.0)))
            steps_new.append({"label": "Rods", "curr": rods_pos, "target": t_rods_new, "done": False, "reason": "Temperatura Core & Sottoraffreddamento"})

        t_d1_new: float | None = None
        if abs(d_cond_pump) >= 3.0:
            t_d1_new = float(round(_clamp(d1_curr + d_cond_pump, 5.0, 100.0)))
            steps_new.append({"label": "Pump D1 (Cond)", "curr": d1_curr, "target": t_d1_new, "done": False, "reason": "Temperatura Condensatore"})

        t_spr_new: float | None = None
        if abs(d_prz_spray) >= 4.0:
            t_spr_new = float(round(_clamp(prz_spray + d_prz_spray, 0.0, 100.0)))
            steps_new.append({"label": "PZR Spray", "curr": prz_spray, "target": t_spr_new, "done": False, "reason": "Pressione Pressurizer"})

        t_vnt_new: float | None = None
        if abs(d_prz_vent) >= 4.0:
            t_vnt_new = float(round(_clamp(prz_vent + d_prz_vent, 0.0, 100.0)))
            steps_new.append({"label": "PZR Relief", "curr": prz_vent, "target": t_vnt_new, "done": False, "reason": "Sfogo sovrapressione PZR"})

        t_htr_new: bool | None = None
        if tgt_htr_bool != bool(prz_heaters):
            t_htr_new = bool(tgt_htr_bool)
            steps_new.append(
                {
                    "label": "PZR Heaters",
                    "curr": 100.0 if prz_heaters else 0.0,
                    "target": 100.0 if t_htr_new else 0.0,
                    "done": False,
                    "kind": "bool",
                    "reason": "Pressione Pressurizer",
                }
            )

        t_pchg_new: bool | None = None
        if tgt_pchg_bool != bool(prim_charging_on) and (not primary_full_lock or not tgt_pchg_bool):
            t_pchg_new = bool(tgt_pchg_bool)
            steps_new.append(
                {
                    "label": "Charging Prim",
                    "curr": 100.0 if prim_charging_on else 0.0,
                    "target": 100.0 if t_pchg_new else 0.0,
                    "done": False,
                    "kind": "bool",
                    "reason": "Inventario & Livello PZR",
                }
            )

        t_pltd_new: float | None = None
        if abs(d_prim_letdown) >= 4.0:
            t_pltd_new = float(round(_clamp(prim_letdown_pct + d_prim_letdown, 0.0, 100.0)))
            steps_new.append({"label": "Letdown Prim", "curr": prim_letdown_pct, "target": t_pltd_new, "done": False, "reason": "Scarico eccesso PZR"})

        t_omsi_new: float | None = None
        if omsi_tunable and abs(d_omsi) >= 5.0:
            t_omsi_new = float(round(_clamp(omsi_pct + d_omsi, 0.0, 100.0)))
            steps_new.append({"label": "OMSI (Ejector)", "curr": omsi_pct, "target": t_omsi_new, "done": False, "reason": "Vuoto Condensatore"})

        t_cchg_new: bool | None = None
        if tgt_cchg_bool != bool(cond_charging_on):
            t_cchg_new = bool(tgt_cchg_bool)
            steps_new.append(
                {
                    "label": "Cond Charging",
                    "curr": 100.0 if cond_charging_on else 0.0,
                    "target": 100.0 if t_cchg_new else 0.0,
                    "done": False,
                    "kind": "bool",
                    "reason": "Inventario H2O Condensatore",
                }
            )

        t_cdrn_new: float | None = None
        if abs(d_cond_drain) >= 5.0:
            t_cdrn_new = float(round(_clamp(cond_drain_pct + d_cond_drain, 0.0, 100.0)))
            steps_new.append({"label": "Cond Drain", "curr": cond_drain_pct, "target": t_cdrn_new, "done": False, "reason": "Drenaggio eccesso H2O Cond."})

        for lplan in per_loop_plans:
            ln = lplan["loop_num"]
            cur = lplan["curr"]
            act = lplan["act"]
            tl: dict[str, float | None] = {"prim": None, "sec": None, "mscv": None, "byp": None}
            for k_t, k_d, lbl, rsn in (
                ("prim", "d_prim", f"Pompa Prim {ln}", "Allineamento & scambio Core" if eff_align else "Pressione SG & scambio Core"),
                ("sec", "d_sec", f"Pompa Sec {ln}", "Allineamento & H2O 50%" if eff_align else "Bilancio SG & H2O 50%"),
                ("mscv", "d_mscv", f"MSCV {ln}", "Allineamento carico MW" if eff_align else "Potenza Rete MW"),
                ("byp", "d_byp", f"Bypass {ln}", "Efficienza / sfogo SG"),
            ):
                if abs(act[k_d]) >= 0.5:
                    tv = float(round(_clamp(cur[k_t] + act[k_d], 0.0, 100.0)))
                    tl[k_t] = tv
                    if not use_linked:
                        steps_new.append({"label": lbl, "curr": cur[k_t], "target": tv, "done": False, "reason": rsn})
            targets_loops[ln] = tl

        if use_linked and per_loop_plans:
            first_tl = targets_loops[per_loop_plans[0]["loop_num"]]
            for k_t, cur_k, lbl, rsn in (
                ("prim", "prim", f"Pompe Prim {tag_loops}", "Pressione SG & scambio Core"),
                ("sec", "sec", f"Pompe Sec {tag_loops}", "Bilancio SG & H2O 50%"),
                ("mscv", "mscv", f"MSCV {tag_loops}", "Potenza Rete MW"),
                ("byp", "byp", f"Bypass {tag_loops}", "Efficienza / sfogo SG"),
            ):
                tv = first_tl.get(key_t := k_t)
                if tv is not None:
                    vals = [lp_p["curr"][cur_k] for lp_p in per_loop_plans]
                    cur_avg = sum(vals) / len(vals)
                    rsn_full = rsn + (" (sincronizza)" if (max(vals) - min(vals)) >= 3.0 else "")
                    if k_t == "sec":
                        fills = [lp["fill_pct"] for lp in target_loops]
                        if (max(fills) - min(fills)) > 18.0:
                            rsn_full += " · nota: H2O sfalsati"
                    steps_new.append({"label": lbl, "curr": cur_avg, "target": tv, "done": False, "reason": rsn_full})

        if steps_new:
            self._latched = {
                "mode": mode,
                "loop_nums": loop_nums,
                "linked_loops": use_linked,
                "align_mode": eff_align,
                "targets": {
                    "rods": t_rods_new,
                    "cond_pump": t_d1_new,
                    "prz_spray": t_spr_new,
                    "prz_vent": t_vnt_new,
                    "prz_heaters": t_htr_new,
                    "prim_charging": t_pchg_new,
                    "prim_letdown": t_pltd_new,
                    "omsi": t_omsi_new,
                    "cond_charging": t_cchg_new,
                    "cond_drain": t_cdrn_new,
                    "loops": targets_loops,
                },
                "base_loops": per_loop_plans,
                "plant_pred": fresh_plan["plant_pred"],
                "demand_mw": demand_mw,
                "wear_load_split": wear_load_split,
                "explain": explain_payload,
                "expires_ts": now + self.plan_hold_s,
            }
            fresh_plan["latch"] = {
                "state": "ACTIVE",
                "remaining_s": int(round(self.plan_hold_s)),
                "reason": "Target congiunti whole-plant bloccati — esegui con calma",
                "steps": steps_new,
            }
        else:
            self._latched = None
            for lp_p in fresh_plan["loops"]:
                lp_p["best_pred"] = lp_p["hold_pred"]
            fresh_plan["plant_pred"]["best"] = fresh_plan["plant_pred"]["hold"]
            fresh_plan["latch"] = {
                "state": "HOLD",
                "remaining_s": 0,
                "reason": "Impianto in convergenza",
                "steps": [],
            }

        return fresh_plan

    def save(self) -> None:
        self._sync_wp_params()
        self.nn.save()
