# Nucleares Unit-1 DCS

Console SCADA/DCS per il simulatore *Nucleares*. Si collega al webserver locale del gioco (`http://localhost:8785`), mostra sinottici P&ID in tempo reale e affianca un motore ibrido (modello fisico PWR + rete neurale residua + MPC su orizzonte 60s) con checklist operativa e procedure guidate.

---

## Download rapido (nessun Python richiesto)

Scarica l'ultimo pacchetto dalla pagina delle release:

https://github.com/anodorea/Nucleares/releases/latest

- **Windows**: `NuclearesDCS-windows-*.zip` -> estrai e avvia `NuclearesDCS.exe`
- **Linux**: `NuclearesDCS-linux-*.zip` -> estrai, assicurati che sia eseguibile (`chmod +x NuclearesDCS`) e avvialo

L'app si apre in una finestra desktop dedicata (`pywebview`) e usa come fallback automatico il browser di sistema se WebView2 o WebKitGTK non sono disponibili. Se la porta `8790` è già occupata, sceglie automaticamente una porta libera.

I pesi iniziali (`nucleares_nn.npz`) e i parametri fisici (`nucleares_model.json`) sono inclusi nell'eseguibile. Al primo avvio vengono copiati nella stessa cartella del file eseguibile e aggiornati lì (insieme allo storico locale `nucleares_dataset.jsonl`).

---

## Requisito in gioco

Abilita il **Webserver** interno dalle impostazioni di *Nucleares* sulla porta predefinita `8785`. Finché il gioco non è avviato o il webserver è spento, la console resta comunque utilizzabile in stato offline con i sinottici diseccitati.

---

## Viste e temi

**Viste principali**
- **Plancia + P&ID**: sinottico compatto SVG cliccabile (apre i faceplate di dettaglio) e tabella `Checklist Operativa` ancorata in basso.
- **Sinottico Completo**: schema integrato full-plant (Core, PZR, PCST, Loop A/B/C, Condensatore, Ejector, Switchyard).
- **Loop & Sincronoscopio**: stato dei singoli circuiti, bilanciamento SG (`IN / EVAP / OUT`), sincronoscopio e breaker unifilare IEC.
- **Trend & WP-PINN**: grafici storici, confronto Hold vs Piano (+60s), grafo attivazioni della rete neurale (`32 -> 80 -> 80 -> 40 -> 10`), curva CEM e feature attribution.
- **Comandi & Procedure**: manutenzione loop (`L1/L2/L3`), modalità core (`Normale`, `Spegn. Totale`, `Accens. Core`), `Max Power`, `Link Loop`, `Auto-Link`, ricalcolo piano, selezione tema, usura macchine e arresto con salvataggio.

**Temi disponibili** (selettore in barra superiore e in *Comandi & Procedure*, salvato in `localStorage`)
- **DCS Chiaro** (default): workstation industriale ISA-101 in grigio cemento opaco con rilievo 3D e bezel incassato attorno al P&ID.
- **DCS Scuro**: stessa geometria 3D in grafite opaca.
- **CRT Ambra**: terminale hardware monocromatico ambra con linee sottili e prefissi testuali puliti.

---

## Avvio da sorgente

Richiede Python 3.11 o superiore.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python nucleares_scada.py
```

### Opzioni CLI (`nucleares_scada.py`)

| Flag | Default | Descrizione |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Indirizzo di bind del server locale |
| `--port` | `8790` | Porta HTTP locale |
| `--interval` | `1.0` | Intervallo di polling verso il gioco (secondi) |
| `--maint` | *(nessuno)* | Loop in manutenzione all'avvio (es. `--maint 3` o `--maint 2,3`) |
| `--core-mode` | `normal` | Modalità core iniziale: `normal`, `shutdown`, `startup` |
| `--browser` | off | Apre nel browser di sistema invece della finestra desktop |
| `--no-browser` | off | Avvia solo il server HTTP senza aprire finestre o browser |

### Modalità terminale (TUI)

È disponibile anche la versione da terminale basata su `rich`:

```bash
python nucleares_advisor.py --view compact
```

Supporta `--interval`, `--maint`, `--core-mode`, `--view {full,synoptic,compact}`, `--once` e `--web`.

---

## Build locale dell'eseguibile

```bash
pip install -r requirements-build.txt
python build_app.py
```

Lo script invoca PyInstaller (`--onefile`, escludendo le dipendenze della sola TUI come `rich`) e genera `dist/NuclearesDCS-<os>-<arch>.zip`.

Su GitHub, il workflow [.github/workflows/release.yml](.github/workflows/release.yml) esegue la stessa build per Windows e Linux automaticamente:
- a ogni push su `main`, aggiornando la release rolling `latest`;
- a ogni tag `v*`, pubblicando una release versionata;
- manualmente da *Actions -> Release Desktop App*.

---

## Architettura tecnica: modello fisico, rete neurale e MPC

Il motore decisionale è diviso in **3 livelli indipendenti** in modo che la rete neurale non possa mai scavalcare i limiti di sicurezza dell'impianto.

### 1. Interblocchi discreti e modello adattivo (`nucleares_advisor.py`)

- Lettura in un'unica chiamata HTTP (`WEBSERVER_BATCH_GET`) di 184 variabili del simulatore, più gli endpoint JSON dedicati (`RESISTOR_BANKS_JSON`, `INSTALLED_LOOPS_JSON`, `VALVE_PANEL_JSON`) e il report HTML manutenzione/usura (`MAINTENANCE_REPORT_HTML`, con modulo chimico escluso).
- Curva di saturazione acqua $T_{\text{sat}}(P)$ (da `0.1` a `220 bar`) per calcolare il margine di sottoraffreddamento del primario.
- Interblocchi deterministici ad alta priorità (`P1`): emergenze termiche/pressione, ebollizione nel primario, vincolo CRV chiusa con pompa del vuoto accesa, vuoto di startup, alimentazione di backup, sincronizzazione generatore (`3060 RPM`, `50 Hz`, `22 kV`), allarmi usura e procedure guidate di accensione/spegnimento/manutenzione.
- **`PlantModel`** (`nucleares_model.json`, calibrato sui `15.978` campioni inclusi): stima online tramite media esponenziale (EMA) dei guadagni principali dell'impianto (`rods_eq`, `rod_crit_gain`, `temp_per_crit`), dei coefficienti per-loop di valvole MSCV e pompe (`loop_mscv_k`, `loop_sec_flow_per_pct`, `loop_prim_per_mw`) e dei ratei di usura percentuale per ora simulata.

### 2. Modello ibrido Fisica + Rete Neurale Residua (`WP-PINN`, `nucleares_mpc.py`)

La rete neurale non sostituisce la fisica: predice solo l'**errore residuo** del modello fisico semplificato su ogni passo predittivo da `15 s` simulati:

$$\Delta y = \Delta y_{\text{fisica}} + \text{blend} \cdot \Delta y_{\text{NN}}$$

Questo garantisce un comportamento coerente anche con pochi dati e impedisce estrapolazioni arbitrarie.

- **Architettura (`ResidualMLP`, NumPy puro senza PyTorch/TensorFlow)**: `32 -> 80 -> 80 [skip +0.5*h1] -> 40 -> 10` (`12.770` parametri totali).
- **Attivazioni**: `tanh` su tutti gli strati, con connessione residua `h2 = tanh(h1 @ W2 + b2) + 0.5 * h1`.
- **Inizializzazione**: Xavier sugli strati nascosti (`W1..W3`) e **zero** sullo strato finale (`W4`, `b4`), così al primo avvio la correzione è nulla e il sistema parte dalla sola fisica.
- **Blending progressivo**: `0%` sotto i 6 campioni, rampa lineare `min(1.0, (samples_seen - 5) / 60)` fino al `100%` a 65 campioni.

**Ingressi (32 feature normalizzate, clip in `[-4, 4]`)**
- Core e barre: temperatura, criticità, posizione barre, `Δ` barre, combustibile medio, somma pompe primarie.
- Loop SG/turbina: pressione e livello SG, pompe primaria/secondaria, MSCV, bypass, potenza generata, `Δ` delle 4 leve continue.
- Pressurizzatore e primario: pressione, livello, stato riscaldatori, spray/vent netto, charging, letdown, livello primario.
- Condensatore e vuoto: temperatura, velocità pompa `D1`, vuoto %, valvola `OMSI`, livello retention tank, volume acqua condensatore, charging, drain.

**Uscite (10 residui fisici su passo `15 s`, scalati con `OUT_SCALES`)**
- `ΔT Core` (`±18 °C`), `ΔP SG` (`±12 bar`), `ΔH2O SG` (`±8 %`), `ΔMW` (`±15 MW`), `ΔP PZR` (`±10 bar`), `ΔFill PZR` (`±6 %`), `ΔT Cond` (`±8 °C`), `ΔVac%` (`±5 %`), `ΔH2O Cnd` (`±8 %`), `ΔRet%` (`±8 %`).

### 3. Ottimizzatore MPC congiunto (CEM) e Plan Latching

- **Orizzonte predittivo**: `60 s` simulati (`4` passi da `15 s`), propagando contemporaneamente tutti i loop attivi, il core condiviso, il pressurizzatore e il condensatore.
- **Ricerca CEM a 2 passate**: valuta prima `360` piani globali (indice `0` = `HOLD` esatto su tutto l'impianto, poi piani sparsi e congiunti), seleziona i migliori 16 e ne raffina localmente altri `120` (**480 piani per ciclo**).
- **Funzione di costo (8 componenti)**: Core (`T`/criticità), Rete (`MW` vs domanda o massimizzazione in modalità `Max Power`), SG (`P`/`H2O`/bilanciamento), PZR/sottoraffreddamento, Condensatore/`D1`/vuoto, Usura pompe (penalità quadratica amplificata dall'usura reale), Allineamento multi-loop (in fase `ALIGN`) e Sforzo di manovra (con penalità forte sulle barre per la politica `Rods-Last`).
- **Stabilità e Plan Latching**: una manovra vince su `HOLD` solo se riduce il costo di almeno il **20%** (**10%** in fase di allineamento). Una volta scelto, il piano resta congelato finché l'operatore completa le leve, poi entra in una finestra `SETTLING` per osservare la risposta reale dell'impianto senza generare ordini oscillanti.

### Su cosa è stata addestrata

I pesi sono addestrati **esclusivamente su transizioni reali** registrate dal simulatore *Nucleares* ogni `15 s` simulati durante normali sessioni di gioco (marcia in rete, variazioni di domanda, bilanciamento multi-loop, manutenzione, regolazione PZR e condensatore). Non vengono usati dati sintetici esterni.

- **Dataset storico locale (`nucleares_dataset.jsonl`, escluso da Git)**: `17.097` transizioni accumulate su tre generazioni di schema, tutte retrocompatibili tramite maschera:
  - `9.120` campioni legacy `(17 -> 4)` (core + SG + potenza);
  - `4.375` campioni `(24 -> 7)` (aggiunta PZR e condensatore);
  - `3.602` campioni `(32 -> 10)` (schema completo attuale con charging/letdown, vuoto e retention tank).
- **Procedura di training**: replay buffer degli ultimi `3.000` campioni, **Huber loss mascherata** (`delta = 0.25`, ignora le uscite non presenti nei campioni legacy), ottimizzatore **Adam** (`beta1 = 0.9`, `beta2 = 0.999`, regolarizzazione `L2 = 1.5e-4`, gradient clipping globale a `1.5`). Parallelamente vengono aggiornati anche i 9 guadagni fisici accoppiati PZR/condensatore (`wp_params`).
- **Stato dei pesi inclusi in `nucleares_nn.npz`**: `5.577` step Adam su `6.602` campioni visti dal modello attuale (`32 -> 10`), con errore medio assoluto EMA online di circa `±0.22 °C` sul core, `±0.28 bar` sugli SG, `±0.24 MW` sulla potenza e `±0.61 bar` sul pressurizzatore (l'errore su un sottoinsieme holdout è maggiore in transitorio: `±1.01 °C` core, `±2.81 bar` SG, `±2.01 MW` potenza, `±1.30 bar` PZR).
- **Apprendimento continuo**: durante l'esecuzione il modello continua a registrare nuove transizioni, addestrare la rete su mini-batch e aggiornare in modo atomico `nucleares_nn.npz` e `nucleares_model.json` alla chiusura (o periodicamente).

---

## Struttura del repository

| File | Ruolo |
| --- | --- |
| `nucleares_scada.py` | Server HTTP locale, hub di polling thread-safe e launcher desktop (`pywebview`) |
| `nucleares_advisor.py` | Telemetria gioco, modello adattivo, checklist, procedure guidate e TUI `rich` |
| `nucleares_mpc.py` | Modello fisico accoppiato, rete neurale residua (`ResidualMLP`) e ottimizzatore MPC/CEM |
| `scada_ui.html` | Interfaccia web completa, sinottici P&ID SVG, grafici e gestione temi |
| `nucleares_nn.npz` | Pesi della rete neurale residua |
| `nucleares_model.json` | Parametri del modello fisico adattivo |
| `build_app.py` | Script di packaging PyInstaller + zip |
| `.github/workflows/release.yml` | Build e pubblicazione automatica Windows/Linux su GitHub Releases |

Per chiudere correttamente e salvare su disco modello fisico e pesi della rete neurale, usa **Salva e Chiudi** in *Comandi & Procedure*, chiudi la finestra desktop oppure premi `CTRL+C` da terminale.

*(I file di cache `__pycache__/` e lo storico di training `nucleares_dataset.jsonl` sono esclusi da Git tramite `.gitignore` per mantenere il repository leggero.)*
