# facevoice — Phase 3 (Unified & Full)
One-window app that simultaneously runs:
- Drowsiness (EAR) from face landmarks
- Facial emotion (DeepFace, with heuristic fallback)
- Voice emotion (live mic) with lightweight heuristics
- Fusion of face + voice (and drowsiness bias)
- Minimal, clean UI overlay; logs to `runs/`

## Quick Start (Windows CMD)
1. Unzip anywhere (e.g., `C:\Users\<you>\facevoice_phase3`)
2. Open **Command Prompt** in that folder
3. Create & activate venv (Python 3.10–3.12 recommended):
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```
4. Install deps:
   ```cmd
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Run:
   ```cmd
   python main.py
   ```

Press `q` to quit.

### Notes
- DeepFace may install TensorFlow; logs are suppressed by default.
- If mic is busy/missing, app falls back to neutral voice emotion.
- If DeepFace fails to load, app uses the heuristic facial detector.
- Configurable thresholds live in `config.py`.
