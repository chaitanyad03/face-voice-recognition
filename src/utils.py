import os, time

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def get_run_logger(run_dir="runs"):
    ensure_dir(run_dir)
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(run_dir, f"run_{ts}.log")
    def log(msg):
        s = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(s)
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(s + "\n")
        except Exception:
            pass
    return log, path
