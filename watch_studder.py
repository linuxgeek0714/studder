import time
from pathlib import Path
from scratch_lab import OUTPUT_DIR, VINYL_DIR, render_batch

WATCH_VOCALS_DIR = Path("sample_drop")
WATCH_VINYL_DIR = Path(VINYL_DIR)
OUT_DIR = Path(OUTPUT_DIR)
POLL_INTERVAL_SEC = 1.5


def snapshot_wavs(folder: Path) -> dict[str, tuple[int, int]]:
    if not folder.exists():
        return {}
    state = {}
    for p in sorted(folder.glob("*.wav")):
        if p.name.startswith("."):
            continue
        stat = p.stat()
        state[str(p.resolve())] = (stat.st_mtime_ns, stat.st_size)
    return state


def wait_until_settled(path: Path, timeout_sec: float = 5.0):
    deadline = time.monotonic() + timeout_sec
    last_size = -1
    while time.monotonic() < deadline:
        if not path.exists():
            return False
        sz = path.stat().st_size
        if sz > 0 and sz == last_size:
            return True
        last_size = sz
        time.sleep(0.25)
    return path.exists() and path.stat().st_size > 0


def watch_loop():
    WATCH_VOCALS_DIR.mkdir(parents=True, exist_ok=True)
    WATCH_VINYL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    prev_vocals = snapshot_wavs(WATCH_VOCALS_DIR)
    prev_vinyl = snapshot_wavs(WATCH_VINYL_DIR)

    print(f"Watching '{WATCH_VOCALS_DIR}/' for vocal drops and '{WATCH_VINYL_DIR}/' for vinyl updates...")
    print(f"Batch outputs go to '{OUT_DIR}/'. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(POLL_INTERVAL_SEC)
            cur_vocals = snapshot_wavs(WATCH_VOCALS_DIR)
            cur_vinyl = snapshot_wavs(WATCH_VINYL_DIR)

            changed_vocals = [
                Path(k) for k, v in cur_vocals.items() if prev_vocals.get(k) != v
            ]
            vinyl_changed = cur_vinyl != prev_vinyl

            for wav_path in changed_vocals:
                if wait_until_settled(wav_path):
                    print(f"\nNew/updated vocal drop detected: {wav_path.name}")
                    render_batch(
                        input_wav=str(wav_path),
                        out_dir=str(OUT_DIR),
                        vinyl_dir=str(WATCH_VINYL_DIR),
                    )

            if vinyl_changed and not changed_vocals:
                existing_vocals = [Path(k) for k in cur_vocals.keys()]
                if existing_vocals:
                    print("\nVinyl bank updated — re-rendering dropped vocals...")
                    for wav_path in existing_vocals:
                        if wait_until_settled(wav_path):
                            render_batch(
                                input_wav=str(wav_path),
                                out_dir=str(OUT_DIR),
                                vinyl_dir=str(WATCH_VINYL_DIR),
                            )

            prev_vocals = cur_vocals
            prev_vinyl = cur_vinyl
    except KeyboardInterrupt:
        print("\nStopped watch_studder.py.")


if __name__ == "__main__":
    watch_loop()
