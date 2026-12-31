"""Small ANSI dashboard with native Windows and POSIX input."""

import contextlib
import os
import re
import shutil
import sys
import time

ESC = "\x1b"
RESET = ESC + "[0m"
GREEN = ESC + "[92m"
RED = ESC + "[91m"
DIM = ESC + "[90m"
BLUE = ESC + "[96m"
BOLD = ESC + "[1m"
INVERSE = ESC + "[7m"
SORTS = ["median", "name", "context", "provider"]


@contextlib.contextmanager
def terminal():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        handle = wintypes.HANDLE(kernel.GetStdHandle(-11))
        mode = wintypes.DWORD()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)) or not kernel.SetConsoleMode(handle, mode.value | 4):
            raise OSError("no VT console available, try --once")
    else:
        import termios
        import tty
        fd = sys.stdin.fileno()
        previous = termios.tcgetattr(fd)
        tty.setcbreak(fd)
    try:
        print("\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h", end="", flush=True)
        yield
    finally:
        try:
            print("\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[?1049l" + RESET, end="", flush=True)
        finally:
            if os.name == "nt":
                kernel.SetConsoleMode(handle, mode.value)
            else:
                termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def keypress():
    if os.name == "nt":
        import msvcrt
        if not msvcrt.kbhit():
            time.sleep(0.08)
            return ""
        k = msvcrt.getwch()
        if k in ("\x00", "\xe0"):
            return {"H": "UP", "P": "DOWN", "?": "F5"}.get(msvcrt.getwch(), "")
        return k

    import select
    fd = sys.stdin.fileno()
    if not select.select([fd], [], [], 0.1)[0]:
        return ""
    # A closed input remains readable. Only an empty byte string means EOF.
    key = os.read(fd, 1)
    if not key:
        return None
    if key != b"\x1b":
        return key.decode("ascii", "ignore")
    seq = ""
    for _ in range(25):
        if not select.select([fd], [], [], 0.025)[0]:
            break
        byte = os.read(fd, 1)
        if not byte:
            return None
        seq += byte.decode("ascii", "ignore")
        if seq.endswith(("A", "B", "~", "M", "m")):
            break
    if not seq:
        return ESC
    if re.fullmatch(r"\[<0;\d+;\d+M", seq):
        return seq
    return {"[A": "UP", "[B": "DOWN", "[15~": "F5"}.get(seq, "")


def fits(width, height):
    return width >= 44 and height >= 9


def render(rows, selected, width, height, sort, query, mode, message, pending):
    if not fits(width, height):
        return ["Resize to 44 x 9 or use --once"[:width - 1]], 0
    width -= 1
    visible = height - 7
    start = max(0, min(selected - visible // 2, len(rows) - visible))
    extra = width >= 76
    name_width = width - (42 if extra else 25)
    label = "provider / model".ljust(name_width) + "    median    status"
    if extra:
        label += "        ctx     n"
    lines = [
        BOLD + "TETRALATENCY" + RESET + BLUE + f"   {mode}" + RESET + DIM + f"   {len(rows)} models" + RESET,
        (f"sort {sort}    filter /{query}")[:width],
        DIM + label[:width] + RESET,
    ]
    for i, row in enumerate(rows[start:start + visible], start):
        name = row.name
        if len(name) > name_width:
            left = name_width // 2
            name = name[:left] + "~" + name[-(name_width - left - 1):]
        ms = f"{row.median:.0f} ms" if row.samples else "-"
        state = "waiting" if row.name in pending else row.status
        line = f"{name:<{name_width}} {ms:>9}    {state:<11.11}"
        if extra:
            context = f"{row.context:,}" if row.context else "-"
            line += f"{context:>9} {len(row.samples):>4}"
        color = GREEN if state == "ok" else (DIM if state in ("pending", "waiting") else RED)
        lines.append((INVERSE if i == selected else color) + line[:width].ljust(width) + RESET)
    if not rows:
        lines.append("No matching models")
    lines.extend([""] * max(0, height - 4 - len(lines)))
    if rows:
        row = rows[selected]
        elapsed = int(max(0, time.time() - row.last)) if row.last else 0
        age = f"last probe {elapsed}s ago" if row.last else ("simulated" if mode == "DEMO" else "no sample")
        detail = f"{age}   history " + "  ".join(f"{x:.0f}" for x in row.samples) + " ms"
        lines += [BOLD + row.name[:width] + RESET, DIM + detail[:width] + RESET]
    else:
        lines += ["", ""]
    help_text = "Up/Down  / search  Tab sort  Q quit"
    if mode == "LIVE":
        help_text += "  F5 refresh  Enter apply"
    lines.extend([BLUE + str(message)[:width] + RESET, help_text[:width]])
    return lines, start


def dashboard(rows, sampler, path, sort_key, apply, persist, failures):
    mode = "LIVE" if sampler else "DEMO"
    message = "Synthetic data. No requests or config changes." if not sampler else "Median of last 5 successful requests"
    if failures:
        message = ", ".join(f"{k}: {v}" for k, v in failures.items())
    selected, order, query = 0, 0, ""
    frozen = confirmation_size = None
    editing = False
    sorts = [sort_key, lambda r: (r.model, r.provider), lambda r: (-r.context, r.name), lambda r: r.name]
    with terminal():
        last_frame = None
        while True:
            if sampler:
                if sampler.collect():
                    persist()
                for item in rows:
                    sampler.submit(item)
            shown = sorted((r for r in rows if query.lower() in r.name.lower()), key=sorts[order])
            selected = max(0, min(selected, len(shown) - 1))
            size = shutil.get_terminal_size()
            width, height = size
            if frozen and size != confirmation_size:
                frozen = None
                message = "Resized. Press Enter to confirm again."
            prompt = message
            if editing:
                prompt = f"Filter: {query}_"
            if frozen:
                target = "all agents and categories" if path.stem == "oh-my-opencode" else "OpenCode default"
                prompt = f"Y/N set {target} to {frozen.config_id}?"
                if len(prompt) >= width:
                    frozen = None
                    prompt = message = "Widen the terminal to confirm this model."
            lines, start = render(shown, selected, width, height, SORTS[order], query, mode, prompt,
                                  sampler.pending if sampler else {})
            frame = "\x1b[H" + "\x1b[K\r\n".join(lines) + "\x1b[K\x1b[J"
            if frame != last_frame:
                print(frame, end="", flush=True)
                last_frame = frame
            key = keypress()
            if key is None:
                return 0
            if not key:
                continue
            if key == "\x03":
                return 130
            if not fits(width, height):
                if key in (ESC, "q", "Q"):
                    return 0
                continue
            if frozen:
                if key.lower() == "y" and shutil.get_terminal_size() == size:
                    try:
                        backup = apply(frozen, path)
                        message = f"Updated {path.name}. Backup: {backup.name}"
                    except (OSError, ValueError) as exc:
                        message = f"Could not update {path.name}: {exc}"
                else:
                    message = "Cancelled"
                frozen = None
            elif editing:
                if key in (ESC, "\n", "\r"):
                    editing = False
                    if key == ESC:
                        query = ""
                elif key in ("\x08", "\x7f"):
                    query = query[:-1]
                elif len(key) == 1 and key.isascii() and key.isprintable():
                    query = (query + key)[:80]
                selected = 0
            elif key in (ESC, "q", "Q"):
                return 0
            elif key == "UP":
                selected -= 1
            elif key == "DOWN":
                selected += 1
            elif key == "\t":
                order = (order + 1) % len(sorts)
                selected = 0
            elif key == "F5" and shown and sampler:
                sampler.submit(shown[selected], force=True)
            elif key in ("\n", "\r") and shown and sampler:
                frozen, confirmation_size = shown[selected], size
            elif key.startswith("[<"):
                _, x, y = map(int, key[2:-1].split(";"))
                if y == 3:
                    order = 1 if x < width - 42 else (2 if x > width - 14 and width >= 76 else 0)
                elif 4 <= y <= height - 4:
                    selected = start + y - 4
            elif len(key) == 1 and key.isprintable() and key.isascii():
                editing = True
                query = "" if key == "/" else key
                selected = 0
