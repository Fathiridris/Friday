#!/usr/bin/env python3
"""
Friday desktop voice assistant.

Double clap to wake Friday, then speak a command. See README.md for the list.

Run:
    python -m pip install -r requirements.txt
    python friday.py
"""

from __future__ import annotations

import hashlib
import logging
import re
import os
import random
import shutil
import subprocess
import sys
import time
import wave
import webbrowser
from pathlib import Path

from dotenv import load_dotenv
import numpy as np
import sounddevice as sd
import speech_recognition as sr

# --- tuning knobs -----------------------------------------------------------
SAMPLE_RATE = 44100
BLOCK_MS = 40
CHANNELS = 1

SPIKE_RATIO = 7.0
COOLDOWN_S = 0.45
MIN_DOUBLE_GAP_S = 0.05
MAX_DOUBLE_GAP_S = 0.35
RETRIGGER_RATIO = 0.55
NOISE_FLOOR_ALPHA = 0.992
MIN_RMS = 0.012
QUIET_GATE_MULT = 2.2  # update noise floor only when below floor * this
# Startup mic probe: if default input RMS stays below this, scan for a louder device.
INPUT_PROBE_S = 0.5
INPUT_SILENT_RMS = 0.001

# Cursor: focus existing instance (no -n). Set OPEN_NEW_CURSOR_ON_DOUBLE_CLAP for a new window as well.
FOCUS_EXISTING_CURSOR_ON_DOUBLE_CLAP = True
OPEN_NEW_CURSOR_ON_DOUBLE_CLAP = False
CURSOR_OPEN_FULLSCREEN = True

FRIDAY_WELCOME_ENABLED = True
FRIDAY_WELCOME_PHRASES = (
    "Welcome home, sir. I'm Friday, your AI assistant. It's good to have you back. What shall we work on today?",
    "Welcome back, sir. All systems are ready. How may I assist you today?",
    "Welcome home, sir. Friday is online and ready to assist. What can I do for you?",
    "Welcome back, sir. Everything is running smoothly. Is there anything I can help you with today?",
)
# Every spoken phrase is saved as WAV under .cache/friday_welcome/, so ElevenLabs is called once per phrase.
FRIDAY_WELCOME_CACHE_ENABLED = True

load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("clap_listen")


def block_samples() -> int:
    n = int(SAMPLE_RATE * BLOCK_MS / 1000)
    return max(n, 1)


def rms_mono(block: np.ndarray) -> float:
    if block.ndim > 1:
        block = np.mean(block.astype(np.float64), axis=1)
    else:
        block = block.astype(np.float64)
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(block**2)))


def _input_devices() -> list[tuple[int, dict]]:
    return [
        (i, dev)
        for i, dev in enumerate(sd.query_devices())
        if dev["max_input_channels"] >= 1
    ]


def _resolve_input_device_index(spec: str) -> int:
    spec = spec.strip()
    if spec.isdigit():
        idx = int(spec)
        sd.query_devices(idx)
        return idx
    needle = spec.lower()
    for idx, dev in _input_devices():
        if needle in dev["name"].lower():
            return idx
    raise ValueError(f"No input device matches {spec!r}")


def _probe_input_max_rms(device: int, blocksize: int) -> float | None:
    try:
        with sd.InputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=blocksize,
        ) as stream:
            peak = 0.0
            deadline = time.monotonic() + INPUT_PROBE_S
            while time.monotonic() < deadline:
                data, _ = stream.read(blocksize)
                peak = max(peak, rms_mono(data))
            return peak
    except sd.PortAudioError:
        return None


def _choose_input_device(blocksize: int) -> int:
    log.info("Audio devices:\n%s", sd.query_devices())

    override = (
        os.environ.get("FRIDAY_INPUT_DEVICE")
        or os.environ.get("JARVIS_INPUT_DEVICE")
        or ""
    ).strip()
    if override:
        try:
            idx = _resolve_input_device_index(override)
        except ValueError as e:
            log.error("%s", e)
            log.error("Set FRIDAY_INPUT_DEVICE to a device index or name substring.")
            raise SystemExit(1) from e
        name = sd.query_devices(idx)["name"]
        peak = _probe_input_max_rms(idx, blocksize)
        log.info("Using FRIDAY_INPUT_DEVICE [%d]: %s", idx, name)
        if peak is None:
            log.warning("Could not open configured mic; trying anyway.")
        elif peak < INPUT_SILENT_RMS:
            log.warning(
                "Configured mic looks silent (probe rms=%.5f). "
                "Check Windows input level or try another FRIDAY_INPUT_DEVICE.",
                peak,
            )
        else:
            log.info("Mic probe OK (rms=%.5f).", peak)
        return idx

    default = sd.default.device[0]
    if default is not None and default >= 0:
        default_name = sd.query_devices(default)["name"]
        peak = _probe_input_max_rms(default, blocksize)
        if peak is not None and peak >= INPUT_SILENT_RMS:
            log.info(
                "Using default microphone [%d]: %s (probe rms=%.5f)",
                default,
                default_name,
                peak,
            )
            return default
        log.warning(
            "Default mic [%d] %s is silent or unavailable (probe rms=%s); "
            "scanning other inputs...",
            default,
            default_name,
            f"{peak:.5f}" if peak is not None else "unopenable",
        )

    best_idx: int | None = None
    best_peak = -1.0
    for idx, dev in _input_devices():
        if default is not None and idx == default:
            continue
        peak = _probe_input_max_rms(idx, blocksize)
        if peak is not None and peak > best_peak:
            best_peak = peak
            best_idx = idx

    if best_idx is not None and best_peak >= INPUT_SILENT_RMS:
        log.info(
            "Auto-selected microphone [%d]: %s (probe rms=%.5f)",
            best_idx,
            sd.query_devices(best_idx)["name"],
            best_peak,
        )
        return best_idx

    if default is not None and default >= 0:
        log.warning("No active mic found; falling back to default [%d].", default)
        return default
    inputs = _input_devices()
    if not inputs:
        log.error("No input devices found.")
        raise SystemExit(1)
    idx, dev = inputs[0]
    log.warning("No active mic found; falling back to [%d] %s.", idx, dev["name"])
    return idx


def _elevenlabs_pcm_sample_rate(output_format: str) -> int:
    override = (os.environ.get("ELEVENLABS_PCM_SAMPLE_RATE") or "").strip()
    if override.isdigit():
        return int(override)
    if output_format.startswith("pcm_"):
        try:
            return int(output_format.split("_", maxsplit=1)[1])
        except (ValueError, IndexError):
            pass
    return 24000


def elevenlabs_env_config() -> tuple[str, str, str, int]:
    """voice_id, model_id, output_format, pcm_sample_rate."""
    voice = (os.environ.get("ELEVENLABS_VOICE_ID") or "").strip()
    model = (os.environ.get("ELEVENLABS_MODEL_ID") or "eleven_multilingual_v2").strip()
    fmt = (os.environ.get("ELEVENLABS_OUTPUT_FORMAT") or "pcm_24000").strip()
    rate = _elevenlabs_pcm_sample_rate(fmt)
    return voice, model, fmt, rate


def _friday_welcome_cache_dir() -> Path:
    base = Path(__file__).resolve().parent
    override = (
        os.environ.get("FRIDAY_WELCOME_CACHE_DIR")
        or os.environ.get("JARVIS_WELCOME_CACHE_DIR")
        or ""
    ).strip()
    if override:
        return Path(override).expanduser().resolve()
    return base / ".cache" / "friday_welcome"


def _friday_welcome_cache_path(
    text: str, voice_id: str, model_id: str, output_format: str
) -> Path:
    key = f"{text}|{voice_id}|{model_id}|{output_format}".encode()
    digest = hashlib.sha256(key).hexdigest()[:24]
    return _friday_welcome_cache_dir() / f"{digest}.wav"


def _play_pcm_wav_file(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            rate = wf.getframerate()
            if ch != 1 or sw != 2:
                log.warning("Unsupported cached WAV (channels=%s, width=%s).", ch, sw)
                return False
            raw = wf.readframes(wf.getnframes())
    except (OSError, wave.Error) as e:
        log.warning("Could not read cached audio: %s", e)
        return False
    if not raw:
        return False
    pcm_i16 = np.frombuffer(raw, dtype=np.int16)
    pcm_f = pcm_i16.astype(np.float32) / 32768.0
    try:
        sd.play(pcm_f, rate)
        sd.wait()
    except Exception as e:
        log.warning("Could not play cached audio: %s", e)
        return False
    return True


def _save_pcm_wav_file(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        tmp.replace(path)
    except OSError:
        if tmp.is_file():
            tmp.unlink(missing_ok=True)
        raise


# --- voice command settings ---------------------------------------------------
COMMAND_LANGUAGE = "en-US"
COMMAND_RECORD_SECONDS = 5.0
COMMAND_SAMPLE_RATE = 16000
UNKNOWN_COMMAND_RESPONSE = "I didn't catch that. Could you repeat it?"
GREETING_NO_HELP_RESPONSES = {
    "no",
    "nope",
    "no thanks",
    "no thank you",
    "not now",
    "not right now",
    "not at the moment",
    "no need",
    "no need thanks",
    "i don't need help",
    "i don't need assistance",
}
GREETING_STANDBY_RESPONSE = "Very well, sir. I'll be standing by."
# After this many recordings in a row without understandable speech, go back to clap standby.
MAX_SILENT_ROUNDS = 3


def say_friday(text: str) -> None:
    """Speak English text through ElevenLabs, reusing cached audio when possible."""
    text = text.strip()
    if not text:
        return

    vid, model_id, output_format, pcm_rate = elevenlabs_env_config()
    if not vid:
        log.warning("Set ELEVENLABS_VOICE_ID in the environment for ElevenLabs TTS.")
        return

    cache_path = _friday_welcome_cache_path(text, vid, model_id, output_format)
    if FRIDAY_WELCOME_CACHE_ENABLED and cache_path.is_file():
        if _play_pcm_wav_file(cache_path):
            return

    api_key = (os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    if not api_key:
        log.warning("Set ELEVENLABS_API_KEY in the environment for ElevenLabs TTS.")
        return

    try:
        from elevenlabs.client import ElevenLabs
        client = ElevenLabs(api_key=api_key)
        chunks = client.text_to_speech.convert(
            voice_id=vid,
            text=text,
            model_id=model_id,
            output_format=output_format,
        )
        raw = b"".join(chunks)
        if not raw:
            log.warning("ElevenLabs returned empty audio.")
            return

        if FRIDAY_WELCOME_CACHE_ENABLED:
            try:
                _save_pcm_wav_file(cache_path, raw, pcm_rate)
            except OSError as e:
                log.warning("Could not save audio cache: %s", e)

        pcm_i16 = np.frombuffer(raw, dtype=np.int16)
        pcm_f = pcm_i16.astype(np.float32) / 32768.0
        sd.play(pcm_f, pcm_rate)
        sd.wait()
    except Exception as e:
        log.warning("Friday speech failed: %s", e)


def listen_for_command(input_device: int) -> str | None:
    """Record a short English utterance and convert it to text."""
    log.info("Listening for a command...")
    try:
        audio = sd.rec(
            int(COMMAND_RECORD_SECONDS * COMMAND_SAMPLE_RATE),
            samplerate=COMMAND_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            device=input_device,
        )
        sd.wait()

        raw = audio.reshape(-1).tobytes()
        recognizer = sr.Recognizer()
        audio_data = sr.AudioData(raw, COMMAND_SAMPLE_RATE, 2)

        text = recognizer.recognize_google(
            audio_data,
            language=COMMAND_LANGUAGE,
        ).strip().lower()

        log.info("Heard command: %s", text)
        return text

    except sr.UnknownValueError:
        log.info("Speech could not be understood.")
        return None
    except sr.RequestError as e:
        log.warning("Speech recognition service error: %s", e)
        return None
    except Exception as e:
        log.warning("Could not listen for command: %s", e)
        return None


def open_chrome_command() -> None:
    """Open Google Chrome without navigating to a specific website."""
    chrome = _chrome_executable()
    try:
        if chrome:
            subprocess.Popen(
                [chrome],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        else:
            webbrowser.open("https://www.google.com")
    except OSError as e:
        log.warning("Could not open Chrome: %s", e)


def open_url_command(url: str) -> None:
    """Open a URL using the default browser."""
    try:
        if sys.platform == "win32":
            os.startfile(url)
        else:
            webbrowser.open(url)
    except OSError as e:
        log.warning("Could not open URL: %s", e)


def _which_executable(*names: str) -> str | None:
    for name in names:
        executable = shutil.which(name)
        if executable and os.path.isfile(executable):
            return executable
    return None


def _newest_existing_file(candidates: list[str]) -> str | None:
    existing: list[tuple[float, str]] = []
    for candidate in candidates:
        try:
            if os.path.isfile(candidate):
                existing.append((os.path.getmtime(candidate), candidate))
        except OSError:
            continue
    if not existing:
        return None
    return max(existing, key=lambda item: item[0])[1]


def _launch_desktop_app(executable: str | None, app_name: str) -> bool:
    if not executable:
        log.warning("Could not find %s.", app_name)
        return False

    popen_kw: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    working_dir = os.path.dirname(executable)
    if working_dir:
        popen_kw["cwd"] = working_dir
    if sys.platform == "win32":
        popen_kw["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        subprocess.Popen([executable], **popen_kw)
        return True
    except OSError as e:
        log.warning("Could not open %s: %s", app_name, e)
        return False


def _zed_executable() -> str | None:
    executable = _which_executable("zed.exe", "zed")
    if executable:
        return executable
    if sys.platform != "win32":
        return None

    candidates: list[str] = []
    local = os.environ.get("LOCALAPPDATA", "")
    if local:
        candidates.extend(
            [
                os.path.join(local, "Programs", "Zed", "Zed.exe"),
                os.path.join(local, "Zed", "Zed.exe"),
            ]
        )
    for base in (
        os.environ.get("ProgramFiles", ""),
        os.environ.get("ProgramFiles(x86)", ""),
    ):
        if base:
            candidates.append(os.path.join(base, "Zed", "Zed.exe"))
    return _newest_existing_file(candidates)


def _roblox_executable() -> str | None:
    executable = _which_executable(
        "roblox-playerbeta.exe", "roblox-playerbeta", "roblox.exe", "roblox"
    )
    if executable:
        return executable
    if sys.platform != "win32":
        return None

    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return None

    candidates = [
        os.path.join(local, "Programs", "ROBLOX", "PlayerBeta", "roblox-playerbeta.exe"),
        os.path.join(local, "Roblox", "Versions", "RobloxPlayerBeta.exe"),
    ]
    versions_dir = Path(local) / "Roblox" / "Versions"
    if versions_dir.is_dir():
        # Roblox can retain several versioned players; use the most recently updated one.
        candidates.extend(
            str(path)
            for path in versions_dir.glob("version-*/RobloxPlayerBeta.exe")
        )
    return _newest_existing_file(candidates)


def _discord_executable() -> str | None:
    executable = _which_executable("discord.exe", "discord")
    if executable:
        return executable
    if sys.platform != "win32":
        return None

    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return None

    discord_dir = Path(local) / "Discord"
    root_executable = discord_dir / "Discord.exe"
    if root_executable.is_file():
        return str(root_executable)

    candidates = [
        str(path)
        for pattern in ("app-*/Discord.exe", "phoenix-*/Discord.exe")
        for path in discord_dir.glob(pattern)
    ]
    return _newest_existing_file(candidates)


def _spotify_executable() -> str | None:
    executable = _which_executable("spotify.exe", "spotify")
    if executable:
        return executable
    if sys.platform != "win32":
        return None

    local = os.environ.get("LOCALAPPDATA", "")
    if not local:
        return None

    candidate = Path(local) / "Spotify" / "Spotify.exe"
    return str(candidate) if candidate.is_file() else None


def launch_spotify_command() -> bool:
    """Launch the Spotify desktop app and report whether a process was started."""
    return _launch_desktop_app(_spotify_executable(), "Spotify")


def open_zed_command() -> bool:
    """Open Zed Desktop and report whether a process was started."""
    return _launch_desktop_app(_zed_executable(), "Zed")


def open_roblox_command() -> bool:
    """Open the installed Roblox desktop player."""
    return _launch_desktop_app(_roblox_executable(), "Roblox Desktop")


def open_discord_command() -> bool:
    """Open the installed Discord desktop app."""
    return _launch_desktop_app(_discord_executable(), "Discord")


def open_vscode_command() -> None:
    """Open VS Code or Cursor if the VS Code command is unavailable."""
    vscode = shutil.which("code")
    if vscode:
        try:
            subprocess.Popen(
                [vscode],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            return
        except OSError as e:
            log.warning("Could not open VS Code: %s", e)

    # Fall back to the existing Cursor executable used by this project.
    open_cursor_window()


def _press_windows_key(vk: int) -> None:
    import ctypes
    KEYEVENTF_KEYUP = 0x0002
    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
    ctypes.windll.user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


def set_windows_mute(mute: bool) -> None:
    """Mute or unmute Windows, whatever the current state is."""
    if sys.platform != "win32":
        log.warning("The mute command is currently supported on Windows only.")
        return

    # Volume up unmutes; volume down restores the previous level.
    _press_windows_key(0xAF)  # VK_VOLUME_UP
    _press_windows_key(0xAE)  # VK_VOLUME_DOWN
    if mute:
        _press_windows_key(0xAD)  # VK_VOLUME_MUTE


def normalize_command(command: str) -> str:
    """Lowercase, drop punctuation, wake word and politeness, and unify verbs."""
    command = re.sub(r"[\s,.!?]+", " ", command.lower()).strip()
    command = re.sub(r"^(hey )?friday\b", "", command).strip()
    command = re.sub(r"^(please |can you |could you |tolong )+", "", command)
    command = re.sub(r"( please| dong| ya)+$", "", command)
    command = re.sub(r"^(launch|start|buka|jalankan) ", "open ", command)
    return re.sub(r" website$", "", command)


def execute_voice_command(command: str, *, respond_unknown: bool = True) -> bool:
    """
    Execute one supported command.
    Returns False when Friday should close.
    """
    command = normalize_command(command)
    target = command.removeprefix("open ")

    if target == "chrome":
        say_friday("Opening Chrome.")
        open_chrome_command()
    elif target == "youtube":
        say_friday("Opening YouTube.")
        open_url_command("https://www.youtube.com")
    elif target == "spotify":
        say_friday("Opening Spotify.")
        if not launch_spotify_command():
            open_url_command("https://open.spotify.com")
    elif target in {"vscode", "vs code", "visual studio code"}:
        say_friday("Opening Visual Studio Code.")
        open_vscode_command()
    elif target in {"zed", "code editor"}:
        if open_zed_command():
            say_friday("Opening Zed.")
        else:
            say_friday("I couldn't find Zed. Please install it or add it to PATH.")
    elif target == "roblox":
        if open_roblox_command():
            say_friday("Opening Roblox.")
        else:
            say_friday("I couldn't find Roblox Desktop. Please install Roblox and try again.")
    elif target == "github":
        say_friday("Opening GitHub.")
        open_url_command("https://github.com")
    elif target in {"chatgpt", "chat gpt"}:
        say_friday("Opening ChatGPT.")
        open_url_command("https://chatgpt.com")
    elif target == "discord":
        if open_discord_command():
            say_friday("Opening Discord.")
        else:
            say_friday("I couldn't find Discord. Please install the desktop app and try again.")
    elif command in {"mute", "mute volume", "mute the volume"}:
        say_friday("Muting.")  # speak before the sound goes off
        set_windows_mute(True)
    elif command in {"unmute", "unmute volume", "unmute the volume"}:
        set_windows_mute(False)
        say_friday("Unmuted.")
    elif command in {"close friday", "stop friday", "exit friday", "tutup friday"}:
        say_friday("Goodbye.")
        return False
    elif respond_unknown:
        say_friday(UNKNOWN_COMMAND_RESPONSE)
    return True


def run_voice_assistant(input_device: int) -> bool:
    """
    Greet, then handle commands.
    Returns True to go back to clap standby, False to quit.
    """
    if FRIDAY_WELCOME_ENABLED and FRIDAY_WELCOME_PHRASES:
        say_friday(random.choice(FRIDAY_WELCOME_PHRASES))
        response = listen_for_command(input_device)
        if response:
            normalized_response = re.sub(r"[\s,.!?]+", " ", response.lower()).strip()
            if normalized_response in GREETING_NO_HELP_RESPONSES:
                say_friday(GREETING_STANDBY_RESPONSE)
                return True
            if not execute_voice_command(response, respond_unknown=False):
                return False

    silent_rounds = 0
    while silent_rounds < MAX_SILENT_ROUNDS:
        command = listen_for_command(input_device)
        if not command:
            silent_rounds += 1
            continue
        silent_rounds = 0
        if not execute_voice_command(command):
            return False
    return True


def _chrome_executable() -> str | None:
    if sys.platform == "win32":
        for base in (
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            os.environ.get("LOCALAPPDATA", ""),
        ):
            if not base:
                continue
            p = os.path.join(base, "Google", "Chrome", "Application", "chrome.exe")
            if os.path.isfile(p):
                return p
    return shutil.which("google-chrome") or shutil.which("chrome")


def _cursor_executable() -> str | None:
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        for sub in ("Programs\\cursor\\Cursor.exe", "Programs\\Cursor\\Cursor.exe"):
            if local:
                p = os.path.join(local, *sub.split("\\"))
                if os.path.isfile(p):
                    return p
    return shutil.which("cursor")


def _cursor_largest_main_hwnd_win32() -> int | None:
    """Largest top-level Cursor.exe window (visible or minimized)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    GW_OWNER = 4
    GWL_EXSTYLE = -20
    WS_EX_TOOLWINDOW = 0x00000080
    candidates: list[tuple[int, wintypes.HWND]] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum(hwnd: wintypes.HWND, _lp: wintypes.LPARAM) -> bool:
        if user32.GetWindow(hwnd, GW_OWNER):
            return True
        if user32.GetWindowLongW(hwnd, GWL_EXSTYLE) & WS_EX_TOOLWINDOW:
            return True
        if not user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0:
            return True
        hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
        if not hproc:
            return True
        try:
            buf = ctypes.create_unicode_buffer(4096)
            sz = wintypes.DWORD(len(buf))
            if not kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(sz)):
                return True
            exe_path = buf.value
        finally:
            kernel32.CloseHandle(hproc)
        if os.path.basename(exe_path).lower() != "cursor.exe":
            return True
        r = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return True
        w, h = r.right - r.left, r.bottom - r.top
        if w < 200 or h < 200:
            return True
        candidates.append((w * h, hwnd))
        return True

    user32.EnumWindows(_enum, 0)
    if not candidates:
        return None
    return int(max(candidates, key=lambda t: t[0])[1])


def _cursor_foreground_hwnd_win32(hwnd: int) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    SW_RESTORE = 9
    user32.ShowWindow(hwnd, SW_RESTORE)
    fg = user32.GetForegroundWindow()
    tid_tgt = user32.GetWindowThreadProcessId(hwnd, None)
    tid_fg = user32.GetWindowThreadProcessId(fg, None) if fg else 0
    if tid_fg and tid_tgt:
        user32.AttachThreadInput(tid_fg, tid_tgt, True)
    user32.SetForegroundWindow(hwnd)
    if tid_fg and tid_tgt:
        user32.AttachThreadInput(tid_fg, tid_tgt, False)


def _cursor_send_f11_fullscreen_win32(hwnd: int) -> None:
    """F11 toggles Zen/fullscreen in Cursor (Electron)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    KEYEVENTF_KEYUP = 0x0002
    VK_F11 = 0x7A
    _cursor_foreground_hwnd_win32(hwnd)
    user32.keybd_event(VK_F11, 0, 0, 0)
    user32.keybd_event(VK_F11, 0, KEYEVENTF_KEYUP, 0)


def _focus_existing_cursor_window_win32() -> bool:
    """Bring an existing Cursor.exe main window to the foreground (no new process)."""
    if sys.platform != "win32":
        return False
    hwnd = _cursor_largest_main_hwnd_win32()
    if hwnd is None:
        return False
    _cursor_foreground_hwnd_win32(hwnd)
    return True


def open_cursor_window() -> None:
    if not FOCUS_EXISTING_CURSOR_ON_DOUBLE_CLAP and not OPEN_NEW_CURSOR_ON_DOUBLE_CLAP:
        return
    exe = _cursor_executable()
    if not exe:
        log.warning(
            "Could not find Cursor (install app or add the `cursor` command to PATH)."
        )
        return
    popen_kw: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        popen_kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        if FOCUS_EXISTING_CURSOR_ON_DOUBLE_CLAP:
            focused = (
                sys.platform == "win32" and _focus_existing_cursor_window_win32()
            )
            if not focused:
                subprocess.Popen([exe], **popen_kw)
        if OPEN_NEW_CURSOR_ON_DOUBLE_CLAP:
            subprocess.Popen([exe, "-n"], **popen_kw)
    except OSError as e:
        log.warning("Could not start or focus Cursor: %s", e)
        return
    if sys.platform == "win32" and CURSOR_OPEN_FULLSCREEN:
        time.sleep(0.5)
        hwnd = _cursor_largest_main_hwnd_win32()
        if hwnd is not None:
            _cursor_send_f11_fullscreen_win32(hwnd)
        else:
            log.warning("Cursor fullscreen: no Cursor window found to send F11.")


def wait_for_double_clap(input_idx: int, blocksize: int) -> None:
    """Block until a double clap is heard. The stream is closed on return."""
    noise_floor = 1e-4
    last_logged_double = 0.0
    first_clap_time: float | None = None
    spike_armed = True

    log.info(
        "Listening for a double clap (%.2f–%.2fs apart). Ctrl+C to stop.",
        MIN_DOUBLE_GAP_S,
        MAX_DOUBLE_GAP_S,
    )
    # The stream is closed before speech recognition starts, avoiding
    # two simultaneous PortAudio streams on the same microphone.
    with sd.InputStream(
        device=input_idx,
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=blocksize,
    ) as stream:
        while True:
            data, overflowed = stream.read(blocksize)
            if overflowed:
                log.warning("Input overflow; try a larger BLOCK_MS")

            level = rms_mono(data)

            quiet_gate = noise_floor * QUIET_GATE_MULT
            if level < quiet_gate:
                noise_floor = NOISE_FLOOR_ALPHA * noise_floor + (
                    1.0 - NOISE_FLOOR_ALPHA
                ) * level
                noise_floor = max(noise_floor, 1e-7)

            threshold = max(noise_floor * SPIKE_RATIO, MIN_RMS)
            now = time.monotonic()
            retrigger_level = threshold * RETRIGGER_RATIO

            if level < retrigger_level:
                spike_armed = True

            if (
                spike_armed
                and level >= threshold
                and (now - last_logged_double) >= COOLDOWN_S
            ):
                spike_armed = False

                if first_clap_time is None:
                    first_clap_time = now
                else:
                    gap = now - first_clap_time

                    if gap < MIN_DOUBLE_GAP_S:
                        pass
                    elif gap <= MAX_DOUBLE_GAP_S:
                        first_clap_time = None
                        last_logged_double = now
                        log.info(
                            "Double clap detected (gap=%.3fs). "
                            "Activating Friday voice assistant."
                            ,
                            gap,
                        )
                        return
                    else:
                        first_clap_time = now


def main() -> int:
    blocksize = block_samples()
    input_idx = _choose_input_device(blocksize)

    try:
        while True:
            wait_for_double_clap(input_idx, blocksize)
            if not run_voice_assistant(input_idx):
                break
    except KeyboardInterrupt:
        log.info("Stopped.")
    except sd.PortAudioError as e:
        log.error("Audio error: %s", e)
        log.error(
            "If PortAudio fails, check the microphone and Windows audio drivers."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
