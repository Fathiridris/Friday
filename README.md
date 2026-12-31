# Friday

Desktop voice assistant: **double clap**, hear a welcome, then speak a command in English.

After about three recordings without understandable speech, Friday goes back to waiting for a double clap.

## Commands

"Open" can also be said as "launch", "start", "buka" or "jalankan".

| Command | Action |
| ------- | ------ |
| open chrome / youtube / github / chatgpt | Opens the browser or site |
| open spotify / discord / roblox | Opens the desktop app (Spotify falls back to the web player) |
| open visual studio code / vs code | Opens VS Code (falls back to Cursor) |
| open code editor / zed | Opens Zed |
| mute / unmute | Windows volume |
| close friday | Quits |

## Setup

From this project directory:

```bash
python -m pip install -r requirements.txt
```

## Environment variables

The script loads a **`.env` file** in the same folder as `friday.py` (via `python-dotenv`). You can also set variables in the shell.

### Required (ElevenLabs voice)

| Variable | Purpose |
| -------- | ------- |
| `ELEVENLABS_API_KEY` | API key from [ElevenLabs](https://elevenlabs.io). |
| `ELEVENLABS_VOICE_ID` | Voice ID from the ElevenLabs app (My Voices / library). |

Without these, Friday stays silent (commands still run).

### Optional

| Variable | Purpose |
| -------- | ------- |
| `ELEVENLABS_MODEL_ID` | TTS model (default in code: `eleven_multilingual_v2`). |
| `ELEVENLABS_OUTPUT_FORMAT` | e.g. `pcm_24000` (must match playback expectations). |
| `ELEVENLABS_PCM_SAMPLE_RATE` | Override PCM sample rate if it differs from the format name. |
| `FRIDAY_WELCOME_CACHE_DIR` | Custom folder for cached welcome WAV (default: `.cache/friday_welcome/` under the project). |
| `FRIDAY_INPUT_DEVICE` | Optional mic override: **integer** index or **substring** of the device name. If unset, the script uses the Windows default; when that mic is silent, it auto-picks the loudest working input. List devices: `python -c "import sounddevice as sd; print(sd.query_devices())"`. |

> **Migration note:** `FRIDAY_INPUT_DEVICE` and `FRIDAY_WELCOME_CACHE_DIR` are the primary names. Legacy `JARVIS_INPUT_DEVICE` and `JARVIS_WELCOME_CACHE_DIR` values are still accepted as fallbacks. The `.env` file was not modified during rebranding; rename those keys manually when convenient.

Example `.env`:

```env
ELEVENLABS_API_KEY=your_key_here
ELEVENLABS_VOICE_ID=your_voice_id_here
```

## Run

```bash
python friday.py
```

Allow the microphone if Windows prompts you. Stop with **Ctrl+C**.

## Tuning

Edit the constants at the top of `friday.py`:

| Constant      | Effect                                                            |
| ------------- | ----------------------------------------------------------------- |
| `SPIKE_RATIO` | Increase if you get false triggers; decrease if claps are missed. |
| `COOLDOWN_S`  | Minimum time between two logged claps.                            |
| `BLOCK_MS`    | Larger = slightly less CPU, a bit less precise timing.            |
| `MIN_RMS`     | Floor on how loud a block must be (helps in very quiet rooms).  |
| `SAMPLE_RATE` | Try `48000` if your device does not like `44100`.                 |

## Troubleshooting

- **Wrong or quiet mic:** On startup the script probes your default Windows input. If it is silent, it **auto-selects** the loudest working mic. To force a specific device, set `FRIDAY_INPUT_DEVICE` in `.env` (index or name substring from `sounddevice.query_devices()`).
- **PortAudio / audio errors:** Update audio drivers or try another `SAMPLE_RATE`.
- **No reaction to claps:** Lower `SPIKE_RATIO` slightly or speak/clap closer to the mic.
- **Spam logs:** Raise `SPIKE_RATIO` or `COOLDOWN_S`.
- **No welcome speech:** Set `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` in `.env` and restart the terminal so variables load.

## License

MIT, see [LICENSE](LICENSE).
