"""Development computer only. Pass the directory containing Kokoro 1.0 and voices.

Add clip names to render only those: render_operator.py /path/to/kokoro year_1945 after_1945
"""

import sys
import wave
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cellmate_pi.timeline import PACKS, load_packs

LINES = {
    "directory": "Operator. This is Dorothy, at the Bellweather exchange. For Sam at Cellmate, dial one. For Mabel, two. Sergeant Briggs, three. Frank, four. Artie, five. Reginald, six. To call a year gone by, dial seven. Or, for a little surprise, dial nine. I'll leave you the line.",
    "failed": "I'm sorry, we're having a little trouble with the lines.",
    "lost": "I'm afraid we've lost the connection. Try again in a minute, dear.",
    "hold": "One moment, please.",
    "invalid": "That number isn't in service just now.",
    "erased": "I've cleared the private notes here at the exchange.",
    "low": "The battery's running low, dear.",
    "critical": "Please plug in the telephone now. We're nearly out of power.",
    "unavailable": "I'm sorry, that line is out of order.",
    "retry": "One moment, please. I'll try that number again.",
    "year_ask": "Long distance. What year, please? Dial all four numbers.",
    "year_invalid": "My lines run from eighteen seventy-six up to today, dear. What year, please?",
    "year_nearest": "I can't raise that year just now. I'll try the nearest one I have.",
}
for pack in load_packs(Path(PACKS)).values():  # the Time Line's year packs carry their own lines
    LINES.update({f"year_{pack.year}": pack.connect_line, f"after_{pack.year}": pack.after_line})


def render(root, only=()):
    voice = Kokoro(str(root / "kokoro-v1.0.int8.onnx"), str(root / "voices-v1.0.bin"))
    for name, line in LINES.items():
        if not line or (only and name not in only):
            continue
        signal, rate = voice.create(line, voice="af_bella", speed=0.94, lang="en-us")
        with wave.open(f"assets/operator/{name}.wav", "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", ""))
            f.writeframes((np.clip(signal, -1, 1) * 28000).astype("<i2").tobytes())


if __name__ == "__main__":
    render(Path(sys.argv[1]), sys.argv[2:])
