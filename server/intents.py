"""Maps a transcript to a TV action (adb shell commands) and a spoken reply."""

import difflib
import re
from dataclasses import dataclass, field

# Spoken name -> (package, display name). Longer names are matched first.
APPS = {
    "youtube music": ("com.google.android.youtube.tvmusic", "YouTube Music"),
    "youtube": ("com.google.android.youtube.tv", "YouTube"),
    "netflix": ("com.netflix.ninja", "Netflix"),
    "prime video": ("com.amazon.amazonvideo.livingroom", "Prime Video"),
    "amazon prime": ("com.amazon.amazonvideo.livingroom", "Prime Video"),
    "prime": ("com.amazon.amazonvideo.livingroom", "Prime Video"),
    "hotstar": ("in.startv.hotstar", "Hotstar"),
    "jio hotstar": ("in.startv.hotstar", "Hotstar"),
    "jellyfin": ("org.jellyfin.androidtv", "Jellyfin"),
    "sony liv": ("com.sonyliv", "Sony LIV"),
    "crunchyroll": ("com.crunchyroll.crunchyroid", "Crunchyroll"),
    "apple tv": ("com.apple.atve.sony.appletv", "Apple TV"),
    "mx player": ("com.mxtech.videoplayer.television", "MX Player"),
    "moonlight": ("com.limelight", "Moonlight"),
    "play store": ("com.android.vending", "Play Store"),
}

VOLUME = "cmd media_session volume --stream 3"


@dataclass
class Intent:
    name: str
    reply: str
    commands: list[str] = field(default_factory=list)  # adb shell commands, run in order
    volume_delta: int = 0                               # relative volume change, resolved against the TV


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def find_app(text: str):
    """Exact name match first, then fuzzy match over word n-grams (handles 'net flicks', 'jelly fin')."""
    for name in sorted(APPS, key=len, reverse=True):
        if re.search(rf"\b{name}\b", text):
            return APPS[name]
    words = text.split()
    grams = {" ".join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)}
    grams |= {g.replace(" ", "") for g in grams}
    best, score = None, 0.0
    for name in APPS:
        if len(name.replace(" ", "")) < 6:  # short names ("prime") fuzzy-match too many words ("time")
            continue
        for g in grams:
            s = difflib.SequenceMatcher(None, name.replace(" ", ""), g).ratio()
            if s > score:
                best, score = name, s
    return APPS[best] if score >= 0.75 else None


def parse(transcript: str) -> Intent:
    t = normalize(transcript)
    if not t:
        return Intent("none", "Sorry, I didn't catch that.")

    if re.search(r"\b(turn|switch|power) (the )?(tv |television )?off\b|\b(turn|switch|power) off\b|\bshut ?down\b|\bgo to sleep\b", t):
        return Intent("power_off", "Turning off the TV.", ["input keyevent KEYCODE_SLEEP"])
    if re.search(r"\bunmute\b", t):
        return Intent("unmute", "Sound is back.", [f"{VOLUME} --adj unmute"])
    if re.search(r"\bmute\b", t):
        return Intent("mute", "Muted.", [f"{VOLUME} --adj mute"])

    m = re.search(r"\bvolume\b\D*(\d{1,3})\b|\b(\d{1,3})\b\D*\bvolume\b", t)
    if m:
        level = max(0, min(100, int(m.group(1) or m.group(2))))
        return Intent("volume_set", f"Volume {level}.", [f"{VOLUME} --set {level}"])
    if re.search(r"\b(volume up|louder|increase (the )?volume|raise (the )?volume|turn (it |the volume )?up)\b", t):
        return Intent("volume_up", "Louder.", volume_delta=+5)
    if re.search(r"\b(volume down|quieter|lower (the )?volume|decrease (the )?volume|reduce (the )?volume|turn (it |the volume )?down)\b", t):
        return Intent("volume_down", "Quieter.", volume_delta=-5)

    app = find_app(t)
    if app and (re.search(r"\b(open|launch|start|go to|switch to|play|put on|watch)\b", t) or len(t.split()) <= 3):
        package, label = app
        return Intent("open_app", f"Opening {label}.",
                      [f"monkey -p {package} -c android.intent.category.LEANBACK_LAUNCHER 1"])

    if re.search(r"\b(pause|stop|hold on)\b", t):
        return Intent("pause", "Paused.", ["input keyevent KEYCODE_MEDIA_PAUSE"])
    if re.search(r"\b(play|resume|continue|unpause)\b", t):
        return Intent("play", "Playing.", ["input keyevent KEYCODE_MEDIA_PLAY"])
    if re.search(r"\b(go )?home\b|\bhome screen\b", t):
        return Intent("home", "Going home.", ["input keyevent KEYCODE_HOME"])
    if re.search(r"\b(go )?back\b", t):
        return Intent("back", "Going back.", ["input keyevent KEYCODE_BACK"])

    return Intent("unknown", "Sorry, I can't do that yet.")
