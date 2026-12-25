#!/bin/sh
# Manage the TV assistant app over adb.
#
# Usage: tools/tv-assistant.sh COMMAND
#   install       build and install the app, grant microphone access
#   server URL    set the voice server, for example http://SERVER_IP:8765
#   psk KEY       give the app the TV's IP control key (Sony: Settings > Network > IP control >
#                 Authentication "Normal and Pre-Shared Key"): brightness, picture mode, power off
#   enable        make the app the TV's default assistant (saves the current one first)
#   restore       put back the assistant that was there before `enable`
#   status        show the current assistant settings
#
# Needs adb connected to the TV: `adb connect TV_IP:5555`. If several devices are
# connected, set ANDROID_SERIAL=TV_IP:5555.
set -e
cd "$(dirname "$0")/.."
PKG=dev.tvvoice.assistant
SAVED=data/tv/original-assistant-settings.txt
KEYS="assistant voice_interaction_service voice_recognition_service"
# Google TV defaults, used by `restore` when nothing was saved.
KATNISS=com.google.android.katniss
DEFAULT_ASSIST=$KATNISS/.search.serviceapi.KatnissVoiceInteractionService
DEFAULT_RECOGNIZER=$KATNISS/com.google.android.apps.tvsearch.voice.recognition.KatnissRecognitionService

get() { adb shell settings get secure "$1" </dev/null | tr -d '\r'; }
put() { adb shell settings put secure "$1" "$2" </dev/null; }
katniss_mic() {
    adb shell cmd appops set $KATNISS RECORD_AUDIO "$1" </dev/null
    adb shell cmd appops set $KATNISS RECORD_AUDIO_HOTWORD "$1" </dev/null
    adb shell am force-stop $KATNISS </dev/null
}

case "$1" in
install)
    android/build.sh assistant
    was=$(get voice_interaction_service)
    adb install -r android/assistant/build/assistant.apk
    adb shell pm grant $PKG android.permission.RECORD_AUDIO
    # Updating the app makes Android clear the assistant settings: put ours back if it was set.
    if echo "$was" | grep -q "^$PKG/"; then
        put voice_interaction_service "$was"
        put assistant "$was"
        adb shell cmd role add-role-holder android.app.role.ASSISTANT $PKG 0 </dev/null
    fi
    ;;
psk)
    [ -n "$2" ] || { echo "usage: $0 psk KEY" >&2; exit 1; }
    adb shell am start -n $PKG/.ConfigActivity --es psk "$2" >/dev/null
    echo "IP control key set"
    ;;
server)
    [ -n "$2" ] || { echo "usage: $0 server http://HOST:8765" >&2; exit 1; }
    adb shell am start -n $PKG/.ConfigActivity --es server "$2" >/dev/null
    echo "server set to $2"
    ;;
enable)
    if ! get assistant | grep -q "^$PKG/"; then
        mkdir -p "$(dirname "$SAVED")"
        for k in $KEYS; do echo "$k=$(get "$k")"; done >"$SAVED"
        echo "saved current settings to $SAVED"
    fi
    # Google's assistant keeps an "Ok Google" listener on the built-in mic even when it is not the
    # assistant; that stalls the remote-mic recording. Block only its hotword: the app stays on, so the
    # The Talking Bad settings screen can hand the mic button to Google (undone by restore).
    adb shell pm enable $KATNISS </dev/null
    adb shell cmd appops set $KATNISS RECORD_AUDIO allow </dev/null
    adb shell cmd appops set $KATNISS RECORD_AUDIO_HOTWORD ignore </dev/null
    adb shell am force-stop $KATNISS </dev/null
    put voice_interaction_service $PKG/.AssistInteractionService
    put assistant $PKG/.AssistInteractionService
    # Android 12 re-applies the assistant from the ASSISTANT role at boot: without the role the settings
    # above are wiped on every restart.
    adb shell cmd role add-role-holder android.app.role.ASSISTANT $PKG 0 </dev/null
    put voice_recognition_service $PKG/.StubRecognitionService
    # Accessibility service for back, focus moves, select and typing (keeps any services already on).
    ACC=$PKG/.AccessService
    cur=$(get enabled_accessibility_services)
    case "$cur" in *"$ACC"*) ;; ""|null) put enabled_accessibility_services "$ACC" ;; *) put enabled_accessibility_services "$cur:$ACC" ;; esac
    put accessibility_enabled 1
    # Media sessions (exact seek, next episode, what is playing) and the brightness fallback.
    adb shell cmd notification allow_listener $PKG/$PKG.MediaListener </dev/null
    adb shell cmd appops set $PKG WRITE_SETTINGS allow </dev/null
    echo "enabled: the mic button now opens $PKG"
    ;;
restore)
    adb shell pm enable $KATNISS </dev/null
    adb shell cmd role remove-role-holder android.app.role.ASSISTANT $PKG 0 </dev/null
    adb shell cmd role add-role-holder android.app.role.ASSISTANT $KATNISS 0 </dev/null
    if [ -f "$SAVED" ]; then
        while IFS='=' read -r k v; do put "$k" "$v"; done <"$SAVED"
    else
        put voice_interaction_service $DEFAULT_ASSIST
        put assistant $DEFAULT_ASSIST
        put voice_recognition_service $DEFAULT_RECOGNIZER
    fi
    cur=$(get enabled_accessibility_services | tr ':' '\n' | grep -v "^$PKG/" | paste -sd: -)
    put enabled_accessibility_services "${cur:-null}"
    adb shell cmd notification disallow_listener $PKG/$PKG.MediaListener </dev/null || true
    katniss_mic allow
    echo "restored the previous assistant"
    ;;
status)
    for k in $KEYS; do echo "$k=$(get "$k")"; done
    ;;
*)
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
