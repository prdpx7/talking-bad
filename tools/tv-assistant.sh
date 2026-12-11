#!/bin/sh
# Manage the TV assistant app over adb.
#
# Usage: tools/tv-assistant.sh COMMAND
#   install       build and install the app, grant microphone access
#   server URL    set the voice server, for example http://SERVER_IP:8765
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
    adb install -r android/assistant/build/assistant.apk
    adb shell pm grant $PKG android.permission.RECORD_AUDIO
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
    # assistant. That stalls the remote-mic recording, so disable it (undone by restore). Disabling it
    # clears the assistant settings, so do it before setting ours. Keep the app's hands-free mode off.
    katniss_mic ignore
    adb shell pm disable-user --user 0 $KATNISS </dev/null
    put voice_interaction_service $PKG/.AssistInteractionService
    put assistant $PKG/.AssistInteractionService
    put voice_recognition_service $PKG/.StubRecognitionService
    echo "enabled: the mic button now opens $PKG"
    ;;
restore)
    adb shell pm enable $KATNISS </dev/null
    if [ -f "$SAVED" ]; then
        while IFS='=' read -r k v; do put "$k" "$v"; done <"$SAVED"
    else
        put voice_interaction_service $DEFAULT_ASSIST
        put assistant $DEFAULT_ASSIST
        put voice_recognition_service $DEFAULT_RECOGNIZER
    fi
    katniss_mic allow
    echo "restored the previous assistant"
    ;;
status)
    for k in $KEYS; do echo "$k=$(get "$k")"; done
    ;;
*)
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
