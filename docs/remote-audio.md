# How the remote mic reaches an app on Google TV

Found on a Sony Bravia (Google TV, Android 12, remote "SONY TV VRC 001") with
`android/remote-audio-probe` and a decompiled copy of the TV's remote service
(`com.google.android.tv.remote.service`, version 6.9).

## The button

- Pressing the mic button creates no input event (`getevent` shows nothing). The remote
  sends it over Bluetooth LE to Google's remote service.
- The remote service launches the default assistant with `SearchManager.launchAssist`
  (`KEYCODE_ASSIST`, 219, in the extras).
- It reads the assistant package from the secure setting `assistant` and watches it for
  changes. Setting our app there is enough to receive the button.

## The audio

The remote service has two modes:

| Mode | When | How audio arrives |
|---|---|---|
| HTT / PTT | Only if the assistant package is exactly `com.google.android.katniss` | A pipe in the session args: `SHOW_SESSION_ARGS` -> `AUDIO_STREAM_KEY`. The pipe is behind a Binder (`com.google.android.tv.remote.service.IndirectParcelFileDescriptor`, transaction 1) that checks the caller's UID. |
| LEGACY | Any other assistant | The service registers an `AudioPolicy` that matches recordings with capture preset `VOICE_RECOGNITION` (6). When an app records with that source after a button press, the service starts the remote mic and injects its audio (48 kHz) into the recording. The routed device is `REMOTE_SUBMIX` (type 25). |

Our app uses LEGACY mode: start `AudioRecord(VOICE_RECOGNITION, 16000, mono, 16-bit)` when
the session starts. Android resamples to 16 kHz.

Notes:
- Google's remote service (`com.google.android.tv.remote.service`, class `AudioBridgeX`)
  registers its audio policy (a mix for capture preset `VOICE_RECOGNITION`) only when it sees a
  new `VOICE_RECOGNITION` recording while a remote is active. The recording that triggers it has
  already been routed, to the built-in mic. The policy stays registered for a while after a
  stream, so later presses worked and the first did not ("press 3-4 times"). The app now checks
  `getRoutedDevice()` after `startRecording()` and restarts until the type is
  `TYPE_REMOTE_SUBMIX`.
- Google's assistant app keeps a hotword recording on the built-in mic even when it is not the
  assistant. While it runs, the built-in mic is busy and our first recording can stall for
  seconds. Blocking its record app-ops was not enough; disabling the package was.
- Audio is buffered from the button press, so the first words are not lost.
- A `MIC` source recording reads the TV's built-in mic instead. On this TV the level is very
  low: speech peaks at 100-800 of 32767 (about -55 to -70 dBFS), roughly 40 dB below normal.
  The speech is still clear: after +40 dB gain Whisper transcribes it from about 2-3 m.
  Sources MIC (1), CAMCORDER (5) and UNPROCESSED (9) give the same level, so there is no
  hardware AGC to turn on; apply gain in software. VOICE_COMMUNICATION (7) and
  VOICE_PERFORMANCE (10) fail to open. The TV also lists an `ECHO_REFERENCE` input, which
  may allow echo cancellation of the TV's own sound.
- Test another source with the probe:
  `adb shell am start -n dev.tvvoice.probe/.MicTestActivity --ei source 9 --ei secs 8 --es name src9`

## Probe app

`android/remote-audio-probe` logs the session args, tries both modes and saves WAV files to
`/sdcard/Android/data/dev.tvvoice.probe/files/`. Use it to check another TV model:

```sh
android/build.sh remote-audio-probe
adb install -r android/remote-audio-probe/build/remote-audio-probe.apk
adb shell pm grant dev.tvvoice.probe android.permission.RECORD_AUDIO
adb shell settings put secure assistant dev.tvvoice.probe/.ProbeInteractionService
adb shell settings put secure voice_interaction_service dev.tvvoice.probe/.ProbeInteractionService
adb logcat -s TvVoiceProbe     # then press the mic button and speak
```

Restore the assistant afterwards with `tools/tv-assistant.sh restore`.
