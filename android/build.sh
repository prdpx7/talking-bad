#!/bin/sh
# Build one of the apps without Gradle, using only the Android SDK command-line tools.
# Usage: android/build.sh assistant|remote-audio-probe
# Output: android/<app>/build/<app>.apk, signed with the debug key (~/.android/debug.keystore).
# Needs: JDK 17+, Android SDK with build-tools and a platform (ANDROID_HOME, default ~/Android/Sdk).
set -e
APP=${1:?usage: build.sh assistant|remote-audio-probe}
cd "$(dirname "$0")/$APP"
SDK=${ANDROID_HOME:-$HOME/Android/Sdk}
BT=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)
JAR=$(ls -d "$SDK"/platforms/android-* | sort -V | tail -1)/android.jar
rm -rf build && mkdir -p build/classes build/gen build/dex
# Local branding (not tracked): files under data/branding/<app>/res replace the same files in res,
# e.g. res/values/name.xml (app name), res/drawable-xhdpi/icon.png (192x192), banner.png (320x180).
RES=res
BRAND=../../data/branding/$APP/res
if [ -d "$BRAND" ]; then
    cp -r res build/res && cp -r "$BRAND"/. build/res/ && RES=build/res
    echo "branding from data/branding/$APP"
fi
"$BT/aapt2" compile --dir "$RES" -o build/res.zip
"$BT/aapt2" link -I "$JAR" --manifest AndroidManifest.xml --java build/gen -o build/unsigned.apk build/res.zip
javac --release 11 -nowarn -Xlint:-options -classpath "$JAR" -d build/classes $(find src build/gen -name '*.java') \
    > build/javac.log 2>&1 || { grep -v -E '^Note: |^warning: \[options\]|^1 warning$' build/javac.log; exit 1; }
"$BT/d8" --min-api 31 --lib "$JAR" --output build/dex $(find build/classes -name '*.class')
cp build/unsigned.apk build/tmp.apk && (cd build/dex && zip -q ../tmp.apk classes.dex)
"$BT/zipalign" -f 4 build/tmp.apk build/aligned.apk
KS=$HOME/.android/debug.keystore
[ -f "$KS" ] || keytool -genkeypair -keystore "$KS" -storepass android -keypass android -alias androiddebugkey \
    -keyalg RSA -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android --out "build/$APP.apk" build/aligned.apk 2>&1 \
    | grep -v -E '^WARNING: ' || true
echo "built android/$APP/build/$APP.apk"
