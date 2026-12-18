package dev.tvvoice.assistant;

import android.content.Context;
import android.provider.Settings;
import android.util.Log;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * Picture and power. On Sony TVs: the TV's own IP Control API on 127.0.0.1, which needs "IP control" with a
 * pre-shared key turned on in the TV settings and the key given to the app (tools/tv-assistant.sh psk KEY).
 * Fallback for brightness: Android's screen brightness setting (needs "modify system settings" for the app).
 */
final class Picture {
    private Picture() { }

    private static JSONObject call(Context c, String service, String method, JSONArray params) throws Exception {
        String psk = Config.psk(c);
        if (psk.isEmpty()) throw new IllegalStateException("no IP control key");
        HttpURLConnection h = (HttpURLConnection) new URL("http://127.0.0.1/sony/" + service).openConnection();
        h.setConnectTimeout(1500);
        h.setReadTimeout(3000);
        h.setDoOutput(true);
        h.setRequestProperty("Content-Type", "application/json");
        h.setRequestProperty("X-Auth-PSK", psk);
        JSONObject body = new JSONObject().put("method", method).put("id", 1).put("version", "1.0").put("params", params);
        try (OutputStream o = h.getOutputStream()) {
            o.write(body.toString().getBytes(StandardCharsets.UTF_8));
        }
        try (InputStream in = h.getResponseCode() < 400 ? h.getInputStream() : h.getErrorStream()) {
            java.io.ByteArrayOutputStream buf = new java.io.ByteArrayOutputStream();  // readAllBytes() needs Android 13
            byte[] chunk = new byte[4096];
            for (int n; (n = in.read(chunk)) > 0; ) buf.write(chunk, 0, n);
            JSONObject r = new JSONObject(new String(buf.toByteArray(), StandardCharsets.UTF_8));
            if (r.has("error")) throw new IllegalStateException(method + ": " + r.get("error"));
            return r;
        }
    }

    /** {"brightness": {"delta": n} or {"set": 0-100}} or {"mode": "cinema"}. */
    static boolean run(Context c, JSONObject a) {
        try {
            if (a.has("brightness")) return brightness(c, a.getJSONObject("brightness"));
            if (a.has("mode")) {
                call(c, "video", "setPictureQualitySettings", new JSONArray().put(new JSONObject().put("settings",
                        new JSONArray().put(new JSONObject().put("target", "pictureMode").put("value", a.getString("mode"))))));
                return true;
            }
        } catch (Exception e) {
            Log.w(Config.TAG, "picture: " + e);
        }
        return false;
    }

    private static boolean brightness(Context c, JSONObject b) throws Exception {
        try {  // Sony: read the range and value, then set
            JSONObject r = call(c, "video", "getPictureQualitySettings",
                    new JSONArray().put(new JSONObject().put("target", "brightness")));
            JSONObject s = r.getJSONArray("result").getJSONArray(0).getJSONObject(0);
            int cur = Integer.parseInt(s.getString("currentValue"));
            JSONObject cand = s.getJSONArray("candidate").getJSONObject(0);
            int min = cand.optInt("min", 0), max = cand.optInt("max", 50);
            int target = b.has("set") ? min + Math.round(b.getInt("set") * (max - min) / 100f)
                    : cur + Math.round(b.getInt("delta") * (max - min) / 100f);
            target = Math.max(min, Math.min(max, target));
            call(c, "video", "setPictureQualitySettings", new JSONArray().put(new JSONObject().put("settings",
                    new JSONArray().put(new JSONObject().put("target", "brightness").put("value", String.valueOf(target))))));
            Log.i(Config.TAG, "brightness " + cur + " -> " + target + " (" + min + "-" + max + ")");
            return true;
        } catch (Exception e) {
            Log.w(Config.TAG, "IP control brightness: " + e + "; trying the system setting");
        }
        if (!Settings.System.canWrite(c)) return false;
        int cur = Settings.System.getInt(c.getContentResolver(), Settings.System.SCREEN_BRIGHTNESS, 128);
        int target = b.has("set") ? Math.round(b.getInt("set") * 255 / 100f) : cur + Math.round(b.getInt("delta") * 255 / 100f);
        Settings.System.putInt(c.getContentResolver(), Settings.System.SCREEN_BRIGHTNESS, Math.max(1, Math.min(255, target)));
        return true;
    }

    /** {"off": true}: standby. */
    static boolean power(Context c, JSONObject a) {
        try {
            call(c, "system", "setPowerStatus", new JSONArray().put(new JSONObject().put("status", !a.optBoolean("off", true))));
            return true;
        } catch (Exception e) {
            Log.w(Config.TAG, "power: " + e);
            return false;
        }
    }
}
