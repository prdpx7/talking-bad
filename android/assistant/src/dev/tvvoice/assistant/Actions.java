package dev.tvvoice.assistant;

import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.media.AudioManager;
import android.net.Uri;
import android.os.SystemClock;
import android.util.Log;
import android.view.KeyEvent;
import java.net.URLEncoder;
import java.util.List;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * Runs the server's actions (docs/specs/app-actions.md) and reports the TV state the server needs.
 * Unknown action types are logged and skipped, so the server can add types first.
 */
final class Actions {
    private Actions() { }

    /** URL-encoded JSON for the X-TV-State header: installed TV apps, foreground app, volume (0-100). */
    static String state(Context c) {
        try {
            JSONObject s = new JSONObject();
            s.put("apps", apps(c));
            s.put("foreground", AccessService.foreground);
            AudioManager am = c.getSystemService(AudioManager.class);
            int max = Math.max(1, am.getStreamMaxVolume(AudioManager.STREAM_MUSIC));
            s.put("volume", Math.round(am.getStreamVolume(AudioManager.STREAM_MUSIC) * 100f / max));
            s.put("volume_max", 100);
            return URLEncoder.encode(s.toString(), "UTF-8").replace("+", "%20");
        } catch (Exception e) {
            return "";
        }
    }

    private static volatile JSONArray appsCache;
    private static volatile long appsAt;

    /** Launcher apps (TV launcher first), cached for a minute: listing them costs ~50 ms on the TV. */
    private static JSONArray apps(Context c) throws Exception {
        if (appsCache != null && SystemClock.uptimeMillis() - appsAt < 60_000) return appsCache;
        PackageManager pm = c.getPackageManager();
        JSONArray out = new JSONArray();
        java.util.Set<String> seen = new java.util.HashSet<>();
        for (String cat : new String[]{Intent.CATEGORY_LEANBACK_LAUNCHER, Intent.CATEGORY_LAUNCHER}) {
            List<ResolveInfo> l = pm.queryIntentActivities(new Intent(Intent.ACTION_MAIN).addCategory(cat), 0);
            for (ResolveInfo r : l) {
                String pkg = r.activityInfo.packageName;
                if (!seen.add(pkg)) continue;
                out.put(new JSONObject().put("package", pkg).put("label", String.valueOf(r.loadLabel(pm))));
            }
        }
        appsCache = out;
        appsAt = SystemClock.uptimeMillis();
        return out;
    }

    /** Runs the actions in order; returns how many failed. */
    static int run(Context c, JSONArray actions) {
        int failed = 0;
        for (int i = 0; actions != null && i < actions.length(); i++) {
            JSONObject a = actions.optJSONObject(i);
            if (a == null) continue;
            long t = SystemClock.uptimeMillis();
            boolean ok;
            try {
                ok = one(c, a);
            } catch (Exception e) {
                Log.w(Config.TAG, "action failed " + a, e);
                ok = false;
            }
            Log.i(Config.TAG, "action " + a + " ok=" + ok + " " + (SystemClock.uptimeMillis() - t) + "ms");
            if (!ok && !a.optString("type").matches("power|picture")) failed++;  // those are said by the server
        }
        return failed;
    }

    private static boolean one(Context c, JSONObject a) throws Exception {
        AccessService acc = AccessService.instance;
        switch (a.optString("type")) {
            case "open_app": return open(c, a.getString("package"));
            case "open_url": {
                Intent i = new Intent(Intent.ACTION_VIEW, Uri.parse(a.getString("url"))).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                if (!a.optString("package").isEmpty()) i.setPackage(a.getString("package"));
                try { c.startActivity(i); } catch (ActivityNotFoundException e) { return open(c, a.optString("package")); }
                AccessService.foreground = a.optString("package", AccessService.foreground);
                final String pkg = a.optString("package");
                if (!pkg.isEmpty() && AccessService.instance != null) {  // title links may land on "Who's watching?"
                    new Thread(() -> AccessService.instance.passProfilePicker(pkg, 8000)).start();
                }
                return true;
            }
            case "volume": {
                AudioManager am = c.getSystemService(AudioManager.class);
                int max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
                int cur = am.getStreamVolume(AudioManager.STREAM_MUSIC);
                int target = a.has("set") ? Math.round(a.getInt("set") * max / 100f)
                        : cur + (int) Math.signum(a.optInt("delta")) * Math.max(1, Math.round(Math.abs(a.optInt("delta")) * max / 100f));
                am.setStreamVolume(AudioManager.STREAM_MUSIC, Math.max(0, Math.min(max, target)), AudioManager.FLAG_SHOW_UI);
                return true;
            }
            case "mute": {
                AudioManager am = c.getSystemService(AudioManager.class);
                am.adjustStreamVolume(AudioManager.STREAM_MUSIC,
                        a.optBoolean("on", true) ? AudioManager.ADJUST_MUTE : AudioManager.ADJUST_UNMUTE, AudioManager.FLAG_SHOW_UI);
                return true;
            }
            case "media": {
                int code = "pause".equals(a.optString("key")) ? KeyEvent.KEYCODE_MEDIA_PAUSE : KeyEvent.KEYCODE_MEDIA_PLAY;
                AudioManager am = c.getSystemService(AudioManager.class);
                am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, code));
                am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_UP, code));
                return true;
            }
            case "key": {
                String k = a.optString("key");
                if (k.equals("home") && acc == null) {
                    c.startActivity(new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
                    return true;
                }
                if (acc == null) return noAccess(a);
                boolean ok = true;
                for (int n = 0; n < Math.max(1, a.optInt("repeat", 1)); n++) {
                    ok &= k.equals("back") ? acc.back() : k.equals("home") ? acc.home() : k.equals("select") ? acc.select() : acc.move(k);
                    if (n > 0 || k.equals("back")) SystemClock.sleep(120);
                }
                return ok;
            }
            case "click_text": return acc == null ? noAccess(a) : acc.clickText(a.getString("text"), a.optString("package"), 5000);
            case "type_text": return acc == null ? noAccess(a) : acc.typeText(a.getString("text"), a.optString("package"), 6000);
            default:  // power, picture: not possible from an app yet (needs Sony IP Control)
                Log.i(Config.TAG, "action not supported here: " + a);
                return false;
        }
    }

    private static boolean noAccess(JSONObject a) {
        Log.w(Config.TAG, "accessibility service off, skipped " + a);
        return false;
    }

    private static boolean open(Context c, String pkg) {
        if (pkg == null || pkg.isEmpty()) return false;
        PackageManager pm = c.getPackageManager();
        Intent i = pm.getLeanbackLaunchIntentForPackage(pkg);
        if (i == null) i = pm.getLaunchIntentForPackage(pkg);
        if (i == null) return false;
        c.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED));
        AccessService.foreground = pkg;
        return true;
    }
}
