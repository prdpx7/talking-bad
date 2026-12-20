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
            JSONObject media = Media.now(c);
            if (media != null) s.put("media", media);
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
            } catch (Throwable e) {  // an Error too (e.g. a method this Android version lacks): never crash the assistant
                Log.w(Config.TAG, "action failed " + a, e);
                ok = false;
            }
            Log.i(Config.TAG, "action " + a + " ok=" + ok + " " + (SystemClock.uptimeMillis() - t) + "ms");
            if (!ok) failed++;
        }
        return failed;
    }

    private static boolean one(Context c, JSONObject a) throws Exception {
        AccessService acc = AccessService.instance;
        switch (a.optString("type")) {
            case "open_app": return open(c, a.getString("package"));
            case "play_title": {  // the app takes the title: Starfish plays it, Jellyfin shows its search results
                String pkg = a.getString("package"), act = a.getString("action");
                if (!act.equals(pkg + ".action.PLAY") && !act.equals(Intent.ACTION_SEARCH)) return false;  // no other intent
                Intent i = new Intent(act).setPackage(pkg)
                        .putExtra(android.app.SearchManager.QUERY, a.getString("query"))
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                try { c.startActivity(i); } catch (ActivityNotFoundException e) { return open(c, pkg); }
                AccessService.foreground = pkg;
                return true;
            }
            case "open_url": {
                if (!a.optString("package").isEmpty()) step("Opening in " + label(c, a.getString("package")) + "…");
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
            case "find_title": return findTitle(c, a, acc);
            case "media": return Media.transport(c, a.optString("key", "play"));
            case "seek": return Media.seek(c, a);
            case "picture": return Picture.run(c, a);
            case "power": return Picture.power(c, a);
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
            default:
                Log.i(Config.TAG, "action not supported here: " + a);
                return false;
        }
    }

    /** What the voice pill shows while a slow action runs, step by step (set by the voice session, else null). */
    static volatile java.util.function.Consumer<String> progress;

    static void step(String s) {
        java.util.function.Consumer<String> p = progress;
        if (p != null) p.accept(s);
    }

    /** An app's name as the TV shows it, for the pill. */
    private static String label(Context c, String pkg) {
        try {
            PackageManager pm = c.getPackageManager();
            return String.valueOf(pm.getApplicationLabel(pm.getApplicationInfo(pkg, 0)));
        } catch (Exception e) {
            return pkg;
        }
    }

    /** {"type": "find_title", "query": title, "search": text to search, "prefer": [service names], "fallback": [actions]}: Google TV's own
     *  search finds the title and the services that have it; the best included one opens (never rent or buy).
     *  Without a title page or an included service, runs the fallback actions instead (e.g. a YouTube search). */
    private static boolean findTitle(Context c, JSONObject a, AccessService acc) throws Exception {
        java.util.List<String> prefer = new java.util.ArrayList<>();
        JSONArray p = a.optJSONArray("prefer");
        for (int i = 0; p != null && i < p.length(); i++) prefer.add(p.getString(i));
        String app = null;
        if (acc != null) {
            step("Finding “" + a.getString("query") + "”…");
            c.startActivity(new Intent("android.search.action.GLOBAL_SEARCH")
                    .putExtra(android.app.SearchManager.QUERY, a.optString("search", a.getString("query")))
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));  // "Dude movie", not "Dude": a bare title that reads
                                                                // like chat makes Google's assistant answer aloud
            app = acc.openTitle(prefer, 9000);
        }
        Log.i(Config.TAG, "find_title " + a.optString("query") + " -> " + app);
        if (app == null) {
            JSONArray fb = a.optJSONArray("fallback");
            boolean link = fb != null && fb.length() > 0 && "open_url".equals(fb.getJSONObject(0).optString("type"));
            if (!link) step("Not on your apps. Searching YouTube…");  // a title link names its own app
            return fb != null && fb.length() > 0 && run(c, fb) == 0;
        }
        String pkg = packageOf(c, app);
        if (!pkg.isEmpty()) {
            AccessService.foreground = pkg;
            new Thread(() -> AccessService.instance.passProfilePicker(pkg, 8000)).start();  // "Who's watching?"
        }
        return true;
    }

    /** The package of an installed app by its label, as Google TV names the service ("Prime Video", "Netflix"). */
    private static String packageOf(Context c, String label) {
        try {
            JSONArray apps = apps(c);
            for (int i = 0; i < apps.length(); i++) {
                String l = apps.getJSONObject(i).getString("label");
                if (l.equalsIgnoreCase(label) || l.toLowerCase().contains(label.toLowerCase())
                        || label.toLowerCase().contains(l.toLowerCase())) return apps.getJSONObject(i).getString("package");
            }
        } catch (Exception ignored) { }
        return "";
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
