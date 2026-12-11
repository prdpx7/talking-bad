package dev.tvvoice.assistant;

import android.content.Context;

final class Config {
    static final String TAG = "TvVoice";
    static final int RATE = 16000;

    /** Server base URL such as http://SERVER_IP:8765, or "" if not set yet. */
    static String server(Context c) {
        return c.getSharedPreferences("cfg", 0).getString("server", "");
    }

    /** Hands-free listening on the TV's built-in mic. Off by default: it competes with the remote mic. */
    static boolean handsFree(Context c) {
        return c.getSharedPreferences("cfg", 0).getBoolean("handsfree", false);
    }

    static void setHandsFree(Context c, boolean on) {
        c.getSharedPreferences("cfg", 0).edit().putBoolean("handsfree", on).apply();
    }

    static void setServer(Context c, String s) {
        c.getSharedPreferences("cfg", 0).edit().putString("server", s).apply();
    }
}
