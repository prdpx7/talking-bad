package dev.tvvoice.assistant;

import android.content.Context;

final class Config {
    static final String TAG = "TvVoice";
    static final int RATE = 16000;
    /** Google's own TV assistant (voice search). The mic button can be handed to it (see AssistSession). */
    static final String GOOGLE = "com.google.android.katniss";

    /** Server base URL such as http://SERVER_IP:8765, or "" if not set yet. */
    static String server(Context c) {
        return c.getSharedPreferences("cfg", 0).getString("server", "");
    }

    static void setServer(Context c, String s) {
        c.getSharedPreferences("cfg", 0).edit().putString("server", s).apply();
    }

    /** Pre-shared key of the TV's IP Control API (Sony), or "" if not set: picture and power need it. */
    static String psk(Context c) {
        return c.getSharedPreferences("cfg", 0).getString("psk", "");
    }

    static void setPsk(Context c, String s) {
        c.getSharedPreferences("cfg", 0).edit().putString("psk", s).apply();
    }

    /** true: the mic button opens Google's assistant; false: this app (the default). */
    static boolean useGoogle(Context c) {
        return c.getSharedPreferences("cfg", 0).getBoolean("google", false);
    }

    static void setUseGoogle(Context c, boolean on) {
        c.getSharedPreferences("cfg", 0).edit().putBoolean("google", on).apply();
    }
}
