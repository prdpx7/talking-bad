package dev.tvvoice.assistant;

import android.content.ComponentName;
import android.content.Context;
import android.media.AudioManager;
import android.media.MediaMetadata;
import android.media.session.MediaController;
import android.media.session.MediaSessionManager;
import android.media.session.PlaybackState;
import android.os.SystemClock;
import android.util.Log;
import android.view.KeyEvent;
import java.util.List;
import org.json.JSONObject;

/**
 * Exact control of what is playing, through the playing app's media session: play, pause, stop, next, previous,
 * seek by or to a time. Reading other apps' sessions needs notification access for MediaListener
 * (tools/tv-assistant.sh enable grants it). Without it, falls back to media keys, which cannot seek exactly.
 */
final class Media {
    private Media() { }

    /** The session to control: a playing one first, then the foreground app's, then any. */
    static MediaController controller(Context c) {
        try {
            MediaSessionManager m = c.getSystemService(MediaSessionManager.class);
            List<MediaController> all = m.getActiveSessions(new ComponentName(c, MediaListener.class));
            StringBuilder seen = new StringBuilder();
            for (MediaController mc : all) {
                PlaybackState s = mc.getPlaybackState();
                seen.append(mc.getPackageName()).append('=').append(s == null ? "none" : s.getState()).append(' ');
            }
            Log.i(Config.TAG, "media sessions: " + seen);
            MediaController fg = null;
            for (MediaController mc : all) {
                PlaybackState s = mc.getPlaybackState();
                if (s != null && s.getState() == PlaybackState.STATE_PLAYING) return mc;
                if (mc.getPackageName().equals(AccessService.foreground)) fg = mc;
            }
            return fg != null ? fg : (all.isEmpty() ? null : all.get(0));
        } catch (SecurityException e) {
            Log.w(Config.TAG, "no notification access: media keys only");
            return null;
        }
    }

    /** Position now, in ms, counting the time since the app last reported it. */
    static long position(PlaybackState s) {
        long pos = s.getPosition();
        if (s.getState() == PlaybackState.STATE_PLAYING && s.getLastPositionUpdateTime() > 0) {
            pos += (long) ((SystemClock.elapsedRealtime() - s.getLastPositionUpdateTime()) * s.getPlaybackSpeed());
        }
        return Math.max(0, pos);
    }

    static long duration(MediaController mc) {
        MediaMetadata md = mc.getMetadata();
        return md == null ? 0 : md.getLong(MediaMetadata.METADATA_KEY_DURATION);
    }

    /** play, pause, stop, next, previous. */
    static boolean transport(Context c, String key) {
        MediaController mc = controller(c);
        if (mc != null) {
            MediaController.TransportControls t = mc.getTransportControls();
            switch (key) {
                case "pause": t.pause(); return true;
                case "play": t.play(); return true;
                case "stop": t.stop(); return true;
                case "next": t.skipToNext(); return true;
                case "previous": t.skipToPrevious(); return true;
                default: break;
            }
        }
        int code;
        switch (key) {
            case "pause": code = KeyEvent.KEYCODE_MEDIA_PAUSE; break;
            case "stop": code = KeyEvent.KEYCODE_MEDIA_STOP; break;
            case "next": code = KeyEvent.KEYCODE_MEDIA_NEXT; break;
            case "previous": code = KeyEvent.KEYCODE_MEDIA_PREVIOUS; break;
            default: code = KeyEvent.KEYCODE_MEDIA_PLAY;
        }
        AudioManager am = c.getSystemService(AudioManager.class);
        am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, code));
        am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_UP, code));
        return true;
    }

    /** {"by_s": signed seconds} or {"to_s": seconds}; "play": true resumes after the jump. */
    static boolean seek(Context c, JSONObject a) {
        MediaController mc = controller(c);
        long wait = SystemClock.uptimeMillis() + 8000;  // just after opening a title, the app's session may not exist yet
        while ((mc == null || mc.getPlaybackState() == null) && SystemClock.uptimeMillis() < wait) {
            SystemClock.sleep(300);
            mc = controller(c);
        }
        if (mc == null || mc.getPlaybackState() == null) {
            Log.i(Config.TAG, "seek: nothing is playing");
            return false;  // no blind key presses: some apps take fast-forward as pause-and-scrub
        }
        PlaybackState s = mc.getPlaybackState();
        if ((s.getActions() & PlaybackState.ACTION_SEEK_TO) == 0) return seekByKeys(c, a);
        long target = a.has("to_s") ? a.optLong("to_s") * 1000 : position(s) + a.optLong("by_s") * 1000;
        long dur = duration(mc);
        if (dur > 0) target = Math.min(target, Math.max(0, dur - 5000));
        target = Math.max(0, target);
        boolean wasPlaying = s.getState() == PlaybackState.STATE_PLAYING;
        MediaController.TransportControls t = mc.getTransportControls();
        for (int attempt = 0; attempt < 4; attempt++) {
            // Netflix ignores a seek while it plays (measured on the TV, 18 Dec): pause, seek, then play again.
            if (wasPlaying || attempt > 0) {
                t.pause();
                SystemClock.sleep(400);
            }
            t.seekTo(target);
            SystemClock.sleep(600);
            if (wasPlaying || a.optBoolean("play")) t.play();
            SystemClock.sleep(1200);
            PlaybackState now = mc.getPlaybackState();
            if (now == null || Math.abs(position(now) - target) < 30_000) break;
            Log.i(Config.TAG, "seek not applied (at " + position(now) / 1000 + "s): again");
        }
        Log.i(Config.TAG, "seek " + mc.getPackageName() + " " + position(s) / 1000 + "s -> " + target / 1000 + "s");
        return true;
    }

    /** No session that can seek: fast forward or rewind keys, about 10 s a press in most TV players. */
    private static boolean seekByKeys(Context c, JSONObject a) {
        long by = a.has("to_s") ? 0 : a.optLong("by_s");
        Log.i(Config.TAG, "seek by media keys (no session that can seek): " + by + "s");
        if (by == 0) return false;
        int code = by > 0 ? KeyEvent.KEYCODE_MEDIA_FAST_FORWARD : KeyEvent.KEYCODE_MEDIA_REWIND;
        AudioManager am = c.getSystemService(AudioManager.class);
        for (int i = 0; i < Math.min(60, Math.max(1, Math.abs(by) / 10)); i++) {
            am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, code));
            am.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_UP, code));
            SystemClock.sleep(60);
        }
        if (a.optBoolean("play")) transport(c, "play");
        return true;
    }

    /** What is playing, for the server's prompt: package, title, state, position and duration in seconds. */
    static JSONObject now(Context c) {
        try {
            MediaController mc = controller(c);
            if (mc == null || mc.getPlaybackState() == null) return null;
            PlaybackState s = mc.getPlaybackState();
            JSONObject o = new JSONObject().put("package", mc.getPackageName());
            MediaMetadata md = mc.getMetadata();
            if (md != null) {
                String title = md.getString(MediaMetadata.METADATA_KEY_TITLE);
                if (title == null) title = md.getString(MediaMetadata.METADATA_KEY_DISPLAY_TITLE);
                if (title != null) o.put("title", title);
            }
            o.put("state", s.getState() == PlaybackState.STATE_PLAYING ? "playing"
                    : s.getState() == PlaybackState.STATE_PAUSED ? "paused" : "other");
            o.put("position_s", position(s) / 1000);
            long dur = duration(mc);
            if (dur > 0) o.put("duration_s", dur / 1000);
            return o;
        } catch (Exception e) {
            return null;
        }
    }
}
