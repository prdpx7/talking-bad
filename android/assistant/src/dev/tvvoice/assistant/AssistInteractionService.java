package dev.tvvoice.assistant;

import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.service.voice.VoiceInteractionService;
import android.util.Log;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import org.json.JSONObject;

/**
 * The TV's assistant. Besides the remote's mic button (handled by AssistSession), it listens
 * hands-free: it streams the TV's built-in mic to the server (POST /listen), which spots a wake
 * phrase and runs the command. Results come back through GET /events (long poll) and are shown
 * and played by a session.
 */
public class AssistInteractionService extends VoiceInteractionService {
    /** True while a session records the remote mic or plays a reply: the built-in mic stream pauses. */
    static volatile boolean busy;

    private volatile boolean running;

    @Override public void onReady() {
        super.onReady();
        running = true;
        new Thread(this::streamMic, "mic-stream").start();
        new Thread(this::pollEvents, "events").start();
        Log.i(Config.TAG, "hands-free listening started");
    }

    @Override public void onShutdown() {
        running = false;
        super.onShutdown();
    }

    private void streamMic() {
        while (running) {
            String server = Config.server(this);
            if (server.isEmpty() || busy || !Config.handsFree(this)) { sleep(1000); continue; }
            AudioRecord rec = null;
            HttpURLConnection conn = null;
            try {
                conn = (HttpURLConnection) new URL(server + "/listen").openConnection();
                conn.setDoOutput(true);
                conn.setRequestMethod("POST");
                conn.setChunkedStreamingMode(3200);
                conn.setConnectTimeout(3000);
                conn.setRequestProperty("Content-Type", "audio/L16; rate=16000; channels=1");
                rec = new AudioRecord(MediaRecorder.AudioSource.MIC, Config.RATE, AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT, Config.RATE * 2);
                rec.startRecording();
                byte[] buf = new byte[3200];  // 100 ms
                long until = System.currentTimeMillis() + 10 * 60_000;  // reconnect every 10 min
                long zeroSince = 0, started = System.currentTimeMillis(), bytes = 0;
                try (OutputStream out = conn.getOutputStream()) {
                    while (running && !busy && Config.handsFree(this) && System.currentTimeMillis() < until) {
                        int r = rec.read(buf, 0, buf.length);
                        if (r <= 0) throw new IllegalStateException("mic read " + r);
                        bytes += r;
                        // A dead recording returns zeros, sometimes faster than real time: restart it.
                        boolean zero = true;
                        for (int i = 0; i < r && zero; i++) if (buf[i] != 0) zero = false;
                        long now = System.currentTimeMillis();
                        if (!zero) zeroSince = 0;
                        else if (zeroSince == 0) zeroSince = now;
                        else if (now - zeroSince > 2000) throw new IllegalStateException("mic gives only zeros");
                        long aheadMs = bytes * 1000 / (Config.RATE * 2) - (now - started);
                        if (aheadMs > 500) throw new IllegalStateException("mic runs faster than real time");
                        if (!zero) out.write(buf, 0, r);
                    }
                }
                conn.getResponseCode();
            } catch (Throwable t) {
                Log.w(Config.TAG, "mic stream: " + t);
                sleep(3000);
            } finally {
                if (rec != null) { try { rec.stop(); } catch (Exception ignored) { } rec.release(); }
                if (conn != null) conn.disconnect();
            }
        }
    }

    private void pollEvents() {
        while (running) {
            String server = Config.server(this);
            if (server.isEmpty()) { sleep(2000); continue; }
            try {
                HttpURLConnection c = (HttpURLConnection) new URL(server + "/events").openConnection();
                c.setConnectTimeout(3000);
                c.setReadTimeout(35000);
                int code = c.getResponseCode();
                if (code == 200) {
                    JSONObject ev = new JSONObject(new String(readAll(c.getInputStream()), "UTF-8"));
                    Bundle b = new Bundle();
                    b.putString("event", ev.getString("type"));
                    b.putString("persona", ev.optString("persona"));
                    b.putString("heard", ev.optString("heard"));
                    b.putString("say", ev.optString("say"));
                    b.putString("audio", ev.optString("audio"));
                    Log.i(Config.TAG, "event " + ev);
                    showSession(b, 0);
                } else if (code != 204) {
                    sleep(2000);
                }
                c.disconnect();
            } catch (Throwable t) {
                Log.w(Config.TAG, "events: " + t);
                sleep(3000);
            }
        }
    }

    static byte[] readAll(InputStream in) throws Exception {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        byte[] b = new byte[8192];
        int r;
        while ((r = in.read(b)) > 0) o.write(b, 0, r);
        in.close();
        return o.toByteArray();
    }

    private static void sleep(long ms) {
        try { Thread.sleep(ms); } catch (InterruptedException ignored) { }
    }
}
