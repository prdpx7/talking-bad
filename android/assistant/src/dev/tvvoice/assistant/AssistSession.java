package dev.tvvoice.assistant;

import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioDeviceInfo;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.AudioTrack;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.service.voice.VoiceInteractionSession;
import android.util.Base64;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.InputStreamReader;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * One voice turn: record the remote mic until the user stops talking, streaming it to the server
 * (POST /v2/voice with the TV state) while recording; then run the returned actions and play the voice.
 */
public class AssistSession extends VoiceInteractionSession {
    private static final int FRAME = 320;            // 20 ms at 16 kHz
    private static final int SPEECH_RMS = 350;       // frame RMS that counts as speech
    private static final int END_SILENCE_MS = 700;   // quiet after speech that ends the turn
    private static final int NO_SPEECH_MS = 5000;    // give up if nobody speaks
    private static final int MAX_MS = 8000;          // commands are short; a long take is noise

    private final Handler main = new Handler(Looper.getMainLooper());
    private TextView status;
    private volatile boolean active;
    private volatile Thread turnThread;      // the current turn; older turns stop when they see they are stale
    private volatile AudioRecord recording;  // stopped on a new press so a blocked read returns

    public AssistSession(Context c) { super(c); }

    @Override public void onCreate() {
        super.onCreate();
        Window w = getWindow().getWindow();
        w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        w.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
        w.setGravity(Gravity.BOTTOM);
        w.clearFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
    }

    @Override public View onCreateContentView() {
        FrameLayout root = new FrameLayout(getContext());
        status = new TextView(getContext());
        status.setTextColor(Color.WHITE);
        status.setTextSize(22);
        status.setPadding(48, 28, 48, 28);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(0xE0181818);
        bg.setCornerRadius(36);
        status.setBackground(bg);
        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        lp.bottomMargin = 64;
        root.addView(status, lp);
        return root;
    }

    private volatile int reshows;
    private volatile String lastStatus = "One sec…";

    @Override public void onShow(Bundle args, int flags) {
        super.onShow(args, flags);
        if (Config.useGoogle(getContext()) && handToGoogle()) return;
        active = true;
        Thread running = turnThread;
        if (args != null && args.getBoolean("reshow") && running != null && running.isAlive()) {
            Log.i(Config.TAG, "pill shown again, turn continues");
            show(lastStatus);
            return;
        }
        reshows = 0;
        shownAt = System.currentTimeMillis();
        Log.i(Config.TAG, "session shown");
        AudioRecord old = recording;
        if (old != null) try { old.stop(); } catch (Exception ignored) { }
        show("One sec…");  // "Listening…" once the remote's mic is live (record): speech before that is lost
        Runnable job = this::turn;
        Thread t = new Thread(job, "voice-turn");
        turnThread = t;
        t.start();
        main.postDelayed(() -> {  // a hung turn must not block the next press
            if (turnThread == t && t.isAlive()) {
                Log.w(Config.TAG, "turn timed out, hiding");
                turnThread = null;
                AudioRecord r = recording;
                if (r != null) try { r.stop(); } catch (Exception ignored) { }
                hide();
            }
        }, 25000);
    }

    /** Google mode: open Google's assistant the way the mic button would, and get out of the way. This app keeps
     *  the assistant role, so switching back is only a setting (ConfigActivity), no system change. */
    private boolean handToGoogle() {
        Intent i = new Intent(Intent.ACTION_ASSIST).setPackage(Config.GOOGLE)
                .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        if (i.resolveActivity(getContext().getPackageManager()) == null) {
            Log.w(Config.TAG, "Google assistant mode, but " + Config.GOOGLE + " is disabled or missing: using Talking Bad");
            return false;
        }
        try {
            startAssistantActivity(i);
            Log.i(Config.TAG, "mic handed to Google assistant");
        } catch (RuntimeException e) {
            Log.w(Config.TAG, "Google assistant did not start: " + e + ", using Talking Bad");
            return false;
        }
        hide();
        return true;
    }

    private volatile long shownAt;

    @Override public void onHide() {
        long age = System.currentTimeMillis() - shownAt;
        Log.i(Config.TAG, "session hidden after " + age + "ms");
        // The TV hides the pill a few ms after some presses (the system, not us). The turn keeps listening;
        // show the pill again so the user sees it is listening and does not press again.
        Thread t = turnThread;
        if (age < 2000 && t != null && t.isAlive() && reshows < 2 && AssistInteractionService.instance != null) {
            reshows++;
            Bundle b = new Bundle();
            b.putBoolean("reshow", true);
            main.postDelayed(() -> {
                AssistInteractionService s = AssistInteractionService.instance;
                if (s != null && turnThread == t) s.showSession(b, 0);
            }, 30);
        }
        super.onHide();
    }

    private boolean current() { return Thread.currentThread() == turnThread; }

    private void setStatus(String s) {
        if (Thread.currentThread() != turnThread) return;
        show(s);
    }

    private void show(String s) {
        lastStatus = s;
        main.post(() -> { if (status != null) status.setText(s); });
    }

    private void finishSoon(long ms) {
        Thread t = Thread.currentThread();
        main.postDelayed(() -> { if (t == turnThread) hide(); }, ms);
    }

    private AudioFocusRequest listenFocus;

    /** Like other assistants: pause or duck what the TV plays while listening, so the remote mic hears the user. */
    private void quietTv(boolean on) {
        AudioManager am = getContext().getSystemService(AudioManager.class);
        if (on && listenFocus == null) {
            listenFocus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_EXCLUSIVE)
                    .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANT)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()).build();
            am.requestAudioFocus(listenFocus);
        } else if (listenFocus != null) {
            am.abandonAudioFocusRequest(listenFocus);
            listenFocus = null;
        }
    }

    /** The TV is quieted (record) only once the remote's mic is live: asking Netflix for audio focus first
     *  seemed to hold the mic back ~1 s (18 Dec). */
    private void turn() {
        try { buttonTurn(); } finally { quietTv(false); }
    }

    private void buttonTurn() {
        long t0 = System.currentTimeMillis();
        if (Config.server(getContext()).isEmpty()) {
            fail("Voice server not set. Run: tools/tv-assistant.sh server http://HOST:8765", "not_set");
            return;
        }
        // Recording starts at once; connecting to the server (and reading the TV's state, ~0.4 s while Netflix
        // plays) runs beside it. The audio waits in the Tee until the connection is open.
        Tee tee = new Tee();
        HttpURLConnection[] opened = new HttpURLConnection[1];
        Thread connector = new Thread(() -> {
            try {
                HttpURLConnection c = open(true);
                tee.attach(c.getOutputStream());
                opened[0] = c;
            } catch (Exception e) {
                Log.e(Config.TAG, "server unreachable", e);
            }
        }, "connect");
        connector.start();
        HttpURLConnection conn;
        try {
            boolean spoke;
            Log.i(Config.TAG, "recording");
            try { spoke = record(tee); } finally { connector.join(3000); tee.close(); }
            conn = opened[0];
            if (conn == null) {
                if (current()) fail("Voice server is offline. Check the Pi.", "offline");
                return;
            }
            if (!current()) {  // a newer press took over: drop this one silently
                conn.disconnect();
                Log.i(Config.TAG, "turn replaced by a newer press");
                return;
            }
            long tRec = System.currentTimeMillis();
            if (!spoke) {
                conn.disconnect();
                setStatus("Didn't hear anything");
                say("no_speech");
                finishSoon(1500);
                return;
            }
            setStatus("Thinking…");
            Reply rep;
            try {
                rep = response(conn);
            } catch (java.net.SocketTimeoutException e) {
                throw e;  // a slow server would only be slower the second time
            } catch (java.io.IOException e) {
                // Dropped connection (server restarting, Wi-Fi blip): send the buffered audio once more.
                Log.w(Config.TAG, "reply failed (" + e + "), retrying once");
                HttpURLConnection again = open(false);
                byte[] pcm = tee.buffer.toByteArray();
                again.setFixedLengthStreamingMode(pcm.length);
                try (OutputStream o = again.getOutputStream()) { o.write(pcm); }
                rep = response(again);
            }
            JSONObject r = rep.first;
            long tResp = System.currentTimeMillis();
            String heard = r.optString("heard");
            if (!r.optString("persona").isEmpty()) persona = r.optString("persona");
            JSONObject voice = r.optJSONObject("voice");
            String say0 = voice == null ? "" : voice.optString("text");
            Log.i(Config.TAG, "heard='" + heard + "' say='" + say0 + "' actions=" + r.optJSONArray("actions")
                    + " record=" + (tRec - t0) + "ms server=" + (tResp - tRec) + "ms timing=" + r.optJSONObject("timing"));
            String shown = (heard.isEmpty() ? "" : "“" + heard + "”\n") + say0;
            setStatus(shown);
            // Actions first, on their own thread (typing waits for the app to open); the voice plays meanwhile.
            JSONArray actions = r.optJSONArray("actions");
            Thread acts = null;
            if (actions != null && actions.length() > 0) {
                Context ctx = getContext().getApplicationContext();
                Thread me = Thread.currentThread();
                Actions.progress = s -> { if (me == turnThread) show(shown + "\n" + s); };
                acts = new Thread(() -> {
                    int failed = Actions.run(ctx, actions);
                    if (failed > 0 && me == turnThread) {
                        show(shown + "\nCouldn't do that on this screen.");
                        say("cant_here");
                    }
                }, "actions");
                acts.start();
            }
            if (voice != null && !voice.optString("audio").isEmpty()) {
                byte[] wav = Base64.decode(voice.getString("audio"), Base64.DEFAULT);
                synchronized (speaking) { play(wav); }  // one voice at a time
            }
            // Streamed replies: each further sentence arrives as its own line while the last one plays.
            String line;
            StringBuilder said = new StringBuilder(shown);
            while ((line = rep.rest.readLine()) != null) {
                if (line.trim().isEmpty()) continue;
                JSONObject v = new JSONObject(line).optJSONObject("voice");
                if (v == null) continue;
                said.append(' ').append(v.optString("text"));
                setStatus(said.toString());
                byte[] w = Base64.decode(v.optString("audio"), Base64.DEFAULT);
                synchronized (speaking) { play(w); }
            }
            rep.rest.close();
            if (acts != null) acts.join(7000);
            finishSoon(1200);
        } catch (java.net.SocketTimeoutException t) {
            Log.e(Config.TAG, "server too slow", t);
            fail("Voice server is too slow right now. Try again.", "slow");
        } catch (MicException t) {
            Log.e(Config.TAG, "mic failed", t);
            fail("Mic not ready, press again", "mic");
        } catch (Throwable t) {
            Log.e(Config.TAG, "turn failed", t);
            fail("Couldn't reach the voice server. Try again.", "unreachable");
        }
    }

    private HttpURLConnection open(boolean chunked) throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(Config.server(getContext()) + "/v2/voice").openConnection();
        conn.setDoOutput(true);
        conn.setRequestMethod("POST");
        if (chunked) conn.setChunkedStreamingMode(FRAME * 2 * 5);
        conn.setRequestProperty("Content-Type", "audio/L16; rate=16000; channels=1");
        conn.setRequestProperty("X-TV-State", Actions.state(getContext()));
        conn.setRequestProperty("X-Stream", "1");  // chat replies come one sentence per line
        conn.setConnectTimeout(1500);
        conn.setReadTimeout(8000);
        return conn;
    }

    /** The server's reply: the first JSON line now, any further lines (more sentences) from {@code rest}. */
    private static final class Reply {
        final JSONObject first;
        final BufferedReader rest;
        Reply(JSONObject first, BufferedReader rest) { this.first = first; this.rest = rest; }
    }

    private static Reply response(HttpURLConnection conn) throws Exception {
        int code = conn.getResponseCode();
        if (code != 200) throw new java.io.IOException("server returned " + code);
        BufferedReader in = new BufferedReader(new InputStreamReader(conn.getInputStream(), "UTF-8"), 1 << 16);
        String line = in.readLine();
        if (line == null) throw new java.io.IOException("empty reply");
        return new Reply(new JSONObject(line), in);
    }

    /** Shows the problem and says it in the default character's voice (clips built into the app), then hides. */
    private void fail(String msg, String clip) {
        setStatus(msg);
        say(clip);
        finishSoon(3000);
    }

    private final Object speaking = new Object();

    /** The character that answered the last turn: the app's own lines use its voice (characters are sticky).
     *  Empty until the first reply, and after the app restarts: the default character. */
    static volatile String persona = "";

    /** Plays one of the app's own lines (res/raw): NAME_PERSONA.wav in the last character's cloned voice, else
     *  NAME.wav in the default character's. */
    private void say(String clip) {
        android.content.res.Resources res = getContext().getResources();
        String pkg = getContext().getPackageName();
        int id = persona.matches("[a-z]+") ? res.getIdentifier(clip + "_" + persona, "raw", pkg) : 0;
        if (id == 0) id = res.getIdentifier(clip, "raw", pkg);
        try (InputStream in = res.openRawResource(id)) {
            byte[] wav = readAll(in);
            synchronized (speaking) { play(wav); }
        } catch (Exception e) {
            Log.w(Config.TAG, "app line: " + e);
        }
    }

    /** Sends audio to the server while keeping a copy for one retry; a broken upload keeps recording into the copy. */
    private static final class Tee extends OutputStream {
        final ByteArrayOutputStream buffer = new ByteArrayOutputStream(Config.RATE * 2 * 6);
        private OutputStream out;  // null until the server connection is open: until then audio is only kept
        private boolean broken;

        /** The connection is open: send what was recorded so far, then stream. */
        synchronized void attach(OutputStream o) {
            try { buffer.writeTo(o); out = o; } catch (java.io.IOException e) { out = o; broken = true; }
        }

        @Override public void write(int b) throws java.io.IOException { write(new byte[]{(byte) b}, 0, 1); }

        @Override public synchronized void write(byte[] b, int off, int len) {
            buffer.write(b, off, len);
            if (out == null || broken) return;
            try { out.write(b, off, len); } catch (java.io.IOException e) { broken = true; }
        }

        @Override public synchronized void close() {
            if (out != null) try { out.close(); } catch (java.io.IOException ignored) { }
        }
    }

    /**
     * Streams 16 kHz mono PCM to `out` until end of speech. The ATV remote service routes the remote mic
     * into VOICE_RECOGNITION recordings, but a recording that starts before its audio policy is ready
     * gets pure zeros, and one that starts while another app holds the input fails to read. Both are retried.
     * Returns true if speech was detected.
     */
    private boolean record(OutputStream out) throws Exception {
        for (int attempt = 1; attempt <= MAX_ATTEMPTS && current(); attempt++) {
            AudioRecord rec = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, Config.RATE,
                    AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Config.RATE * 2);
            recording = rec;
            try {
                long tStart = System.currentTimeMillis();
                rec.startRecording();
                long startMs = System.currentTimeMillis() - tStart;
                // The remote service registers its audio route only after it sees this recording start,
                // so the first recording of a press usually lands on the built-in mic. Restart it once
                // the route exists. Remote audio arrives as REMOTE_SUBMIX.
                int dev = routedType(rec, 250);
                if (dev != AudioDeviceInfo.TYPE_REMOTE_SUBMIX && attempt < MAX_ATTEMPTS) {
                    Log.i(Config.TAG, "attempt " + attempt + " routed to device " + dev + ", waiting for remote route"
                            + " (start " + startMs + "ms, " + (System.currentTimeMillis() - shownAt) + "ms after press)");
                    Thread.sleep(150);
                    continue;
                }
                Log.i(Config.TAG, "mic live: attempt " + attempt + " device " + dev + " start " + startMs + "ms, "
                        + (System.currentTimeMillis() - shownAt) + "ms after press");
                setStatus("Listening…");
                quietTv(true);
                byte[] buf = new byte[FRAME * 2];
                ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
                int ms = 0, silentMs = 0, zeroMs = 0;
                double floor = -1;
                boolean spoke = false, sent = false, failed = false;
                read:
                while (current() && ms < MAX_MS) {
                    int off = 0, waitedMs = 0;
                    while (off < buf.length) {
                        int r = rec.read(buf, off, buf.length - off, AudioRecord.READ_NON_BLOCKING);
                        if (r == 0 && waitedMs < 1000 && current()) { Thread.sleep(5); waitedMs += 5; continue; }
                        waitedMs = 0;
                        if (r <= 0) {
                            if (sent) throw new MicException("read " + r);
                            failed = true;   // input could not open yet: retry below
                            break read;
                        }
                        off += r;
                    }
                    ms += 20;
                    double sum = 0; boolean allZero = true;
                    bb.rewind();
                    for (int i = 0; i < FRAME; i++) { short s = bb.getShort(); if (s != 0) allZero = false; sum += (double) s * s; }
                    if (!sent && allZero) {
                        zeroMs += 20;
                        if (zeroMs >= 400) break;   // dead route: restart the recording
                        continue;
                    }
                    sent = true;
                    out.write(buf);
                    double rms = Math.sqrt(sum / FRAME);
                    // Speech is judged against the room's own level (TV sound, fans), not a fixed number:
                    // the floor follows the quietest recent frames, speech is well above it.
                    floor = floor < 0 ? rms : (rms < floor ? 0.7 * floor + 0.3 * rms : 0.995 * floor + 0.005 * rms);
                    double speech = Math.max(SPEECH_RMS, floor * 2.5);
                    double quiet = Math.max(SPEECH_RMS * 0.8, floor * 1.6);
                    if (rms > speech) { spoke = true; silentMs = 0; }
                    else if (rms < quiet || spoke) silentMs += 20;
                    if (spoke && silentMs >= END_SILENCE_MS) break;
                    if (!spoke && ms >= NO_SPEECH_MS) break;
                }
                if (sent || !current()) {
                    Log.i(Config.TAG, "recorded " + ms + "ms attempt=" + attempt + " spoke=" + spoke
                            + " device=" + (rec.getRoutedDevice() == null ? "?" : rec.getRoutedDevice().getType()));
                    return spoke;
                }
                if (failed && attempt == MAX_ATTEMPTS) throw new MicException("mic input did not open");
                Log.w(Config.TAG, "recording attempt " + attempt + (failed ? " failed to open" : " returned only zeros") + ", restarting");
                if (failed) Thread.sleep(300);
            } finally {
                if (recording == rec) recording = null;
                try { rec.stop(); } catch (Exception ignored) { }
                rec.release();
            }
        }
        return false;
    }

    private static final int MAX_ATTEMPTS = 8;

    /** Type of the device the recording is routed to, or -1 if none is known within waitMs. */
    private int routedType(AudioRecord rec, int waitMs) throws InterruptedException {
        for (int t = 0; t <= waitMs; t += 25) {
            AudioDeviceInfo d = rec.getRoutedDevice();
            if (d != null) return d.getType();
            Thread.sleep(25);
        }
        return -1;
    }

    /** Plays a 16-bit PCM WAV with transient focus so the TV lowers its own audio meanwhile. */
    private void play(byte[] wav) throws InterruptedException {
        if (wav.length <= 44) return;
        ByteBuffer h = ByteBuffer.wrap(wav).order(ByteOrder.LITTLE_ENDIAN);
        int channels = h.getShort(22), rate = h.getInt(24);
        AudioAttributes attrs = new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANT).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build();
        AudioManager am = getContext().getSystemService(AudioManager.class);
        AudioFocusRequest focus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                .setAudioAttributes(attrs).build();
        am.requestAudioFocus(focus);
        int pcmLen = wav.length - 44;
        AudioTrack track = new AudioTrack.Builder().setAudioAttributes(attrs)
                .setAudioFormat(new AudioFormat.Builder().setSampleRate(rate).setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setChannelMask(channels == 2 ? AudioFormat.CHANNEL_OUT_STEREO : AudioFormat.CHANNEL_OUT_MONO).build())
                .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(pcmLen).build();
        track.write(wav, 44, pcmLen);
        track.play();
        Thread.sleep(pcmLen * 1000L / (rate * 2L * channels) + 150);
        track.release();
        am.abandonAudioFocusRequest(focus);
    }

    private static byte[] readAll(InputStream in) throws Exception {
        ByteArrayOutputStream o = new ByteArrayOutputStream();
        byte[] b = new byte[8192];
        int r;
        while ((r = in.read(b)) > 0) o.write(b, 0, r);
        in.close();
        return o.toByteArray();
    }

    /** The recording failed (no audio route yet), not the server. */
    private static final class MicException extends Exception {
        MicException(String m) { super(m); }
    }
}
