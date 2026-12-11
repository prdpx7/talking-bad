package dev.tvvoice.assistant;

import android.content.Context;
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
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLDecoder;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * One voice turn: record the remote mic until the user stops talking, stream it to the server,
 * then play back the WAV reply.
 */
public class AssistSession extends VoiceInteractionSession {
    private static final int FRAME = 320;            // 20 ms at 16 kHz
    private static final int SPEECH_RMS = 350;       // frame RMS that counts as speech
    private static final int END_SILENCE_MS = 800;   // silence after speech that ends the turn
    private static final int NO_SPEECH_MS = 5000;    // give up if nobody speaks
    private static final int MAX_MS = 10000;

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

    @Override public void onShow(Bundle args, int flags) {
        super.onShow(args, flags);
        active = true;
        String event = args == null ? null : args.getString("event");
        Log.i(Config.TAG, "session shown, event=" + event);
        AudioRecord old = recording;
        if (old != null) try { old.stop(); } catch (Exception ignored) { }
        Runnable job;
        if ("wake".equals(event)) {
            show("Listening…");
            job = () -> finishSoon(15000);  // hidden earlier by the reply
        } else if ("reply".equals(event)) {
            String heard = args.getString("heard", ""), say = args.getString("say", ""), audio = args.getString("audio", "");
            show("“" + heard + "”\n" + say);
            job = () -> playReply(audio);
        } else if (event != null) {
            job = () -> finishSoon(0);
        } else {
            show("Listening…");
            job = this::turn;
        }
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

    @Override public void onHide() {
        active = false;
        AudioRecord r = recording;
        if (r != null) try { r.stop(); } catch (Exception ignored) { }
        super.onHide();
    }

    private boolean current() { return active && Thread.currentThread() == turnThread; }

    private void setStatus(String s) {
        if (Thread.currentThread() != turnThread) return;
        show(s);
    }

    private void show(String s) { main.post(() -> { if (status != null) status.setText(s); }); }

    /** Plays a hands-free reply fetched from the server, then hides. */
    private void playReply(String audio) {
        AssistInteractionService.busy = true;
        try {
            HttpURLConnection c = (HttpURLConnection) new URL(Config.server(getContext()) + "/audio/" + audio).openConnection();
            c.setConnectTimeout(3000);
            play(readAll(c.getInputStream()));
        } catch (Throwable t) {
            Log.e(Config.TAG, "reply playback failed", t);
        } finally {
            AssistInteractionService.busy = false;
        }
        finishSoon(800);
    }

    private void finishSoon(long ms) {
        Thread t = Thread.currentThread();
        main.postDelayed(() -> { if (t == turnThread) hide(); }, ms);
    }

    private void turn() {
        AssistInteractionService.busy = true;  // the built-in mic stream pauses during a button turn
        try { buttonTurn(); } finally { AssistInteractionService.busy = false; }
    }

    private void buttonTurn() {
        long t0 = System.currentTimeMillis();
        if (Config.server(getContext()).isEmpty()) {
            setStatus("Voice server not set. Run: tools/tv-assistant.sh server http://HOST:8765");
            finishSoon(4000);
            return;
        }
        try {
            HttpURLConnection conn = (HttpURLConnection) new URL(Config.server(getContext()) + "/voice").openConnection();
            conn.setDoOutput(true);
            conn.setRequestMethod("POST");
            conn.setChunkedStreamingMode(FRAME * 2 * 5);
            conn.setRequestProperty("Content-Type", "audio/L16; rate=16000; channels=1");
            conn.setConnectTimeout(3000);
            conn.setReadTimeout(30000);
            boolean spoke;
            Log.i(Config.TAG, "connecting to server");
            try (OutputStream out = conn.getOutputStream()) {
                Log.i(Config.TAG, "connected, recording");
                spoke = record(out);
            }
            long tRec = System.currentTimeMillis();
            if (!spoke) {
                conn.disconnect();
                setStatus("Didn't hear anything");
                finishSoon(1500);
                return;
            }
            setStatus("Thinking…");
            int code = conn.getResponseCode();
            if (code != 200) throw new IllegalStateException("server returned " + code);
            String heard = header(conn, "X-Transcript"), reply = header(conn, "X-Reply");
            byte[] wav = readAll(conn.getInputStream());
            long tResp = System.currentTimeMillis();
            Log.i(Config.TAG, "heard='" + heard + "' reply='" + reply + "' record=" + (tRec - t0) + "ms server=" + (tResp - tRec) + "ms");
            setStatus("“" + heard + "”\n" + reply);
            play(wav);
            finishSoon(800);
        } catch (java.net.ConnectException | java.net.SocketTimeoutException | java.net.UnknownHostException t) {
            Log.e(Config.TAG, "server unreachable", t);
            setStatus("Voice server unreachable");
            finishSoon(2500);
        } catch (Throwable t) {
            Log.e(Config.TAG, "turn failed", t);
            setStatus(t instanceof MicException ? "Mic not ready, press again" : "Something went wrong");
            finishSoon(2500);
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
                rec.startRecording();
                // The remote service registers its audio route only after it sees this recording start,
                // so the first recording of a press usually lands on the built-in mic. Restart it once
                // the route exists. Remote audio arrives as REMOTE_SUBMIX.
                int dev = routedType(rec, 250);
                if (dev != AudioDeviceInfo.TYPE_REMOTE_SUBMIX && attempt < MAX_ATTEMPTS) {
                    Log.i(Config.TAG, "attempt " + attempt + " routed to device " + dev + ", waiting for remote route");
                    Thread.sleep(150);
                    continue;
                }
                byte[] buf = new byte[FRAME * 2];
                ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
                int ms = 0, silentMs = 0, zeroMs = 0;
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
                    if (rms > SPEECH_RMS) { spoke = true; silentMs = 0; } else silentMs += 20;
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

    private static String header(HttpURLConnection c, String name) throws Exception {
        String v = c.getHeaderField(name);
        return v == null ? "" : URLDecoder.decode(v, "UTF-8");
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
