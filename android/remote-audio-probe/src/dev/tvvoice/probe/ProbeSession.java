package dev.tvvoice.probe;

import android.content.Context;
import android.os.Bundle;
import android.os.IBinder;
import android.os.Parcel;
import android.os.ParcelFileDescriptor;
import android.service.voice.VoiceInteractionSession;
import android.util.Log;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;

/** Pulls the remote-mic audio pipe that the ATV remote service attaches to the assist session. */
public class ProbeSession extends VoiceInteractionSession {
    private static final String DESCRIPTOR = "com.google.android.tv.remote.service.IndirectParcelFileDescriptor";

    public ProbeSession(Context c) { super(c); }

    @Override public void onShow(Bundle args, int flags) {
        super.onShow(args, flags);
        Log.i(Wav.TAG, "onShow flags=" + flags + " args=" + (args == null ? "null" : args.keySet()));
        final Bundle inner = args == null ? null : args.getBundle("SHOW_SESSION_ARGS");
        new Thread(() -> {
            try { capture(inner); } catch (Throwable t) { Log.e(Wav.TAG, "capture failed", t); }
            // LEGACY remote mode: the ATV remote service injects remote-mic audio into VOICE_RECOGNITION recordings.
            if (inner == null) Recorder.record(getContext(), android.media.MediaRecorder.AudioSource.VOICE_RECOGNITION, 6, "remote-legacy");
            hide();
        }).start();
    }

    private void capture(Bundle inner) throws Exception {
        if (inner == null) { Log.w(Wav.TAG, "no SHOW_SESSION_ARGS: no remote audio attached"); return; }
        // Parse the raw parcel so we do not need the remote service's obfuscated Parcelable class.
        Parcel p = Parcel.obtain();
        inner.writeToParcel(p, 0);
        p.setDataPosition(0);
        int len = p.readInt();
        int magic = p.readInt();
        int n = p.readInt();
        Log.i(Wav.TAG, "inner bundle len=" + len + " magic=" + Integer.toHexString(magic) + " entries=" + n);
        ParcelFileDescriptor pfd = null;
        for (int i = 0; i < n; i++) {
            String key = p.readString();
            int type = p.readInt();
            Log.i(Wav.TAG, "key=" + key + " type=" + type);
            if (!"AUDIO_STREAM_KEY".equals(key) || type != 4) break;
            String cls = p.readString();
            boolean direct = p.readInt() != 0;
            if (direct) {
                pfd = ParcelFileDescriptor.CREATOR.createFromParcel(p);
                Log.i(Wav.TAG, "direct pfd, class=" + cls);
            } else {
                int bits = p.readInt(), ch = p.readInt(), rate = p.readInt(), zero = p.readInt();
                IBinder b = p.readStrongBinder();
                int model = p.readInt();
                Log.i(Wav.TAG, "indirect stream class=" + cls + " ints=" + bits + "," + ch + "," + rate + "," + zero + " model=" + model + " binder=" + b);
                Parcel data = Parcel.obtain(), reply = Parcel.obtain();
                data.writeInterfaceToken(DESCRIPTOR);
                b.transact(1, data, reply, 0);
                reply.readException();
                if (reply.readInt() != 0) pfd = ParcelFileDescriptor.CREATOR.createFromParcel(reply);
                data.recycle(); reply.recycle();
            }
            break;
        }
        p.recycle();
        if (pfd == null) { Log.w(Wav.TAG, "no pfd obtained"); return; }
        long t0 = System.currentTimeMillis();
        ByteArrayOutputStream pcm = new ByteArrayOutputStream();
        try (InputStream in = new FileInputStream(pfd.getFileDescriptor())) {
            byte[] buf = new byte[4096];
            int r;
            while ((r = in.read(buf)) > 0) pcm.write(buf, 0, r);
        }
        pfd.close();
        File out = new File(getContext().getExternalFilesDir(null), "remote-mic.wav");
        Wav.write(out, pcm.toByteArray(), 16000);
        Log.i(Wav.TAG, "remote mic: " + Wav.stats(pcm.toByteArray(), 16000) + " in " + (System.currentTimeMillis() - t0) + " ms -> " + out);
    }
}
