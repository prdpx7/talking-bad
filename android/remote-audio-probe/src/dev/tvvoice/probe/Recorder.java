package dev.tvvoice.probe;

import android.content.Context;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.util.Log;
import java.io.File;

final class Recorder {
    /** Records `secs` seconds of 16 kHz mono PCM from `source` and saves it as a WAV in the app's external files dir. */
    static void record(Context ctx, int source, int secs, String name) {
        try {
            int rate = 16000;
            int min = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            AudioRecord rec = new AudioRecord(source, rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(min, rate * 2));
            byte[] pcm = new byte[rate * 2 * secs];
            long t0 = System.currentTimeMillis();
            rec.startRecording();
            int off = 0;
            while (off < pcm.length) { int r = rec.read(pcm, off, pcm.length - off); if (r <= 0) break; off += r; }
            String dev = rec.getRoutedDevice() == null ? "?" : rec.getRoutedDevice().getProductName() + "/type" + rec.getRoutedDevice().getType();
            rec.stop(); rec.release();
            File out = new File(ctx.getExternalFilesDir(null), name + ".wav");
            Wav.write(out, pcm, rate);
            Log.i(Wav.TAG, name + " source=" + source + " device=" + dev + " " + Wav.stats(pcm, rate) + " started+" + (System.currentTimeMillis() - t0) + "ms -> " + out);
        } catch (Throwable t) { Log.e(Wav.TAG, name + " failed", t); }
    }
}
