package dev.tvvoice.probe;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

final class Wav {
    static final String TAG = "TvVoiceProbe";

    static void write(File f, byte[] pcm, int rate) throws Exception {
        ByteBuffer h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        h.put("RIFF".getBytes()).putInt(36 + pcm.length).put("WAVEfmt ".getBytes()).putInt(16)
         .putShort((short) 1).putShort((short) 1).putInt(rate).putInt(rate * 2).putShort((short) 2).putShort((short) 16)
         .put("data".getBytes()).putInt(pcm.length);
        try (FileOutputStream o = new FileOutputStream(f)) { o.write(h.array()); o.write(pcm); }
    }

    static String stats(byte[] pcm, int rate) {
        ByteBuffer b = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
        int n = pcm.length / 2, peak = 0; double sum = 0;
        for (int i = 0; i < n; i++) { int s = b.getShort(); peak = Math.max(peak, Math.abs(s)); sum += (double) s * s; }
        double rms = n == 0 ? 0 : Math.sqrt(sum / n);
        return String.format("%.2fs peak=%d rms=%.0f", n / (double) rate, peak, rms);
    }
}
