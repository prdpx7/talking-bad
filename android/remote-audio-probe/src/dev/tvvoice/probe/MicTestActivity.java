package dev.tvvoice.probe;

import android.app.Activity;
import android.media.MediaRecorder;
import android.os.Bundle;

/**
 * Records from the TV's built-in mic (not intercepted by the remote's audio policy).
 * Extras: "source" (AudioSource int, default MIC), "secs" (default 15), "name" (file name, default builtin-mic).
 * Example: am start -n dev.tvvoice.probe/.MicTestActivity --ei source 9 --ei secs 10 --es name unprocessed
 */
public class MicTestActivity extends Activity {
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        int source = getIntent().getIntExtra("source", MediaRecorder.AudioSource.MIC);
        int secs = getIntent().getIntExtra("secs", 15);
        String name = getIntent().getStringExtra("name");
        String out = name == null ? "builtin-mic" : name;
        new Thread(() -> { Recorder.record(this, source, secs, out); finish(); }).start();
    }
}
