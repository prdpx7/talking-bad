package dev.tvvoice.probe;

import android.content.Intent;
import android.speech.RecognitionService;

public class ProbeRecognitionService extends RecognitionService {
    @Override protected void onStartListening(Intent i, Callback cb) {}
    @Override protected void onCancel(Callback cb) {}
    @Override protected void onStopListening(Callback cb) {}
}
