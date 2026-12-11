package dev.tvvoice.assistant;

import android.content.Intent;
import android.speech.RecognitionService;

/** Required by the voice-interaction-service declaration; recognition happens on the server. */
public class StubRecognitionService extends RecognitionService {
    @Override protected void onStartListening(Intent i, Callback cb) {}
    @Override protected void onCancel(Callback cb) {}
    @Override protected void onStopListening(Callback cb) {}
}
