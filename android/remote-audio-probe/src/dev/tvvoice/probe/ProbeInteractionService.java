package dev.tvvoice.probe;

import android.service.voice.VoiceInteractionService;
import android.util.Log;

public class ProbeInteractionService extends VoiceInteractionService {
    @Override public void onReady() { super.onReady(); Log.i(Wav.TAG, "VoiceInteractionService ready"); }
}
