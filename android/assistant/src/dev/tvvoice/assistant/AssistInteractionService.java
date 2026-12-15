package dev.tvvoice.assistant;

import android.service.voice.VoiceInteractionService;
import android.util.Log;

/**
 * The TV's assistant service. It does no work of its own: the remote's mic button opens an
 * AssistSession, which records, asks the server and runs the reply. Nothing runs in the background.
 */
public class AssistInteractionService extends VoiceInteractionService {
    static volatile AssistInteractionService instance;

    @Override public void onReady() {
        super.onReady();
        instance = this;
        Log.i(Config.TAG, "assistant ready, server=" + Config.server(this));
    }

    @Override public void onShutdown() {
        instance = null;
        super.onShutdown();
    }
}
