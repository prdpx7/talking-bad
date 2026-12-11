package dev.tvvoice.assistant;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;

public class ConfigActivity extends Activity {
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        String server = getIntent().getStringExtra("server");
        if (server != null) Config.setServer(this, server);
        if (getIntent().hasExtra("handsfree")) Config.setHandsFree(this, getIntent().getBooleanExtra("handsfree", false));
        Log.i(Config.TAG, "server=" + Config.server(this) + " handsfree=" + Config.handsFree(this));
        finish();
    }
}
