package dev.tvvoice.assistant;

import android.app.Activity;
import android.app.role.RoleManager;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.provider.Settings;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * Settings on the TV (Apps row: "Talking Bad"). Designed for the TV's 960x540 dp screen and the remote.
 *
 * One question, "Mic button opens": two cards side by side, Talking Bad and Google Assistant.
 *   Active card: green fill and an "ACTIVE" label. Focused card (where the remote is): white ring, slightly larger.
 *   OK on a card makes it active. This app keeps the system assistant role either way; in Google mode each mic press
 *   is handed to Google's assistant (AssistSession.handToGoogle), so the switch is instant and survives restarts.
 * Two small links below:
 *   - Android default apps: "Assist app" there picks the role holder (AOSP: requestable="false", so an app cannot
 *     ask for it). Choose Google there to take this app off the mic button completely.
 *   - Google Assistant app: its app page, to turn it on or off (Google mode needs it on).
 *
 * adb: `am start -n dev.tvvoice.assistant/.ConfigActivity --es server URL` sets the server and closes;
 * `--es run '<JSON action list>'` runs those actions (fixed action types only, see Actions) for testing;
 * `--ez google true|false` sets the mode and closes.
 */
public class ConfigActivity extends Activity {
    private static final int BG = Color.rgb(15, 17, 21), CARD = Color.rgb(36, 40, 48), TEXT = Color.rgb(238, 240, 244),
            DIM = Color.rgb(150, 156, 166), GREEN = Color.rgb(46, 160, 90), GREEN_TEXT = Color.rgb(120, 220, 150),
            WARN = Color.rgb(240, 170, 60);
    private TextView status;
    private Card ours, google;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        Intent in = getIntent();
        if (in.hasExtra("run")) {  // test hook: `am start -n .../.ConfigActivity --es run '<JSON action list>'`
            final String json = in.getStringExtra("run");
            final android.content.Context app = getApplicationContext();
            new Thread(() -> {
                try {
                    int failed = Actions.run(app, new org.json.JSONArray(json));
                    Log.i(Config.TAG, "test run: " + failed + " failed of " + json);
                } catch (Exception e) {
                    Log.w(Config.TAG, "test run: bad JSON " + json, e);
                }
            }).start();
            finish();
            return;
        }
        if (in.hasExtra("server") || in.hasExtra("google") || in.hasExtra("psk")) {
            if (in.hasExtra("server")) Config.setServer(this, in.getStringExtra("server"));
            if (in.hasExtra("psk")) Config.setPsk(this, in.getStringExtra("psk"));
            if (in.hasExtra("google")) Config.setUseGoogle(this, in.getBooleanExtra("google", false));
            Log.i(Config.TAG, "server=" + Config.server(this) + " google=" + Config.useGoogle(this));
            finish();
            return;
        }
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setGravity(Gravity.CENTER);
        col.setBackgroundColor(BG);
        col.setClipChildren(false);

        TextView title = text("Mic button opens", 26, TEXT);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        col.addView(title);
        TextView hint = text("Choose with the arrows, press OK", 14, DIM);
        hint.setPadding(0, dp(4), 0, dp(20));
        col.addView(hint);

        LinearLayout cards = new LinearLayout(this);
        cards.setOrientation(LinearLayout.HORIZONTAL);
        cards.setGravity(Gravity.CENTER);
        cards.setClipChildren(false);
        ours = new Card(getString(R.string.app_name), "Your assistant: characters,\nHinglish, TV control", () -> choose(false));
        google = new Card("Google Assistant", "Google's voice search,\nas the TV came", () -> choose(true));
        cards.addView(ours.view);
        View gap = new View(this);
        gap.setLayoutParams(new LinearLayout.LayoutParams(dp(28), 1));
        cards.addView(gap);
        cards.addView(google.view);
        col.addView(cards);

        status = text("", 14, DIM);
        status.setPadding(0, dp(18), 0, dp(14));
        col.addView(status);

        LinearLayout links = new LinearLayout(this);
        links.setOrientation(LinearLayout.HORIZONTAL);
        links.setGravity(Gravity.CENTER);
        links.addView(link("Android default apps", () -> open(new Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS))));
        View gap2 = new View(this);
        gap2.setLayoutParams(new LinearLayout.LayoutParams(dp(16), 1));
        links.addView(gap2);
        links.addView(link("Google Assistant app", () -> open(
                new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + Config.GOOGLE)))));
        col.addView(links);

        setContentView(col);
        refresh();
        (Config.useGoogle(this) ? google : ours).view.requestFocus();
    }

    @Override protected void onResume() {
        super.onResume();
        if (status != null) refresh();
    }

    private void choose(boolean useGoogle) {
        Config.setUseGoogle(this, useGoogle);
        Log.i(Config.TAG, "mic button -> " + (useGoogle ? "Google Assistant" : getString(R.string.app_name)));
        refresh();
    }

    private void refresh() {
        boolean g = Config.useGoogle(this);
        ours.setActive(!g);
        google.setActive(g);
        boolean role = getSystemService(RoleManager.class).isRoleHeld(RoleManager.ROLE_ASSISTANT);
        if (!role) {
            String name = getString(R.string.app_name);
            status.setText("The mic button does not reach " + name + ": Android default apps > Assist app > " + name);
            status.setTextColor(WARN);
        } else if (g && !googleEnabled()) {
            status.setText("Google Assistant app is off, so the mic opens " + getString(R.string.app_name)
                    + ". Turn it on: Google Assistant app");
            status.setTextColor(WARN);
        } else {
            status.setText("");
        }
        status.setVisibility(status.getText().length() == 0 ? View.INVISIBLE : View.VISIBLE);
    }

    private boolean googleEnabled() {
        try {
            ApplicationInfo ai = getPackageManager().getApplicationInfo(Config.GOOGLE, 0);
            return ai.enabled;
        } catch (PackageManager.NameNotFoundException e) {
            return false;
        }
    }

    private void open(Intent i) {
        try {
            startActivity(i);
        } catch (ActivityNotFoundException e) {
            status.setText("This TV has no screen for that.");
            status.setTextColor(WARN);
            status.setVisibility(View.VISIBLE);
        }
    }

    /** A choice card. Active: green fill + "ACTIVE". Focused: white ring + larger. Both can show at once. */
    private final class Card {
        final LinearLayout view;
        final TextView name, detail, badge;
        boolean active;

        Card(String n, String d, Runnable onClick) {
            view = new LinearLayout(ConfigActivity.this);
            view.setOrientation(LinearLayout.VERTICAL);
            view.setGravity(Gravity.CENTER);
            view.setPadding(dp(18), dp(18), dp(18), dp(18));
            view.setLayoutParams(new LinearLayout.LayoutParams(dp(270), dp(170)));
            view.setFocusable(true);
            view.setClickable(true);
            view.setOnClickListener(v -> onClick.run());
            view.setOnFocusChangeListener((v, f) -> paint());
            name = text(n, 22, TEXT);
            name.setTypeface(Typeface.DEFAULT_BOLD);
            detail = text(d, 13, DIM);
            detail.setPadding(0, dp(6), 0, dp(12));
            badge = text("", 12, TEXT);
            badge.setTypeface(Typeface.DEFAULT_BOLD);
            badge.setLetterSpacing(0.1f);
            badge.setPadding(dp(12), dp(4), dp(12), dp(4));
            view.addView(name);
            view.addView(detail);
            view.addView(badge);
            paint();
        }

        void setActive(boolean a) {
            active = a;
            paint();
        }

        void paint() {
            boolean f = view.isFocused();
            GradientDrawable bg = new GradientDrawable();
            bg.setCornerRadius(dp(14));
            bg.setColor(active ? GREEN : CARD);
            if (f) bg.setStroke(dp(3), Color.WHITE);
            view.setBackground(bg);
            view.animate().scaleX(f ? 1.06f : 1f).scaleY(f ? 1.06f : 1f).setDuration(120).start();
            view.setElevation(f ? dp(8) : 0);
            name.setTextColor(TEXT);
            detail.setTextColor(active ? Color.rgb(220, 245, 228) : DIM);
            GradientDrawable pill = new GradientDrawable();
            pill.setCornerRadius(dp(10));
            if (active) {
                badge.setText("✓  ACTIVE");
                pill.setColor(Color.rgb(18, 90, 48));
                badge.setTextColor(Color.WHITE);
            } else {
                badge.setText(f ? "PRESS OK TO USE" : "OFF");
                pill.setColor(Color.rgb(54, 58, 66));
                badge.setTextColor(f ? Color.WHITE : DIM);
            }
            badge.setBackground(pill);
        }
    }

    private TextView link(String label, Runnable onClick) {
        TextView t = text(label + "  ›", 14, DIM);
        t.setPadding(dp(14), dp(8), dp(14), dp(8));
        t.setFocusable(true);
        t.setClickable(true);
        t.setOnClickListener(v -> onClick.run());
        t.setOnFocusChangeListener((v, f) -> {
            GradientDrawable bg = new GradientDrawable();
            bg.setCornerRadius(dp(18));
            bg.setColor(f ? Color.WHITE : Color.TRANSPARENT);
            t.setBackground(bg);
            t.setTextColor(f ? Color.rgb(20, 22, 26) : DIM);
        });
        return t;
    }

    private TextView text(String s, int sp, int color) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, sp);
        t.setTextColor(color);
        t.setGravity(Gravity.CENTER);
        return t;
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }
}
