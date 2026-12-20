package dev.tvvoice.assistant;

import android.accessibilityservice.AccessibilityService;
import android.graphics.Rect;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.view.View;
import android.view.accessibility.AccessibilityEvent;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.accessibility.AccessibilityWindowInfo;
import java.util.ArrayList;
import java.util.List;

/**
 * Accessibility service for the actions a normal app cannot do: back, home, focus moves, select,
 * typing into a search field and clicking a labelled button. It also tracks the foreground app,
 * which the server uses as "on screen now". Enable it with tools/tv-assistant.sh enable.
 */
public class AccessService extends AccessibilityService {
    static volatile AccessService instance;
    static volatile String foreground = "";

    @Override protected void onServiceConnected() {
        instance = this;
        Log.i(Config.TAG, "accessibility service connected");
    }

    @Override public boolean onUnbind(android.content.Intent i) {
        instance = null;
        return super.onUnbind(i);
    }

    @Override public void onAccessibilityEvent(AccessibilityEvent e) {
        if (e.getEventType() != AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED || e.getPackageName() == null) return;
        String pkg = e.getPackageName().toString();
        // Our own pill and system overlays are not "the app on screen".
        if (pkg.equals(getPackageName()) || pkg.equals("com.android.systemui")) return;
        foreground = pkg;
    }

    @Override public void onInterrupt() { }

    boolean back() { return performGlobalAction(GLOBAL_ACTION_BACK); }

    boolean home() { return performGlobalAction(GLOBAL_ACTION_HOME); }

    /** The window of the app the user is looking at, skipping our own voice pill. */
    private AccessibilityNodeInfo appRoot() {
        AccessibilityNodeInfo best = null;
        for (AccessibilityWindowInfo w : getWindows()) {
            if (w.getType() != AccessibilityWindowInfo.TYPE_APPLICATION) continue;
            AccessibilityNodeInfo r = w.getRoot();
            if (r == null || getPackageName().contentEquals(String.valueOf(r.getPackageName()))) continue;
            if (w.isFocused() || w.isActive()) return r;
            if (best == null) best = r;
        }
        if (best != null) return best;
        AccessibilityNodeInfo r = getRootInActiveWindow();
        return r != null && !getPackageName().contentEquals(String.valueOf(r.getPackageName())) ? r : null;
    }

    /** Moves input focus one step: the app's own focus order first, then the nearest focusable node that way. */
    boolean move(String dir) {
        AccessibilityNodeInfo root = appRoot();
        if (root == null) return false;
        int d = dir.equals("up") ? View.FOCUS_UP : dir.equals("down") ? View.FOCUS_DOWN
                : dir.equals("left") ? View.FOCUS_LEFT : View.FOCUS_RIGHT;
        AccessibilityNodeInfo cur = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
        if (cur == null) {
            AccessibilityNodeInfo first = firstFocusable(root);
            return first != null && first.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
        }
        AccessibilityNodeInfo next = cur.focusSearch(d);
        if (next != null && !next.equals(cur) && next.performAction(AccessibilityNodeInfo.ACTION_FOCUS)) return true;
        next = nearest(root, cur, d);
        return next != null && next.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
    }

    boolean select() {
        AccessibilityNodeInfo root = appRoot();
        if (root == null) return false;
        AccessibilityNodeInfo n = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
        return click(n);
    }

    /** Clicks the visible element whose text or description matches, waiting up to waitMs for it to appear. */
    boolean clickText(String text, String pkg, long waitMs) {
        long end = SystemClock.uptimeMillis() + waitMs;
        do {
            AccessibilityNodeInfo root = appRoot();
            if (root != null && (pkg == null || pkg.isEmpty() || pkg.contentEquals(String.valueOf(root.getPackageName())))) {
                for (AccessibilityNodeInfo n : root.findAccessibilityNodeInfosByText(text)) {
                    if (n.isVisibleToUser() && click(n)) return true;
                }
            }
            SystemClock.sleep(150);
        } while (SystemClock.uptimeMillis() < end);
        return false;
    }

    private static final String[] PICKER = {"who's watching", "who is watching", "whos watching", "choose profile",
            "select profile", "switch profile", "choose your profile"};

    /** After a title link: if the app first shows its "Who's watching?" screen, press OK on the profile it already
     *  has focused (the last one used), like the user would. Watches for up to waitMs; never picks by name. */
    boolean passProfilePicker(String pkg, long waitMs) {
        long end = SystemClock.uptimeMillis() + waitMs;
        do {
            AccessibilityNodeInfo root = appRoot();
            if (root != null && pkg.contentEquals(String.valueOf(root.getPackageName()))) {
                for (String p : PICKER) {
                    if (root.findAccessibilityNodeInfosByText(p).isEmpty()) continue;
                    AccessibilityNodeInfo f = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
                    if (f == null) f = firstFocusable(root);
                    boolean ok = click(f);
                    android.util.Log.i("TvVoice", "profile picker in " + pkg + ": pressed focused profile ok=" + ok);
                    return ok;
                }
            }
            SystemClock.sleep(250);
        } while (SystemClock.uptimeMillis() < end);
        return false;
    }

    /** Types into the focused text field, or the first visible one, then presses the keyboard's enter/search. */
    boolean typeText(String text, String pkg, long waitMs) {
        long end = SystemClock.uptimeMillis() + waitMs;
        do {
            AccessibilityNodeInfo root = appRoot();
            if (root != null && (pkg == null || pkg.isEmpty() || pkg.contentEquals(String.valueOf(root.getPackageName())))) {
                AccessibilityNodeInfo f = root.findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
                if (f == null || !f.isEditable()) f = firstEditable(root);
                if (f != null) {
                    Bundle b = new Bundle();
                    b.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
                    f.performAction(AccessibilityNodeInfo.ACTION_FOCUS);
                    if (f.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, b)) {
                        f.performAction(AccessibilityNodeInfo.AccessibilityAction.ACTION_IME_ENTER.getId());
                        return true;
                    }
                }
            }
            SystemClock.sleep(150);
        } while (SystemClock.uptimeMillis() < end);
        return false;
    }

    static final String GTV = "com.google.android.apps.tv.launcherx";  // Google TV home: search and title pages
    private static final java.util.regex.Pattern WAYS = java.util.regex.Pattern.compile("(?i)^\\d+ ways to watch$");
    private static final java.util.regex.Pattern PAID = java.util.regex.Pattern.compile("(?i)\\b(rent|buy)\\b|costs:|\u20b9|\\$");

    /** On a Google TV title page (opened by a global search), press the best way to watch: the first service in
     *  prefer that offers it, else the first included service. Never a rent or buy option. Returns the service's
     *  name as Google TV shows it, or null when the page did not appear or offers no included service. */
    String openTitle(List<String> prefer, long waitMs) {
        long end = SystemClock.uptimeMillis() + waitMs;
        AccessibilityNodeInfo root = null;
        long nextLog = 0;
        while (SystemClock.uptimeMillis() < end) {  // the title page: its "Watched it?" button marks it (the home
                                                    // screen can show a "Watchlist" row, so that word is not enough)
            root = appRoot();
            if (SystemClock.uptimeMillis() > nextLog) {
                android.util.Log.i("TvVoice", "openTitle waiting, window " + (root == null ? "none" : root.getPackageName()));
                nextLog = SystemClock.uptimeMillis() + 1500;
            }
            if (root != null && GTV.contentEquals(String.valueOf(root.getPackageName()))
                    && !root.findAccessibilityNodeInfosByText("Watched it?").isEmpty()) break;
            root = null;
            SystemClock.sleep(200);
        }
        if (root == null) return null;
        Actions.step("Found it. Checking your apps…");
        SystemClock.sleep(SEEN_MS);  // let the title page be seen before anything moves
        AccessibilityNodeInfo ways = null;
        for (AccessibilityNodeInfo n : root.findAccessibilityNodeInfosByText("ways to watch")) {
            if (n.getText() != null && WAYS.matcher(n.getText()).matches()) ways = n;
        }
        if (ways != null) {
            focus(ways);
            SystemClock.sleep(SEEN_MS);
        }
        if (ways != null && click(ways)) {  // a list of services: rows "Open in <service>" (rent and buy rows have none)
            while (SystemClock.uptimeMillis() < end) {
                AccessibilityNodeInfo list = appRoot();
                List<AccessibilityNodeInfo> rows = list == null ? List.of() : list.findAccessibilityNodeInfosByText("Open in ");
                if (!rows.isEmpty()) {
                    AccessibilityNodeInfo pick = null;
                    String name = null;
                    for (String want : prefer) {
                        for (AccessibilityNodeInfo r : rows) {
                            String app = String.valueOf(r.getText()).replaceFirst("(?i)^Open in ", "").trim();
                            if (pick == null && app.equalsIgnoreCase(want)) { pick = r; name = app; }
                        }
                    }
                    if (pick == null) {
                        pick = rows.get(0);
                        name = String.valueOf(pick.getText()).replaceFirst("(?i)^Open in ", "").trim();
                    }
                    if (PAID.matcher(String.valueOf(pick.getText())).find()) return null;
                    for (AccessibilityNodeInfo r : rows) {  // walk the focus down to the choice, row by row
                        if (r.equals(pick)) break;
                        focus(r);
                        SystemClock.sleep(STEP_MS);
                    }
                    choose(pick, name);
                    return click(pick) ? name : null;
                }
                SystemClock.sleep(200);
            }
            return null;
        }
        for (AccessibilityNodeInfo n : root.findAccessibilityNodeInfosByText("Watch now")) {  // one service: its button
            String d = String.valueOf(n.getContentDescription());
            if (d.endsWith(", Watch now") && !PAID.matcher(d).find()) {
                String name = d.substring(0, d.length() - 11);
                choose(n, name);
                if (click(n)) return name;
            }
        }
        android.util.Log.i("TvVoice", "openTitle: no included service on the title page; buttons " + labels(root));
        return null;
    }

    // Paced like a person with a remote (20 Dec, "make it look like some agent is acting"): the title page is held,
    // the focus walks down the services list one row at a time, rests on the choice, then presses it.
    private static final long SEEN_MS = 900, STEP_MS = 400, CHOSEN_MS = 900;

    /** Show the choice before pressing it: the focus moves to the service and the pill names it (20 Dec: the
     *  page opened with JioHotstar focused and Netflix opened 100 ms later, which looked like a wrong press). */
    private static void choose(AccessibilityNodeInfo n, String name) {
        Actions.step("Opening in " + name + "…");
        focus(n);
        SystemClock.sleep(CHOSEN_MS);
    }

    private static void focus(AccessibilityNodeInfo n) {
        for (int i = 0; n != null && i < 6; i++, n = n.getParent()) {
            if (n.isFocusable() && n.performAction(AccessibilityNodeInfo.ACTION_FOCUS)) return;
        }
    }

    /** Text and descriptions of the clickable nodes, for the log when no service could be pressed. */
    private static String labels(AccessibilityNodeInfo root) {
        StringBuilder out = new StringBuilder();
        List<AccessibilityNodeInfo> q = new ArrayList<>();
        q.add(root);
        for (int i = 0, n = 0; i < q.size() && i < 800 && n < 25; i++) {
            AccessibilityNodeInfo x = q.get(i);
            CharSequence t = x.getText() != null ? x.getText() : x.getContentDescription();
            if (x.isClickable() && t != null && t.length() > 0) {
                out.append('[').append(t).append("] ");
                n++;
            }
            for (int c = 0; c < x.getChildCount(); c++) if (x.getChild(c) != null) q.add(x.getChild(c));
        }
        return out.toString();
    }

    private static boolean click(AccessibilityNodeInfo n) {
        for (int i = 0; n != null && i < 6; i++, n = n.getParent()) {
            if (n.isClickable() && n.performAction(AccessibilityNodeInfo.ACTION_CLICK)) return true;
        }
        return false;
    }

    private static AccessibilityNodeInfo firstEditable(AccessibilityNodeInfo root) {
        List<AccessibilityNodeInfo> q = new ArrayList<>();
        q.add(root);
        for (int i = 0; i < q.size() && i < 800; i++) {
            AccessibilityNodeInfo n = q.get(i);
            if (n.isEditable() && n.isVisibleToUser()) return n;
            for (int c = 0; c < n.getChildCount(); c++) if (n.getChild(c) != null) q.add(n.getChild(c));
        }
        return null;
    }

    private static AccessibilityNodeInfo firstFocusable(AccessibilityNodeInfo root) {
        for (AccessibilityNodeInfo n : focusables(root)) return n;
        return null;
    }

    private static List<AccessibilityNodeInfo> focusables(AccessibilityNodeInfo root) {
        List<AccessibilityNodeInfo> out = new ArrayList<>(), q = new ArrayList<>();
        q.add(root);
        for (int i = 0; i < q.size() && i < 1500; i++) {
            AccessibilityNodeInfo n = q.get(i);
            if (n.isFocusable() && n.isVisibleToUser()) out.add(n);
            for (int c = 0; c < n.getChildCount(); c++) if (n.getChild(c) != null) q.add(n.getChild(c));
        }
        return out;
    }

    /** Nearest focusable node in direction d from cur, by screen position (for apps without a focus order). */
    private static AccessibilityNodeInfo nearest(AccessibilityNodeInfo root, AccessibilityNodeInfo cur, int d) {
        Rect a = new Rect(), b = new Rect();
        cur.getBoundsInScreen(a);
        AccessibilityNodeInfo best = null;
        long bestScore = Long.MAX_VALUE;
        for (AccessibilityNodeInfo n : focusables(root)) {
            n.getBoundsInScreen(b);
            if (b.equals(a)) continue;
            long along, across;
            if (d == View.FOCUS_DOWN) { along = b.top - a.top; across = Math.abs(b.centerX() - a.centerX()); }
            else if (d == View.FOCUS_UP) { along = a.top - b.top; across = Math.abs(b.centerX() - a.centerX()); }
            else if (d == View.FOCUS_RIGHT) { along = b.left - a.left; across = Math.abs(b.centerY() - a.centerY()); }
            else { along = a.left - b.left; across = Math.abs(b.centerY() - a.centerY()); }
            if (along <= 0) continue;
            long score = along * along + 4 * across * across;  // stay in the same row or column
            if (score < bestScore) { bestScore = score; best = n; }
        }
        return best;
    }
}
