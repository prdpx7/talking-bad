package dev.tvvoice.assistant;

import android.service.notification.NotificationListenerService;

/**
 * Exists only so the app may read other apps' media sessions (MediaSessionManager.getActiveSessions needs an
 * enabled notification listener). It reads no notifications.
 */
public class MediaListener extends NotificationListenerService {
}
