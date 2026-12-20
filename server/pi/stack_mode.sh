#!/bin/bash
# Switch the live voice stack. usage: stack_mode.sh one|2model|status
#   one:    one12g alone on tv-chat (:8284), tv-brain stopped and disabled, code in app-one-1220
#   2model: lfm350c6b on tv-brain (:8282) + chat12b on tv-chat (:8284), code in app-2model-1220 (live until 20 Dec)
# app and mode.env are symlinks; tv-chat, tv-edge and tv-telemetry read mode.env.
set -e
cd ~/homelab/tv-voice-edge
case $1 in
  one)    ln -sfn app-one-1220 app; ln -sfn mode-one.env mode.env; systemctl --user disable --now tv-brain 2>/dev/null ;;
  2model) ln -sfn app-2model-1220 app; ln -sfn mode-2model.env mode.env; systemctl --user enable --now tv-brain 2>/dev/null ;;
  status) ;;
  *) echo "usage: $0 one|2model|status"; exit 1 ;;
esac
[ "$1" = status ] || systemctl --user restart tv-chat tv-edge tv-telemetry  # the edge waits for the model server before warming slots
echo "mode $(readlink mode.env), app $(readlink app)"
for u in tv-brain tv-chat tv-edge tv-telemetry; do printf '%s %s (%s)\n' $u "$(systemctl --user is-active $u)" "$(systemctl --user is-enabled $u)"; done
