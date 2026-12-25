#!/bin/bash
# Switch the live voice stack. usage: stack_mode.sh one|2model|status
#   one:    one12g alone on talking-bad-brain (:8284), talking-bad-router stopped and disabled, code in app-one-1220
#   2model: lfm350c6b on talking-bad-router (:8282) + chat12b on talking-bad-brain (:8284), code in app-2model-1220 (live until 20 Dec)
# app and mode.env are symlinks; talking-bad-brain, talking-bad-edge and talking-bad-telemetry read mode.env.
set -e
cd ~/homelab/talking-bad
case $1 in
  one)    ln -sfn app-one-1220 app; ln -sfn mode-one.env mode.env; systemctl --user disable --now talking-bad-router 2>/dev/null ;;
  2model) ln -sfn app-2model-1220 app; ln -sfn mode-2model.env mode.env; systemctl --user enable --now talking-bad-router 2>/dev/null ;;
  status) ;;
  *) echo "usage: $0 one|2model|status"; exit 1 ;;
esac
[ "$1" = status ] || systemctl --user restart talking-bad-brain talking-bad-edge talking-bad-telemetry  # the edge waits for the model server before warming slots
echo "mode $(readlink mode.env), app $(readlink app)"
for u in talking-bad-router talking-bad-brain talking-bad-edge talking-bad-telemetry; do printf '%s %s (%s)\n' $u "$(systemctl --user is-active $u)" "$(systemctl --user is-enabled $u)"; done
