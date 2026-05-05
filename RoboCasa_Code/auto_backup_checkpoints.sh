#!/bin/bash
# Watches the run16 checkpoints folder and copies any new checkpoint to a
# safe backup location. Runs every 30 seconds. Stop with Ctrl+C.

CHECKPOINT_DIR="/Users/corabouvier/Desktop/ROBOCASA_PROJET/RoboCasa_Code/runs/run16_close_simple/checkpoints"
BACKUP_DIR="/Users/corabouvier/Desktop/ROBOCASA_PROJET/RoboCasa_Code/SAUVEGARDES"

mkdir -p "$BACKUP_DIR"

echo "[auto-backup] Watching $CHECKPOINT_DIR"
echo "[auto-backup] Saving to    $BACKUP_DIR"
echo "[auto-backup] Press Ctrl+C to stop."
echo ""

while true; do
    if [ -d "$CHECKPOINT_DIR" ]; then
        for ckpt in "$CHECKPOINT_DIR"/*.zip; do
            [ -e "$ckpt" ] || continue
            name=$(basename "$ckpt")
            target="$BACKUP_DIR/$name"
            if [ ! -f "$target" ]; then
                cp "$ckpt" "$target"
                echo "[auto-backup] $(date '+%H:%M:%S') -> saved $name"
            fi
        done
    fi
    sleep 30
done
