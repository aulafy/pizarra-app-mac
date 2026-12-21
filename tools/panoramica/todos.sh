V=~/claude/match-analytics/.venv/bin/python
for ID in "$@"; do x=${ID: -4}; echo "=== $x"; [ -f pares_$x.npy ] || $V registro.py $ID 2; [ -f giro_$x.npz ] || $V giro.py $x | tail -4; $V giro_k.py $x 1100 abr giro_$x.npz | tail -3; $V panoramica.py $ID ${x}_abr; $V encaje.py $ID ${x}_abr --bombeo; done
