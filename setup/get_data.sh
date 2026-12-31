#!/bin/bash
# Download ADE20K (SceneParse150) in 4 ranges at once, check the size, unpack outside the project folder.
set -euo pipefail
D=$HOME/nirwana; mkdir -p $D/dl $D/raw; cd $D/dl
U=http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip; S=967382037; N=4; P=$((S/N+1))
if [ "$(stat -c %s ade.zip 2>/dev/null || echo 0)" != $S ]; then
  pids=()
  for i in $(seq 0 $((N-1))); do a=$((i*P)); b=$((a+P-1)); [ $b -ge $S ] && b=$((S-1))
    curl -sfL --retry 5 -r $a-$b -o part$i "$U" & pids+=($!); done
  for p in "${pids[@]}"; do wait $p; done
  cat part0 part1 part2 part3 > ade.zip; rm -f part?
fi
[ "$(stat -c %s ade.zip)" = $S ]
python3 -I - "$D/dl/ade.zip" "$D/raw" <<'P'
import sys,zipfile
z=zipfile.ZipFile(sys.argv[1]); z.extractall(sys.argv[2]); print("files",len(z.namelist()))
P
ls $D/raw/ADEChallengeData2016; echo DATA_OK
