set -eu
cd "$HOME/raw"
base=https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0
export base
curl -fsSL --retry 4 --max-time 90 "$base/SHA256SUMS.txt" -o checksums &
for i in {001..109}; do for j in 04 08 12; do echo S${i}R${j}; done; done | xargs -P 8 -n 1 bash -c '
f=$0.edf
test -s "$f" || (curl -fsSL --retry 5 --connect-timeout 15 --max-time 100 "$base/${f:0:4}/$f" -o "$f.part" && mv "$f.part" "$f")'
wait
