"""Print a JSONL result file as one compact, copy-safe line (zlib + base64), and decode it back.

  python3 pack_results.py pack results/X.jsonl      -> prints PACKED:<base64>
  python3 pack_results.py unpack PACKED:... out.jsonl
"""
import base64
import sys
import zlib

if sys.argv[1] == "pack":
    print("PACKED:" + base64.b64encode(zlib.compress(open(sys.argv[2], "rb").read(), 9)).decode())
else:
    data = sys.argv[2].split("PACKED:", 1)[1].strip()
    open(sys.argv[3], "ab").write(zlib.decompress(base64.b64decode(data)))
