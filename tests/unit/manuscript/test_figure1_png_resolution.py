"""PNG density encoding must preserve pixels and every non-resolution chunk."""

import struct
import subprocess
import zlib
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[3]
HELPER = ROOT / "scripts/manuscript/figures/png_resolution.mjs"
NODE = Path("/host/milan/tank/Joon/__external_programs/node/node-v24.13.0-linux-x64/bin/node")


def chunks(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    position = 8
    result = []
    while position < len(data):
        length = struct.unpack_from(">I", data, position)[0]
        end = position + length + 12
        kind, payload = data[position + 4:position + 8], data[position + 8:end - 4]
        assert zlib.crc32(kind + payload) == struct.unpack_from(">I", data, end - 4)[0]
        result.append((kind, payload, data[position:end]))
        position = end
    assert position == len(data) and result[-1][0] == b"IEND"
    return result


def encode(source, target, dpi=600, check=True):
    script = (
        "import {readFile,writeFile} from 'node:fs/promises';"
        "const {withPngResolution}=await import(process.argv[1]);"
        "await writeFile(process.argv[3],withPngResolution(await readFile(process.argv[2]),Number(process.argv[4])));"
    )
    return subprocess.run([str(NODE), "--input-type=module", "-e", script,
                           HELPER.as_uri(), str(source), str(target), str(dpi)],
                          check=check, capture_output=True, text=True)


@pytest.mark.parametrize("old_density", [None, (72, 144), (600, 600)])
def test_density_addition_replacement_and_idempotence_preserve_rgba_and_other_chunks(tmp_path, old_density):
    before, after, twice = [tmp_path / name for name in ("before.png", "after.png", "twice.png")]
    image = Image.new("RGBA", (3, 2))
    image.putdata([(0, 0, 0, 0), (1, 2, 3, 4), (255, 0, 40, 255),
                   (90, 10, 200, 128), (255, 255, 255, 255), (0, 200, 100, 33)])
    ancillary = PngImagePlugin.PngInfo()
    ancillary.add_text("source", "unchanged ancillary field")
    kwargs = {"dpi": old_density} if old_density else {}
    image.save(before, pnginfo=ancillary, **kwargs)
    encode(before, after)
    encode(after, twice)
    old, new = chunks(before.read_bytes()), chunks(after.read_bytes())
    assert [row[0] for row in new][:2] == [b"IHDR", b"pHYs"]
    physical = [row for row in new if row[0] == b"pHYs"]
    assert len(physical) == 1
    assert struct.unpack(">IIB", physical[0][1]) == (23622, 23622, 1)
    assert [row[2] for row in old if row[0] != b"pHYs"] == [row[2] for row in new if row[0] != b"pHYs"]
    assert after.read_bytes() == twice.read_bytes()
    with Image.open(before) as a, Image.open(after) as b:
        assert a.size == b.size and a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes()
        # PNG pHYs uses integer pixels/metre:23622 corresponds to599.9988DPI.
        assert b.info["dpi"] == pytest.approx((600, 600), abs=.0013)


def test_corrupt_chunk_crc_refuses_instead_of_rewriting_source(tmp_path):
    source, target = tmp_path / "corrupt.png", tmp_path / "out.png"
    Image.new("RGB", (1, 1), "white").save(source)
    data = bytearray(source.read_bytes());data[29] ^= 1;source.write_bytes(data)
    result = encode(source, target, check=False)
    assert result.returncode != 0 and "CRC mismatch" in result.stderr
    assert not target.exists() and source.read_bytes() == data
