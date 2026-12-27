"""vconcat: join two or more videos into one file with ffmpeg.

Inputs can be given explicitly, or picked by base name and count:

    ./vconcat VEC-344.cut1.restored.mp4 VEC-344.cut2.restored.mp4 -o VEC-344.mp4
    ./vconcat --name VEC-344 -n 2            # VEC-344.cut1.restored.mp4 + cut2 -> VEC-344.restored.mp4

When every input has the same codecs, resolution, frame rate and audio layout, the streams are
copied (fast, lossless). Otherwise, or with --reencode, the videos are re-encoded to a common
format with ffmpeg's concat filter.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vconcat",
        description="Concatenate two or more videos into one.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("inputs", nargs="*", help="Input videos, in order (2 or more)")
    p.add_argument("-o", "--output", help="Output file (default: derived from --name, required otherwise)")
    p.add_argument("--name", help="Base name to build inputs from, e.g. VEC-344")
    p.add_argument("-n", "--count", type=int,
                   help="With --name: how many cuts to join (cut1 .. cutN)")
    p.add_argument("--start", type=int, default=1, help="With --name: first cut number")
    p.add_argument("--pattern", default="{name}.cut{i}.restored.mp4",
                   help="With --name: input file name pattern, using {name} and {i}")
    p.add_argument("-d", "--dir", default=".", help="With --name: directory holding the inputs")
    p.add_argument("--reencode", action="store_true",
                   help="Always re-encode instead of copying streams")
    p.add_argument("--vcodec", default="libx264", help="Video encoder when re-encoding")
    p.add_argument("--crf", type=int, default=18, help="Quality when re-encoding (lower = better)")
    p.add_argument("--preset", default="medium", help="Encoder preset when re-encoding")
    p.add_argument("-y", "--overwrite", action="store_true", help="Overwrite the output if it exists")
    return p


def resolve_inputs(args: argparse.Namespace) -> tuple[list[str], str]:
    if args.name:
        if args.inputs:
            sys.exit("Give either input files or --name, not both")
        if args.count is None:
            sys.exit("--name needs -n/--count")
        inputs = [os.path.join(args.dir, args.pattern.format(name=args.name, i=i))
                  for i in range(args.start, args.start + args.count)]
        default_out = os.path.join(args.dir, f"{args.name}.restored.mp4")
    else:
        if args.count is not None and args.count != len(args.inputs):
            sys.exit(f"-n/--count is {args.count} but {len(args.inputs)} input files were given")
        inputs = args.inputs
        default_out = None

    if len(inputs) < 2:
        sys.exit("Need at least 2 videos to concatenate")
    missing = [f for f in inputs if not os.path.isfile(f)]
    if missing:
        sys.exit("Input not found: " + ", ".join(missing))

    output = args.output or default_out
    if not output:
        sys.exit("-o/--output is required when input files are listed explicitly")
    if any(os.path.abspath(output) == os.path.abspath(f) for f in inputs):
        sys.exit("Output must not be one of the inputs")
    if os.path.exists(output) and not args.overwrite:
        sys.exit(f"{output} exists (use -y to overwrite)")
    return inputs, output


def probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path],
        check=True, capture_output=True, text=True,
    ).stdout
    return json.loads(out)


def stream_signature(path: str) -> tuple:
    """What has to match across inputs for a stream-copy concat to be valid."""
    sig = []
    for s in probe(path)["streams"]:
        if s["codec_type"] == "video":
            sig.append(("video", s.get("codec_name"), s.get("width"), s.get("height"),
                        s.get("pix_fmt"), s.get("r_frame_rate")))
        elif s["codec_type"] == "audio":
            sig.append(("audio", s.get("codec_name"), s.get("sample_rate"), s.get("channels")))
    return tuple(sig)


def has_audio(path: str) -> bool:
    return any(s["codec_type"] == "audio" for s in probe(path)["streams"])


def concat_copy(inputs: list[str], output: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for path in inputs:
            escaped = os.path.abspath(path).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")
        list_file = f.name
    try:
        cmd = ["ffmpeg", "-hide_banner", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
               "-map", "0", "-c", "copy", "-movflags", "+faststart"]
        if output.lower().endswith((".mp4", ".mov")) and stream_signature(inputs[0])[0][1] == "hevc":
            cmd += ["-tag:v", "hvc1"]  # lets QuickTime / Apple players open HEVC mp4
        subprocess.run(cmd + [output], check=True)
    finally:
        os.unlink(list_file)


def concat_reencode(inputs: list[str], output: str, args: argparse.Namespace) -> None:
    # Scale/pad every input to the first one's size and frame rate so the concat filter accepts them.
    first = next(s for s in probe(inputs[0])["streams"] if s["codec_type"] == "video")
    w, h, fps = first["width"], first["height"], first["r_frame_rate"]
    audio = all(has_audio(f) for f in inputs)

    cmd = ["ffmpeg", "-hide_banner", "-y"]
    for f in inputs:
        cmd += ["-i", f]
    parts, labels = [], ""
    for i in range(len(inputs)):
        parts.append(f"[{i}:v:0]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                     f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[v{i}]")
        labels += f"[v{i}]"
        if audio:
            parts.append(f"[{i}:a:0]aresample=48000,aformat=channel_layouts=stereo[a{i}]")
            labels += f"[a{i}]"
    parts.append(f"{labels}concat=n={len(inputs)}:v=1:a={int(audio)}[v]" + ("[a]" if audio else ""))
    cmd += ["-filter_complex", ";".join(parts), "-map", "[v]"]
    if audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", args.vcodec, "-crf", str(args.crf), "-preset", args.preset,
            "-movflags", "+faststart", output]
    subprocess.run(cmd, check=True)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found on PATH")
    inputs, output = resolve_inputs(args)

    print("Concatenating:")
    for f in inputs:
        print(f"  {f}")
    print(f"-> {output}")

    try:
        if not args.reencode and len({stream_signature(f) for f in inputs}) == 1:
            print("Inputs match: copying streams (no re-encode)")
            concat_copy(inputs, output)
        else:
            if not args.reencode:
                print("Inputs differ in format: re-encoding")
            concat_reencode(inputs, output, args)
    except subprocess.CalledProcessError as e:
        sys.exit(f"ffmpeg failed (exit {e.returncode})")
    print(f"Done: {output}")


if __name__ == "__main__":
    main()
