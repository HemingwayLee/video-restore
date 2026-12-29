# video-restore

Command-line de-mosaic tool built on [Lada](https://codeberg.org/ladaapp/lada), with optional
[SeedVR2-3B](https://github.com/ByteDance-Seed/SeedVR) refinement of the restored regions.

| Mode | Command | What runs |
|------|---------|-----------|
| **Lada only** (default, fast) | `./vrestore in.mp4` | Lada detects mosaics, restores them with BasicVSR++, and blends them back. |
| **Lada + SeedVR2** | `./vrestore in.mp4 --seedvr2` | Same as above. Each restored crop clip also goes through SeedVR2-3B (one-step diffusion video restoration) before blending. **Only the mosaic crops** go through SeedVR2, never the full frame. |

## Tools

| Script | What it does | Needs |
|--------|--------------|-------|
| [`./vrestore`](#vrestore-restore-one-file-or-a-folder) | Restores one video, or every video in a folder. | `.venv` (run `./setup.sh`) |
| [`./vrestore-cuts.sh`](#vrestore-cutssh-restore-every-cut-of-one-video) | Restores every `NAME.cutN.mp4` of one video. Splits big files and joins them back afterwards. | `.venv`, ffmpeg |
| [`./vconcat`](#vconcat-join-videos) | Joins two or more videos into one. | ffmpeg only |
| [ffmpeg](#converting-avi-and-other-formats-to-mp4) | Converts `.avi` and other formats to `.mp4` before restoring. | ffmpeg only |

A typical run for a video that comes in several cuts:

```bash
./vrestore-cuts.sh MIMK-118          # MIMK-118.cut1.mp4 .. cut3.mp4 -> MIMK-118.cutN.restored.mp4
./vconcat --name MIMK-118 -n 3       # cut1..cut3 restored -> MIMK-118.restored.mp4
```

A single `.avi` file: convert it to MP4 first (see
[Converting AVI](#converting-avi-and-other-formats-to-mp4)), then restore it.

```bash
ffmpeg -fflags +genpts -i SAMA-991.avi -c copy -movflags +faststart SAMA-991.cut1.mp4
./vrestore-cuts.sh SAMA-991          # -> SAMA-991.cut1.restored.mp4
```

## Setup

Requires macOS (Apple Silicon, MPS) or Linux (NVIDIA CUDA). `setup.sh` installs any missing
`ffmpeg`, `uv`, or `git` with Homebrew. It creates `.venv` (Python 3.12), installs pinned Lada
(and SeedVR2) revisions into `vendor/`, and downloads checksum-verified weights into `models/`.

```bash
./setup.sh                 # Lada only (~200 MB of weights)
./setup.sh --with-seedvr2  # + SeedVR2 code, deps and 3B fp16 weights (~7 GB)
```

## vrestore: restore one file or a folder

```bash
./vrestore movie.mp4                              # -> movie.restored.mp4 (next to the input)
./vrestore movie.mp4 -o out.mp4                   # explicit output file
./vrestore movie.mp4 --detection-model v4-accurate
./vrestore videos/ -o restored/                   # every video in videos/ -> restored/
./vrestore movie.mp4 --encoder libx265 --encoder-options "-crf 26 -preset medium"

./vrestore movie.mp4 --seedvr2                    # -> movie.restored-seedvr2.mp4
./vrestore movie.mp4 --seedvr2 --seedvr2-scale 2 --seedvr2-batch-size 33
./vrestore --help                                 # all options
```

`vrestore` takes **one** input: a file or a folder. With a folder, it restores every video file
in it (not subfolders), including any `*.restored.mp4` already there, so point it at a folder
that holds only the sources. To restore cuts that sit among other files, use
[`vrestore-cuts.sh`](#vrestore-cutssh-restore-every-cut-of-one-video).

### Output

| Option | Default | Meaning |
|--------|---------|---------|
| `-o`, `--output` | next to the input | Output file, or output folder (created if missing). |
| `--output-pattern` | `{orig_file_name}.restored.mp4` (`.restored-seedvr2.mp4` with `--seedvr2`) | Output file name; must contain `{orig_file_name}`. |
| `--temp-dir` | system temp folder | Where the video is written while it is being encoded. Needs free space about the size of the output. |

### Encoding

| Option | Default | Meaning |
|--------|---------|---------|
| `--encoding-preset` | HEVC on the Apple GPU (macOS), NVENC (NVIDIA) | One of Lada's presets; list them with `--list-encoding-presets`. |
| `--encoder` | none | A raw ffmpeg encoder, e.g. `libx265` or `libx264`. Overrides the preset. |
| `--encoder-options` | none | Options for `--encoder`, in quotes, e.g. `"-crf 26 -preset medium"`. Lower `-crf` = better quality and bigger files. |

`--encoder libx265 --encoder-options "-crf 26 -preset medium"` gives much smaller files than the
GPU preset, but encodes on the CPU and is slower.

### Lada

| Option | Default | Meaning |
|--------|---------|---------|
| `--detection-model` | `v4-fast` | Mosaic detector: `v4-fast`, `v4-accurate` (finds more, slower), or a path. |
| `--restoration-model` | `basicvsrpp-v1.2` | Restoration model name or path. |
| `--max-clip-length` | `180` | Max frames per mosaic clip. Higher = smoother over time, more memory. Lower it (90 or 60) if runs are killed for memory. |
| `--detect-face-mosaics` | off | Leave pixelated faces alone. |
| `--device` | auto (`cuda:0` / `mps` / `cpu`) | Torch device; list them with `--list-devices`. |
| `--fp16` / `--no-fp16` | auto | Half precision. |

### SeedVR2 (with `--seedvr2`)

* `--seedvr2-scale auto|1|2|3|4`: Lada restores crops at 256 px. SeedVR2 refines them at
  256×scale px, and the result is scaled back to the original crop size. `auto` picks the
  smallest scale that covers the original crop size (minimum 2), capped by `--seedvr2-max-res`
  (default 1024).
* `--seedvr2-batch-size`: frames per diffusion batch (4n+1). Larger values give better
  temporal consistency but use more memory. Default 21.
* `--seedvr2-vae-tile 512`: tiled VAE encode/decode, which lowers peak memory for large crops
  (the VAE decode is the memory peak). On macOS, MPS allocations are capped at Metal's
  recommended working set, so running out of memory raises an error instead of exhausting
  the machine. Set `PYTORCH_MPS_HIGH_WATERMARK_RATIO` to override the cap.
* `--seedvr2-model`: a smaller 3B variant such as `seedvr2_ema_3b-Q8_0.gguf` uses less memory.
  The fp8 variant needs CUDA.
* `--seedvr2-color-correction` (default `lab`), `--seedvr2-seed` (default 42),
  `--seedvr2-blocks-to-swap N` (CUDA only: offload N blocks to the CPU to save VRAM),
  `--seedvr2-debug` (verbose logging), `--seedvr2-download` (download the weights and exit).

## vrestore-cuts.sh: restore every cut of one video

```bash
./vrestore-cuts.sh MIMK-118                       # every MIMK-118.cut*.mp4 in the current folder
./vrestore-cuts.sh --max-size 300 MIMK-118        # split anything over 300 MB instead of 350 MB
./vrestore-cuts.sh MIMK-118 --detection-model v4-accurate   # extra options go to vrestore
```

Run it from the folder that holds the cuts. For each `NAME.cutN.mp4` it runs

```bash
./vrestore NAME.cutN.mp4 -o NAME.cutN.restored.mp4 --encoder libx265 --encoder-options "-crf 26 -preset medium"
```

plus any options given after `NAME`. `--max-size` must come **before** `NAME`.

* **Skips** a cut whose `NAME.cutN.restored.mp4` already exists, and reports restored cuts
  whose source `NAME.cutN.mp4` is no longer in the folder. Files named `*.restored*` are never
  used as input. If there is nothing to restore, it says so and exits normally.
* **Big cuts are split.** A cut over `--max-size` MB (default **350**; 1 MB = 1,000,000 bytes,
  as Finder counts) is split into about size ÷ max-size parts of equal length, without
  re-encoding. Each part is restored on its own and the restored parts are joined with
  `vconcat` into `NAME.cutN.restored.mp4`. This keeps memory use down on long videos. Splits land
  on keyframes, so part sizes are approximate. Lada starts fresh at each split point, so the
  restored region can change slightly right at a join.
* **Safe to rerun.** Outputs are written as `*.partial.mp4` and renamed only when finished, so an
  interrupted file never counts as done. Parts live in `.vrestore-parts/NAME.cutN/` and are
  deleted once the cut is joined; after a failure they are kept, and rerunning the same command
  skips the parts already restored.
* **Keeps going.** If a cut fails, the other cuts still run. The failed ones are listed at the
  end and the script exits with an error.

## vconcat: join videos

`vconcat` joins two or more videos in order. It needs only `ffmpeg` and does not use the virtualenv.

```bash
./vconcat VEC-344.cut1.restored.mp4 VEC-344.cut2.restored.mp4 -o VEC-344.mp4   # list the files
./vconcat --name VEC-344 -n 2                     # VEC-344.cut1/cut2.restored.mp4 -> VEC-344.restored.mp4
./vconcat --name VEC-344 -n 3 --start 2           # cut2..cut4
./vconcat --name VEC-344 -n 4 --pattern '{name}.cut{i}.mp4' -o VEC-344.mp4    # join the sources instead
```

| Option | Default | Meaning |
|--------|---------|---------|
| `inputs` | | The files to join, in order (2 or more). Needs `-o`. |
| `--name` | | Base name to build the input names from, instead of listing files. |
| `-n`, `--count` | | With `--name`: how many cuts to join. With a file list: optional check that the count matches. |
| `--start` | `1` | With `--name`: first cut number. |
| `--pattern` | `{name}.cut{i}.restored.mp4` | With `--name`: input file name pattern. |
| `-d`, `--dir` | `.` | With `--name`: folder holding the inputs (the output goes there too). |
| `-o`, `--output` | `{name}.restored.mp4` with `--name` | Output file. |
| `-y`, `--overwrite` | off | Overwrite an existing output. |
| `--reencode` | off | Always re-encode, even if the streams could be copied. |
| `--vcodec`, `--crf`, `--preset` | `libx264`, `18`, `medium` | Encoder settings when re-encoding. |

If all inputs have the same codecs, size, frame rate and audio format, the streams are copied
(fast and lossless). Restored cuts of one video normally match. Otherwise, or with `--reencode`,
every input is scaled to the first one's size and frame rate and re-encoded.

## Converting AVI (and other formats) to MP4

`vrestore-cuts.sh` only picks up `.mp4` files, so convert other formats first with ffmpeg. Check
what the file contains:

```bash
ffprobe -v error -show_entries stream=codec_type,codec_name -of csv=p=0 in.avi
```

**H.264 (or HEVC) video with AAC audio: remux.** The streams are copied into an MP4, which takes
seconds and loses no quality. `-fflags +genpts` rebuilds timestamps, which AVI files often lack.

```bash
ffmpeg -fflags +genpts -i in.avi -c copy -movflags +faststart out.mp4
```

**Anything else (Xvid, DivX, MPEG-4 Part 2, MP3 audio, …): re-encode.** Slower, and slightly lossy.

```bash
ffmpeg -i in.avi -c:v libx264 -crf 18 -preset medium -c:a aac -b:a 192k -movflags +faststart out.mp4
```

If only the audio is MP3 and the video is H.264, keep the video and convert just the audio:
`-c:v copy -c:a aac -b:a 192k`. To use the result with `vrestore-cuts.sh`, name it
`NAME.cut1.mp4`.

## Troubleshooting

**`resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown`.**
This warning means the process stopped without cleaning up, usually because it was killed. With
big videos that is most often macOS killing it for running out of memory (look for
`zsh: killed`, or exit code 137). If the output is complete and the exit code was 0, ignore it.
Otherwise use `vrestore-cuts.sh` (which splits big files), lower `--max-size`, lower
`--max-clip-length`, or with SeedVR2 use a smaller `--seedvr2-batch-size` and `--seedvr2-vae-tile 512`.

**The restored video goes black or still partway through, but the audio continues.** Check the
source: its video track may be shorter than its audio, which happens with incomplete stream
downloads. `vrestore` cannot restore frames that are not in the file.

```bash
ffprobe -v error -show_entries stream=codec_type,duration -of csv=p=0 in.mp4   # lengths should match
```

**HEVC MP4 will not open in QuickTime.** `vrestore` and `vconcat` tag HEVC as `hvc1` so Apple
players accept it. For a file made elsewhere: `ffmpeg -i in.mp4 -c copy -tag:v hvc1 out.mp4`.

## How the SeedVR2 hook works

Lada's `FrameRestorer` cuts each tracked mosaic into a clip of 256×256 crops (resized and
padded), restores the clip, then un-pads, resizes and mask-blends each crop back into the
frame. `SeedVR2FrameRestorer` (`video_restore/seedvr2_refiner.py`) overrides `_restore_clip`:

1. Lada BasicVSR++ restores the clip at 256 px.
2. SeedVR2 upscales and refines the restored clip to 256·s px, where s is an integer.
3. The clip's masks are resized (nearest) and its padding is multiplied by s.

Lada's own `_restore_frame` then crops out the padding, resizes to the original box and
feathers the result back in. Nothing outside the mosaic boxes is touched.

## Test

```bash
.venv/bin/python tests/test_seedvr2_hook.py   # synthetic clip through Lada + SeedVR2 + blend
```
