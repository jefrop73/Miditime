#!/usr/bin/env python3
"""
Image to MIDI Generator

Converts image files into MIDI music by mapping visual properties to musical
parameters:
  - X position  → time (left = early, right = late)
  - Y position  → pitch (bottom = low, top = high)
  - Brightness  → note velocity (brighter = louder)
  - RGB channels → optional separate MIDI tracks per colour channel
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import mido
from mido import MidiFile, MidiTrack, Message

# ── Musical scales (semitone intervals within one octave) ──────────────────────

SCALES = {
    "chromatic":   list(range(12)),
    "major":       [0, 2, 4, 5, 7, 9, 11],
    "minor":       [0, 2, 3, 5, 7, 8, 10],
    "pentatonic":  [0, 2, 4, 7, 9],
    "blues":       [0, 3, 5, 6, 7, 10],
    "dorian":      [0, 2, 3, 5, 7, 9, 10],
    "phrygian":    [0, 1, 3, 5, 7, 8, 10],
    "lydian":      [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":  [0, 2, 4, 5, 7, 9, 10],
}

# General MIDI program numbers (0-indexed)
INSTRUMENTS = {
    "piano":   0,
    "guitar":  25,
    "bass":    32,
    "strings": 48,
    "choir":   52,
    "organ":   16,
    "flute":   73,
    "pad":     88,
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def snap_to_scale(note: int, scale_intervals: list[int], root: int) -> int:
    """Return the nearest in-scale MIDI note number to *note*."""
    semitone = (note - root) % 12
    nearest_interval = min(
        scale_intervals,
        key=lambda x: min(abs(x - semitone), abs(x - semitone + 12), abs(x - semitone - 12)),
    )
    octave = (note - root) // 12
    return root + octave * 12 + nearest_interval


def perceptual_brightness(r: float, g: float, b: float) -> float:
    """Return perceptual brightness in [0, 255] using the Rec. 601 luma formula."""
    return 0.299 * r + 0.587 * g + 0.114 * b


def load_image(image_path: str, columns: int, rows: int) -> np.ndarray:
    """Load *image_path*, resize to (columns × rows), return float32 RGBA array."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((columns, rows), Image.LANCZOS)
    # shape: (rows, columns, 3), values 0-255
    pixels = np.array(img, dtype=np.float32)
    # Flip vertically so the bottom of the image maps to low pitches
    return np.flipud(pixels)


def build_events(
    channel_data: np.ndarray,
    rows: int,
    columns: int,
    note_ticks: int,
    scale_intervals: list[int],
    root_note: int,
    min_note: int,
    max_note: int,
    brightness_threshold: float,
    velocity_scale: float,
    channel: int,
) -> list[tuple[int, str, int, int]]:
    """
    Scan *channel_data* (shape rows×columns, values 0-255) and return a list of
    absolute-tick MIDI events: (tick, 'note_on'|'note_off', note, velocity).
    """
    events: list[tuple[int, str, int, int]] = []

    for col in range(columns):
        col_start = col * note_ticks
        col_end = col_start + note_ticks

        for row in range(rows):
            brightness = float(channel_data[row, col])
            if brightness <= brightness_threshold:
                continue

            # Map row index to a MIDI note in [min_note, max_note]
            note_fraction = row / max(rows - 1, 1)
            raw_note = int(min_note + note_fraction * (max_note - min_note))
            note = snap_to_scale(raw_note, scale_intervals, root_note)
            note = max(0, min(127, note))

            # Map brightness to velocity
            velocity = int((brightness / 255.0) * 127 * velocity_scale)
            velocity = max(1, min(127, velocity))

            events.append((col_start, "note_on",  note, velocity))
            events.append((col_end,   "note_off", note, velocity))

    # Sort by tick; note_offs before note_ons at the same tick to avoid stuck notes
    events.sort(key=lambda e: (e[0], 0 if e[1] == "note_off" else 1))
    return events


def events_to_track(
    events: list[tuple[int, str, int, int]],
    channel: int,
    program: int,
    tempo: int,
    end_padding_ticks: int,
) -> MidiTrack:
    """Convert absolute-tick events into a MidiTrack with delta-time messages."""
    track = MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    track.append(Message("program_change", program=program, channel=channel, time=0))

    prev_tick = 0
    for abs_tick, msg_type, note, velocity in events:
        delta = abs_tick - prev_tick
        if msg_type == "note_on":
            track.append(Message("note_on",  note=note, velocity=velocity, channel=channel, time=delta))
        else:
            track.append(Message("note_off", note=note, velocity=0,        channel=channel, time=delta))
        prev_tick = abs_tick

    track.append(mido.MetaMessage("end_of_track", time=end_padding_ticks))
    return track


# ── Core conversion ────────────────────────────────────────────────────────────

def image_to_midi(
    image_path: str,
    output_path: str | None = None,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
    note_duration: float = 0.5,
    columns: int = 64,
    rows: int = 32,
    brightness_threshold: float = 30.0,
    scale: str = "pentatonic",
    root_note: int = 60,
    min_note: int = 48,
    max_note: int = 84,
    instrument: int = 0,
    use_color_channels: bool = False,
    velocity_scale: float = 1.0,
) -> Path:
    """
    Convert *image_path* to a MIDI file and save it.

    Returns the output Path.
    """
    tempo = int(60_000_000 / bpm)                    # µs per beat
    note_ticks = int(ticks_per_beat * note_duration)  # ticks per grid cell

    pixels = load_image(image_path, columns, rows)   # (rows, cols, 3) float32

    scale_intervals = SCALES.get(scale, SCALES["pentatonic"])

    if use_color_channels:
        # Three channels: R, G, B → separate MIDI channels with varied programs
        channels = [
            (pixels[:, :, 0], 0, instrument,              "Red"),
            (pixels[:, :, 1], 1, (instrument + 8)  % 128, "Green"),
            (pixels[:, :, 2], 2, (instrument + 16) % 128, "Blue"),
        ]
    else:
        # Single channel: perceptual brightness
        brightness = np.vectorize(perceptual_brightness)(
            pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
        )
        channels = [(brightness, 0, instrument, "Brightness")]

    mid = MidiFile(ticks_per_beat=ticks_per_beat)

    for channel_data, channel, program, label in channels:
        events = build_events(
            channel_data=channel_data,
            rows=rows,
            columns=columns,
            note_ticks=note_ticks,
            scale_intervals=scale_intervals,
            root_note=root_note,
            min_note=min_note,
            max_note=max_note,
            brightness_threshold=brightness_threshold,
            velocity_scale=velocity_scale,
            channel=channel,
        )
        track = events_to_track(
            events=events,
            channel=channel,
            program=program,
            tempo=tempo,
            end_padding_ticks=note_ticks,
        )
        mid.tracks.append(track)
        note_count = sum(1 for e in events if e[1] == "note_on")
        print(f"  [{label}] channel={channel}  program={program}  notes={note_count}")

    if output_path is None:
        out = Path(image_path).with_suffix(".mid")
    else:
        out = Path(output_path)

    mid.save(str(out))
    return out


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image_to_midi",
        description="Convert an image file to a MIDI file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
How it works
------------
The image is resampled to a grid of COLUMNS × ROWS cells.
  Columns  → time steps (left to right)
  Rows     → pitch bands (bottom = low pitch, top = high pitch)
Each cell's brightness determines whether a note plays and at what velocity.

Scale names
-----------
  chromatic, major, minor, pentatonic (default), blues,
  dorian, phrygian, lydian, mixolydian

Examples
--------
  %(prog)s photo.png
  %(prog)s photo.jpg -o song.mid --scale blues --bpm 90
  %(prog)s artwork.png --columns 128 --rows 48 --color-channels
  %(prog)s image.png --scale minor --root 57 --instrument 48
        """,
    )
    parser.add_argument("image", help="Path to the input image (PNG, JPG, BMP, …)")
    parser.add_argument("-o", "--output", metavar="FILE",
                        help="Output .mid path (default: <image>.mid)")
    parser.add_argument("--bpm", type=float, default=120.0,
                        help="Tempo in beats per minute (default: 120)")
    parser.add_argument("--note-duration", type=float, default=0.5, metavar="BEATS",
                        help="Duration of each note in beats (default: 0.5)")
    parser.add_argument("--columns", type=int, default=64,
                        help="Grid columns = number of time steps (default: 64)")
    parser.add_argument("--rows", type=int, default=32,
                        help="Grid rows = number of pitch bands (default: 32)")
    parser.add_argument("--scale", choices=sorted(SCALES), default="pentatonic",
                        help="Musical scale (default: pentatonic)")
    parser.add_argument("--root", type=int, default=60, metavar="MIDI_NOTE",
                        help="Root/tonic note 0-127 (default: 60 = C4)")
    parser.add_argument("--min-note", type=int, default=48, metavar="MIDI_NOTE",
                        help="Lowest MIDI note (default: 48 = C3)")
    parser.add_argument("--max-note", type=int, default=84, metavar="MIDI_NOTE",
                        help="Highest MIDI note (default: 84 = C6)")
    parser.add_argument("--threshold", type=float, default=30.0, metavar="0-255",
                        help="Minimum brightness to trigger a note (default: 30)")
    parser.add_argument("--instrument", type=int, default=0, metavar="0-127",
                        help="General MIDI program number (default: 0 = Acoustic Grand Piano)")
    parser.add_argument("--velocity-scale", type=float, default=1.0,
                        help="Velocity multiplier, e.g. 0.5 for quieter (default: 1.0)")
    parser.add_argument("--color-channels", action="store_true",
                        help="Map R, G, B channels to separate MIDI tracks")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        parser.error(f"Image file not found: {args.image}")

    if not (0 <= args.root <= 127):
        parser.error("--root must be in range 0-127")
    if not (0 <= args.min_note <= 127):
        parser.error("--min-note must be in range 0-127")
    if not (0 <= args.max_note <= 127):
        parser.error("--max-note must be in range 0-127")
    if args.min_note >= args.max_note:
        parser.error("--min-note must be less than --max-note")
    if not (0 <= args.instrument <= 127):
        parser.error("--instrument must be in range 0-127")
    if args.bpm <= 0:
        parser.error("--bpm must be positive")

    print(f"Image : {image_path}")
    print(f"Scale : {args.scale}  root={args.root}  range={args.min_note}-{args.max_note}")
    print(f"Grid  : {args.columns} columns × {args.rows} rows")
    print(f"Tempo : {args.bpm} BPM  note-duration={args.note_duration} beats")
    print(f"Mode  : {'RGB color channels' if args.color_channels else 'brightness'}")

    out = image_to_midi(
        image_path=str(image_path),
        output_path=args.output,
        bpm=args.bpm,
        note_duration=args.note_duration,
        columns=args.columns,
        rows=args.rows,
        brightness_threshold=args.threshold,
        scale=args.scale,
        root_note=args.root,
        min_note=args.min_note,
        max_note=args.max_note,
        instrument=args.instrument,
        use_color_channels=args.color_channels,
        velocity_scale=args.velocity_scale,
    )

    print(f"\nSaved : {out}")


if __name__ == "__main__":
    main()
