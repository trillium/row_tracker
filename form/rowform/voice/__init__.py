"""A kept row's sound, rebuilt from the Talon and Handy recordings of the same microphone on the MacBook.

Two computers, two clocks: the recordings are placed on the MacBook's (place), moved onto the hub's by the
offset measured at each copy (gather), checked against the PM5's strokes (strokefit) and mixed under the
kept video (mix). Everything lands in sessions/voice/<row>/, which git ignores: it holds what was said.
Nothing is posted, and the video never leaves the hub's computer.
"""

from __future__ import annotations

FOLDER = "voice"
HOST = "m1studio1"  # the only computer this runs on: it holds the video and the strokes
SOURCE = "macbook"  # its name on the tailnet, for ssh


class VoiceError(RuntimeError):
    """Why no sound can be rebuilt, in words for the person who asked."""
