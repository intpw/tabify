"""YouTube audio -> note transcription -> guitar tab.

Pipeline:
  1. download_audio  - grab the video's audio with yt-dlp (needs ffmpeg)
  2. audio_to_notes  - run Spotify's Basic Pitch model to detect notes
  3. _skyline_melody - reduce the polyphonic notes to one melody line
  4. _build_columns / _render - lay the melody out as an ASCII tab
"""
import glob
import os
import shutil
import tempfile

import yt_dlp
from yt_dlp.utils import download_range_func

# --- configuration ----------------------------------------------------
MAX_SECONDS = 180        # only the first N seconds of the video are used
TIME_STEP = 0.22         # seconds of music represented by one tab column
MAX_GAP_COLS = 6         # cap on blank columns inserted for long pauses
COLS_PER_STAVE = 24      # columns before the tab wraps onto a new stave
MAX_FRET = 22

# standard tuning: string 1 (high e) down to string 6 (low E)
TUNING = [64, 59, 55, 50, 45, 40]
STRING_LABELS = ['e', 'B', 'G', 'D', 'A', 'E']
LOW_PITCH = min(TUNING)               # 40  (low E, open)
HIGH_PITCH = max(TUNING) + MAX_FRET   # 86  (high e, 22nd fret)


def _find_ffmpeg():
    """Return the folder containing ffmpeg, or None if it cannot be found.

    Checks PATH first, then winget's install folders - winget does not
    refresh PATH for already-running processes, so a fresh ffmpeg install
    is often invisible on PATH until the shell is restarted.
    """
    on_path = shutil.which('ffmpeg')
    if on_path:
        return os.path.dirname(on_path)

    local = os.environ.get('LOCALAPPDATA', '')
    if local:
        packages = os.path.join(local, 'Microsoft', 'WinGet', 'Packages')
        matches = glob.glob(
            os.path.join(packages, '*FFmpeg*', '**', 'ffmpeg.exe'), recursive=True)
        if matches:
            return os.path.dirname(matches[0])
        links = os.path.join(local, 'Microsoft', 'WinGet', 'Links')
        if os.path.isfile(os.path.join(links, 'ffmpeg.exe')):
            return links
    return None


def _ensure_ffmpeg():
    """Locate ffmpeg and put its folder on PATH for this process.

    yt-dlp's partial-download check finds ffmpeg only via PATH - it ignores
    the ffmpeg_location option - so the folder must be on PATH itself.
    """
    ffmpeg_dir = _find_ffmpeg()
    if ffmpeg_dir is None:
        raise RuntimeError(
            'ffmpeg was not found. Install it with:  winget install Gyan.FFmpeg')
    if ffmpeg_dir not in os.environ.get('PATH', ''):
        os.environ['PATH'] = ffmpeg_dir + os.pathsep + os.environ.get('PATH', '')
    return ffmpeg_dir


def download_audio(url, dest_dir):
    """Download the first MAX_SECONDS of a YouTube video as a .wav file."""
    ffmpeg_dir = _ensure_ffmpeg()

    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(dest_dir, 'audio.%(ext)s'),
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'ffmpeg_location': ffmpeg_dir,
        'download_ranges': download_range_func(None, [(0, MAX_SECONDS)]),
        'force_keyframes_at_cuts': True,
        'postprocessors': [{'key': 'FFmpegExtractAudio', 'preferredcodec': 'wav'}],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    wav_files = glob.glob(os.path.join(dest_dir, '*.wav'))
    if not wav_files:
        raise RuntimeError('audio extraction failed.')
    return wav_files[0], info.get('title', 'Unknown title')


def audio_to_notes(audio_path):
    """Run Basic Pitch and return raw note events.

    Each event is (start_s, end_s, pitch_midi, amplitude, pitch_bends).
    """
    from basic_pitch.inference import predict  # heavy import kept lazy

    _, _, note_events = predict(audio_path)
    return note_events


def _skyline_melody(note_events):
    """Collapse polyphonic note events into a single melody line.

    Notes starting at nearly the same time are treated as a chord; the
    highest-pitched one is kept (the classic 'skyline' melody heuristic).
    """
    notes = [(start, pitch, amp)
             for (start, end, pitch, amp, *_) in note_events
             if end - start >= 0.06]
    notes.sort(key=lambda n: n[0])

    melody = []
    i = 0
    while i < len(notes):
        j = i
        while j < len(notes) and notes[j][0] - notes[i][0] <= 0.09:
            j += 1
        start, pitch, _ = max(notes[i:j], key=lambda n: (n[1], n[2]))
        melody.append((start, pitch))
        i = j
    return melody


def _fit_to_range(pitch):
    """Shift a pitch by octaves until it lands within the guitar's range."""
    while pitch < LOW_PITCH:
        pitch += 12
    while pitch > HIGH_PITCH:
        pitch -= 12
    return pitch


def _choose_position(pitch, last_fret):
    """Pick a (string, fret) for a pitch, favouring low frets near the hand."""
    best = None
    for string_idx, open_pitch in enumerate(TUNING):
        fret = pitch - open_pitch
        if 0 <= fret <= MAX_FRET:
            cost = fret + 0.7 * abs(fret - last_fret)
            if best is None or cost < best[0]:
                best = (cost, string_idx, fret)
    return best[1], best[2]


def _build_columns(melody):
    """Turn the melody into tab columns, one list of 6 string slots each."""
    columns = []
    last_fret = 0
    prev_time = None
    for time_s, pitch in melody:
        string_idx, fret = _choose_position(_fit_to_range(pitch), last_fret)
        last_fret = fret

        if prev_time is not None:
            gap = time_s - prev_time
            spacers = min(max(round(gap / TIME_STEP) - 1, 0), MAX_GAP_COLS)
            for _ in range(spacers):
                columns.append([None] * 6)

        column = [None] * 6
        column[string_idx] = fret
        columns.append(column)
        prev_time = time_s
    return columns


def _render(columns):
    """Render tab columns as wrapped ASCII staves."""
    if not columns:
        return 'No notes were detected - try a clearer or simpler song.'

    cell = 3  # characters per column: fits a two-digit fret plus a dash
    staves = []
    for start in range(0, len(columns), COLS_PER_STAVE):
        chunk = columns[start:start + COLS_PER_STAVE]
        lines = []
        for s in range(6):
            cells = []
            for column in chunk:
                fret = column[s]
                if fret is None:
                    cells.append('-' * cell)
                else:
                    text = str(fret)
                    cells.append(text + '-' * (cell - len(text)))
            lines.append('{}|{}|'.format(STRING_LABELS[s], ''.join(cells)))
        staves.append('\n'.join(lines))
    return '\n\n'.join(staves)


def generate_tab(url):
    """Full pipeline: YouTube URL -> {title, tab, note_count}."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_path, title = download_audio(url, tmp_dir)
        note_events = audio_to_notes(audio_path)

    melody = _skyline_melody(note_events)
    tab = _render(_build_columns(melody))
    return {'title': title, 'tab': tab, 'note_count': len(melody)}
