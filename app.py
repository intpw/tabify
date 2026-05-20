"""Tabify - turn a YouTube URL into a play-along guitar tab.

Run (Python 3.11 or 3.12 - numba has no 3.13/3.14 build):
    pip install -r requirements.txt
    pip install --no-deps basic-pitch==0.4.0
    python app.py
Then open http://localhost:5000 in a browser.
"""
import re

from flask import Flask, jsonify, render_template, request

from tab_engine import generate_tab

app = Flask(__name__)

YOUTUBE_URL = re.compile(
    r'^(https?://)?(www\.|m\.|music\.)?'
    r'(youtube\.com/(watch\?v=|shorts/|live/|embed/)|youtu\.be/)'
    r'[\w\-]{6,}',
    re.IGNORECASE,
)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/transcribe', methods=['POST'])
def transcribe():
    data = request.get_json(silent=True) or {}
    url = (data.get('url') or '').strip()

    if not YOUTUBE_URL.match(url):
        return jsonify({'error': 'Please paste a valid YouTube link.'}), 400

    try:
        result = generate_tab(url)
    except Exception as exc:  # surface a readable message to the browser
        return jsonify({'error': 'Could not generate a tab: {}'.format(exc)}), 500

    return jsonify(result)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True, threaded=True)
