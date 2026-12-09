"""ZONOS3-Mini native HTTP adapter; the private CUDA server lives with this process."""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

from radio_drama_tts_container import (
    finish_line_work, prepare_line_work, remove_line_work, run_in_thread, run_server,
)

SAMPLE_RATE = 44100
PREFIX = re.compile(r'^\s*(?:\[([^\[\]]*)\]|\(([^()]*)\))\s*(.*)$', re.DOTALL)
MOODS = {'valence', 'arousal', 'dominance', 'loudness', 'tempo', 'clarity', 'articulation'}


def split_controls(text):
    """None means retain; any mapping, including {}, replaces the speaker's state."""
    match = PREFIX.match(text)
    if not match:
        return None, text
    controls = {}
    instruction = match[1] if match[1] is not None else match[2]
    for entry in re.split(r'[,;\s]+', instruction.strip()):
        if not entry:
            continue
        parts = re.split(r'[:=]', entry)
        if len(parts) != 2:
            raise ValueError(f'Expected control=dose, got {entry!r}')
        name, dose = parts
        if name in MOODS:
            name = 'mood.' + name
        if '.' not in name:
            raise ValueError(f'Use a qualified control name (for example emotions.{name})')
        value = float(dose)
        if not math.isfinite(value):
            raise ValueError('Control doses must be finite')
        controls[name] = value
    return controls, match[3].strip()


class Zonos3Engine:
    def __init__(self):
        self.process = None
        self.url = 'http://127.0.0.1:1919'

    def api(self, route, payload=None, *, timeout=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.url + route, data=data,
                                         headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=timeout if timeout is not None else float(os.getenv('ZONOS3_REQUEST_TIMEOUT', '600'))) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise RuntimeError(f'ZONOS3 {route}: {error.code}: {error.read().decode(errors="replace")}') from error

    def start(self):
        # The launch script sources the upstream exact-kernel environment, but does
        # not call uv at runtime: inference must never resolve/download packages.
        self.process = subprocess.Popen(['bash', '/opt/zonos3-launch.sh'],
                                        stdout=sys.stderr, stderr=sys.stderr,
                                        start_new_session=True)
        deadline = time.monotonic() + float(os.getenv('ZONOS3_STARTUP_TIMEOUT', '1200'))
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f'ZONOS3 server exited with {self.process.returncode}')
            try:
                health = json.loads(self.api('/v2/health', timeout=5))
                if health.get('status') == 'ok':
                    # Verify steering is actually available before advertising readiness.
                    self.api('/v2/controls')
                    return
            except (OSError, RuntimeError):
                time.sleep(1)
        raise TimeoutError('ZONOS3 server readiness timed out')

    def close(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=20)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
            self.process = None

    def render(self, requests):
        outputs, work = prepare_line_work(requests)
        states = {}
        references = {}
        jobs = []
        try:
            for item in work:
                request = requests[item.request_index]
                parameters = request.get('parameters') or {}
                if not isinstance(parameters, dict):
                    raise ValueError('parameters must be a mapping')
                unknown = parameters.keys() - {'raw'}
                if unknown:
                    raise ValueError(f'Unknown ZONOS3 parameters: {sorted(unknown)}')
                speaker = item.line['speaker']
                key = (item.request_index, str(speaker.get('authored_name', speaker['voice_path'])))
                controls, text = split_controls(str(item.line['spoken_text']))
                if controls is not None:
                    states[key] = controls
                path = str(speaker['voice_path'])
                if path not in references:
                    references[path] = base64.b64encode(Path(path).read_bytes()).decode('ascii')
                payload = {
                    'text': text, 'stream': False, 'format': 'wav',
                    'speaker_mode': 'reference' if 'raw' in parameters else 'embedding',
                    'speaker_audio_base64': references[path],
                    'speaker_audio_name': Path(path).name,
                    'controls': states.get(key, {}),
                    'language': os.getenv('ZONOS3_LANGUAGE', 'en_us'),
                }
                # A controls-only line updates state without asking the model to speak it.
                if text:
                    jobs.append((item.path, payload))
                else:
                    import wave
                    with wave.open(str(item.path), 'wb') as output:
                        output.setnchannels(1)
                        output.setsampwidth(2)
                        output.setframerate(SAMPLE_RATE)
                        output.writeframes(b'')
            # Upstream TTSDecodeManager.schedule_next_batch groups running
            # requests: concurrent HTTP calls retain its continuous batching.
            from concurrent.futures import ThreadPoolExecutor
            concurrency = int(os.getenv('ZONOS3_CONCURRENCY', '2'))
            if concurrency < 1:
                raise ValueError('ZONOS3_CONCURRENCY must be positive')
            def generate(job):
                path, payload = job
                path.write_bytes(self.api('/v2/generate', payload))
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(generate, jobs))
            return finish_line_work(outputs, work, requests, sample_rate=SAMPLE_RATE)
        finally:
            remove_line_work(work)

    async def render_batch(self, requests):
        return await run_in_thread(self.render, requests)


def main():
    engine = Zonos3Engine()
    try:
        engine.start()
        run_server(engine.render_batch, capabilities={'engine_parameters'})
    finally:
        engine.close()


if __name__ == '__main__':
    main()
