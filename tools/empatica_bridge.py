#!/usr/bin/env python3
"""Send Empatica EmbracePlus raw data from the study's S3 bucket (or a downloaded copy) to CHAP.

Empatica uploads raw Avro files in 30-minute chunks, so this data usually arrives 30-60 minutes
late, sometimes hours late. Each new file becomes CHAP samples -- skin conductance (EDA), skin
temperature, wrist heartbeats from systolic peaks, and the wear flag -- posted to /api/ingest in
mode "batch": CHAP computes every window, stores every prediction, and records the alerts live data
would have raised as "not delivered" instead of sending them. With --replay-speed the recording is
re-timed to now and posted in mode "demo", as if it were live.

Participant IDs: enrollment names on S3 are typed per session and can identify people, so CHAP
receives an anonymised ID instead: --as W11, or by default "E-" plus a hash of the enrollment name.

  # Who is on S3 today and yesterday, and the command that follows each recording (newest first):
  python3 tools/empatica_bridge.py --list
  python3 tools/empatica_bridge.py --list --date 2026-11-01

  # Pull new files every minute and send them to CHAP:
  python3 tools/empatica_bridge.py --participant 11 --as W11 --poll 60

  # A downloaded copy (same folder layout), once:
  python3 tools/empatica_bridge.py --source local --date 2024-05-16 --participant 11 --as W11

  # Demo: replay 30 minutes of a recording at 4 readings per second as if live:
  python3 tools/empatica_bridge.py --source local --date 2024-05-16 --participant 11 --as W11 \\
      --since 2024-05-16T23:09 --until 2024-05-16T23:39 --replay-speed 4

S3 access uses AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_REGION from the environment or
.env. A CHAP server with logins needs CHAP_TOKEN (a supervisor or that worker's token).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
from statistics import median
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

S3_BUCKET = os.environ.get('EMPATICA_S3_BUCKET', 'empatica-us-east-1-prod-data')
S3_PREFIX = os.environ.get('EMPATICA_S3_PREFIX', 'v2/1324/1/1/participant_data/')
LOCAL_DIR = ROOT / '.local/data/participant_data'
STATE_FILE = ROOT / '.local/empatica_bridge_state.json'
RR_MIN_MS, RR_MAX_MS = 300, 2000
MINUTE_CSVS = 'digital_biomarkers/aggregated_per_minute'
CHUNK_S = 1800  # one raw Avro file per 30 minutes of recording
DEFAULT_URL = 'http://127.0.0.1:8000'
BATCH = 2000    # samples per request


# ---------------------------------------------------------------- sources

class LocalSource:
    """A downloaded copy laid out like the bucket: <date>/<enrollment>-<device>/raw_data/v6/*.avro"""
    def __init__(self, root):
        self.root = Path(root)

    def everything(self, date):
        return sorted(str(p.relative_to(self.root)) for p in (self.root / date).glob('*/**/*') if p.is_file())

    def read(self, key):
        return (self.root / key).read_bytes()

    def read_optional(self, key):
        try:
            return self.read(key)
        except OSError:
            return None


class S3Source:
    def __init__(self, bucket=S3_BUCKET, prefix=S3_PREFIX):
        import boto3
        self.bucket, self.prefix = bucket, prefix
        self.s3 = boto3.client('s3', region_name=os.environ.get('AWS_REGION', 'us-east-1'))

    def everything(self, date):
        keys, token = [], None
        while True:
            args = dict(Bucket=self.bucket, Prefix=f'{self.prefix}{date}/')
            if token:
                args['ContinuationToken'] = token
            response = self.s3.list_objects_v2(**args)
            keys += [o['Key'][len(self.prefix):] for o in response.get('Contents', [])]
            if not response.get('IsTruncated'):
                return sorted(keys)
            token = response['NextContinuationToken']

    def read(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=self.prefix + key)['Body'].read()

    def read_optional(self, key):
        try:
            return self.read(key)
        except self.s3.exceptions.NoSuchKey:
            return None


def is_raw(key):
    return '/raw_data/v6/' in key and key.endswith('.avro')


def raw_keys(source, date):
    return [key for key in source.everything(date) if is_raw(key)]


def enrollment_of(key):
    """'2024-05-16/11-<device>/raw_data/v6/1-1-11_1715818778.avro' -> '11'"""
    return key.split('/')[1].split('-')[0]


def file_start(key):
    match = re.search(r'_(\d+)\.avro$', key)
    return int(match[1]) if match else 0


def anonymous_id(enrollment):
    """Default CHAP ID for an enrollment: stable, but not the enrollment name itself."""
    return 'E-' + hashlib.sha256(f'chap-empatica:{enrollment}'.encode()).hexdigest()[:6].upper()


# ---------------------------------------------------------------- listing

def availability(source, date):
    """{enrollment: (Avro files, per-minute CSV files)} for one UTC date folder."""
    found = {}
    for key in source.everything(date):
        files = found.setdefault(enrollment_of(key), [0, 0])
        files[0] += is_raw(key)
        files[1] += f'/{MINUTE_CSVS}/' in key and key.endswith('.csv')
    return {name: tuple(files) for name, files in sorted(found.items())}


def recordings(source, dates):
    """{enrollment: (first file start, last file start, dates with files)}, newest recording first."""
    found = {}
    for date in dates:
        for key in raw_keys(source, date):
            start, name = file_start(key), enrollment_of(key)
            first, last, days = found.get(name, (start, start, []))
            found[name] = (min(first, start), max(last, start), days + [date] * (date not in days))
    return dict(sorted(found.items(), key=lambda item: -item[1][1]))


def bridge_command(enrollment, first, dates=None, url=DEFAULT_URL):
    """The command that sends one enrollment's recording to CHAP from its first file on.
    Without dates it polls today and yesterday (UTC); with dates it runs once over them."""
    start = datetime.fromtimestamp(first, timezone.utc)
    parts = ['python3', 'tools/empatica_bridge.py', '--participant', enrollment, '--as', anonymous_id(enrollment),
             '--since', f'{start:%Y-%m-%dT%H:%M}']
    if url != DEFAULT_URL:
        parts += ['--url', url]
    for date in dates or []:
        parts += ['--date', date]
    if not dates:
        parts += ['--poll', '60']
    return ' '.join(shlex.quote(part) for part in parts)


def list_recordings(source, dates, explicit_dates=False, url=DEFAULT_URL, now=None):
    """--list output: files per date, then each recording's span and the command that follows it."""
    lines = []
    for date in dates:
        lines.append(date)
        lines += [f'  {name}: {avro} raw Avro, {csvs} per-minute CSV' for name, (avro, csvs) in availability(source, date).items()]
    found = recordings(source, dates)
    if not found:
        return '\n'.join(lines + ['', 'No raw Avro on these dates yet, so there is nothing to send.'])
    now = time.time() if now is None else now
    local = lambda second, form='%b %d %H:%M %Z': datetime.fromtimestamp(second).astimezone().strftime(form)
    lines += ['', f'Recordings, newest first. Each Avro file holds {CHUNK_S // 60} minutes and reaches S3 '
                  '30-60 minutes (sometimes hours) after it ends:']
    for name, (first, last, days) in found.items():
        age = max(0, now - last) / 60
        age = f'{age:.0f} min' if age < 120 else f'{age / 60:.0f} h'
        lines.append(f'  {name}: {local(first)} to about {local(last + CHUNK_S, "%H:%M %Z")} '
                     f'(newest file started {age} ago)')
        lines.append('    ' + bridge_command(name, first, days if explicit_dates else None, url))
    return '\n'.join(lines)


def explain_empty(source, dates, participant):
    """Say why nothing was processed; "no new files" alone reads as if the data did not exist."""
    lines = []
    for date in dates:
        found = availability(source, date)
        if participant and participant not in found:
            others = ', '.join(f'{name} ({avro} Avro)' for name, (avro, _) in found.items()) or 'nobody'
            lines.append(f'{date}: no enrollment named {participant}. On that date: {others}.')
        elif participant and not found[participant][0]:
            lines.append(f'{date}: {participant} has {found[participant][1]} per-minute CSVs but no raw Avro yet. '
                         'Avro uploads can lag by hours; keep polling. Per-minute CSVs cannot feed the 60 s features.')
        elif not found:
            lines.append(f'{date}: nothing on the source for this date.')
        else:
            lines.append(f"{date}: no new files for {participant or 'any enrollment'} (already sent, or outside --since/--until).")
    return '\n'.join(lines)


# ---------------------------------------------------------------- conversion

def _stream(block):
    """(time, value) pairs from an Avro signal block with a start time (us) and sampling rate."""
    if not block or not block.get('values') or not block.get('samplingFrequency'):
        return
    t0, fs = block['timestampStart'] / 1e6, block['samplingFrequency']
    for i, value in enumerate(block['values']):
        yield t0 + i / fs, value


def avro_to_samples(data):
    """CHAP samples from one EmbracePlus v6 Avro file: EDA and temperature as 1-s means (CHAP's wrist
    models work at 1 Hz), and one rr sample per wrist beat interval. Returns (samples, timezone offset)."""
    import fastavro
    seconds, beats, tz = {}, [], 0
    for record in fastavro.reader(io.BytesIO(data)):
        tz = record.get('timezone') or 0
        raw = record['rawData']
        for key, block in (('eda', raw.get('eda')), ('temp', raw.get('temperature'))):
            for t, value in _stream(block):
                seconds.setdefault(int(t), {}).setdefault(key, []).append(value)
        beats += [t / 1e9 for t in (raw.get('systolicPeaks') or {}).get('peaksTimeNanos', [])]
    samples = []
    for second in sorted(seconds):
        for key, values in seconds[second].items():
            samples.append({'stream': key, 't': float(second), key: round(sum(values) / len(values), 5)})
    beats.sort()
    for previous, current in zip(beats, beats[1:]):
        ms = (current - previous) * 1000
        if RR_MIN_MS <= ms <= RR_MAX_MS:
            samples.append({'stream': 'rr', 't': round(current, 3), 'rr_ms': [round(ms, 1)]})
    samples.sort(key=lambda s: s['t'])
    return samples, tz


class WearCheck:
    """Was the device worn? Empatica's per-minute flag where published, else skin temperature (the
    flag can lag the raw files)."""
    def __init__(self, source, min_percent=50, min_temperature_c=27):
        self.source, self.min_percent, self.min_temperature = source, min_percent, min_temperature_c
        self.tables = {}

    def _table(self, key, second):
        """{minute: percent worn} from the wear CSV of this sample's UTC date."""
        day = datetime.fromtimestamp(second, timezone.utc).strftime('%Y-%m-%d')
        folder, stem = key.split('/')[1], Path(key).stem.rsplit('_', 1)[0]
        name = f'{day}/{folder}/{MINUTE_CSVS}/{stem}_{day}_wearing-detection.csv'
        if name not in self.tables:
            table, data = {}, self.source.read_optional(name)
            for row in csv.DictReader(io.StringIO(data.decode())) if data else ():
                value = (row.get('wearing_detection_percentage') or '').strip()
                if value:
                    table[int(row['timestamp_unix']) // 60000] = float(value)
            self.tables[name] = table
        return self.tables[name]

    def worn(self, key, second, minute_temperature):
        percent = self._table(key, second).get(int(second) // 60)
        if percent is not None:
            return percent >= self.min_percent
        return minute_temperature is None or minute_temperature >= self.min_temperature


def wear_samples(key, samples, wear):
    """One wear sample per minute of the file (CHAP drops wrist data from minutes not worn)."""
    temperatures = {}
    for s in samples:
        if s['stream'] == 'temp':
            temperatures.setdefault(int(s['t']) // 60, []).append(s['temp'])
    minutes = sorted({int(s['t']) // 60 for s in samples})
    return [{'stream': 'wear', 't': float(m * 60), 'worn': bool(wear.worn(key, m * 60, median(temperatures[m])
                                                                           if m in temperatures else None))}
            for m in minutes]


# ---------------------------------------------------------------- delivery

class Sender:
    """POSTs batches to CHAP's /api/ingest."""
    def __init__(self, url=DEFAULT_URL, token=None):
        if not re.match(r'^(https://[^/]+|http://(127\.0\.0\.1|localhost)(:\d+)?)/?$', url):
            raise ValueError('--url must be https://..., or http:// on this computer.')
        self.url, self.token = url.rstrip('/'), token

    def __call__(self, pid, samples, mode):
        out = {'windows': [], 'accepted': 0}
        for i in range(0, len(samples), BATCH):
            body = json.dumps({'participant_id': pid, 'samples': samples[i:i + BATCH], 'mode': mode,
                               'source': 'empatica'}, allow_nan=False).encode()
            headers = {'Content-Type': 'application/json'}
            if self.token:
                headers['Authorization'] = f'Bearer {self.token}'
            request = urllib.request.Request(f'{self.url}/api/ingest', data=body, headers=headers, method='POST')
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.load(response)
            out['windows'] += result['windows']
            out['accepted'] += result['accepted']
        return out


class Replay:
    """Re-times a recording to start now and paces it at `speed` recorded seconds per real second."""
    def __init__(self, speed):
        if speed <= 0:
            raise ValueError('Replay speed must be positive.')
        self.speed, self.first = speed, None

    def batches(self, samples):
        """Yields one-second batches of re-timed samples, sleeping to keep pace."""
        if not samples:
            return
        if self.first is None:
            self.first, self.wall, self.origin = samples[0]['t'], time.monotonic(), time.time()
        batch, second = [], None
        for s in samples:
            offset = s['t'] - self.first
            if second is not None and int(offset) != second:
                delay = self.wall + second / self.speed - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                yield batch
                batch = []
            second = int(offset)
            batch.append({**s, 't': round(self.origin + offset, 3)})
        if batch:
            yield batch


def process_file(source, key, send, pid, mode='batch', window=(None, None), sent_until=None, wear=None,
                 replay=None, quiet=False):
    """Send one file's samples (after the last second already sent for this ID). Returns a summary."""
    sent_until = {} if sent_until is None else sent_until
    samples, tz = avro_to_samples(source.read(key))
    lo, hi = window
    samples = [s for s in samples if (lo is None or s['t'] >= lo) and (hi is None or s['t'] <= hi)
               and s['t'] > sent_until.get(pid, -1)]
    if not samples:
        return {'key': key, 'samples': 0, 'windows': 0, 'would_have_alerted': 0, 'not_worn_minutes': 0}
    if wear is not None:
        flags = wear_samples(key, samples, wear)
        samples = sorted(samples + flags, key=lambda s: s['t'])
    not_worn = sum(1 for s in samples if s['stream'] == 'wear' and not s['worn'])
    sent_until[pid] = max(s['t'] for s in samples)
    windows = []
    for batch in (replay.batches(samples) if replay else [samples]):
        windows += send(pid, batch, mode)['windows']
    events = [e for w in windows for e in w.get('events', []) if e.get('kind') == 'alert']
    if not quiet:
        for w in windows[::30]:
            print(f"  {w['timestamp_est'][:19]}  combined {w['fused'].get('risk_name') or '—'}  " + ' · '.join(
                f"{m} {v.get('risk_level') or v.get('status')}" for m, v in w['models'].items()))
        for e in events:
            print(f"  {'would have alerted' if e['status'] == 'not_delivered' else 'alert'}: {e['title']} — {e['message']}")
    return {'key': key, 'samples': len(samples), 'windows': len(windows), 'not_worn_minutes': not_worn,
            'would_have_alerted': sum(e['status'] == 'not_delivered' for e in events), 'timezone': tz}


def run(source, dates, send, participant=None, pid=None, since=None, until=None, state=None, mode='batch',
        replay=None, quiet=False):
    """Process every not-yet-sent file for the dates, oldest first."""
    state = state if state is not None else {'done': []}
    state.setdefault('sent_until', {})
    done = set(state['done'])
    wear = WearCheck(source)  # rebuilt each pass: the published flag grows through the day
    results = []
    for date in dates:
        keys = [k for k in raw_keys(source, date) if k not in done
                and (participant is None or enrollment_of(k) == participant)
                and (since is None or file_start(k) + CHUNK_S >= since)
                and (until is None or file_start(k) <= until)]
        for key in sorted(keys, key=file_start):
            target = pid or anonymous_id(enrollment_of(key))
            if not quiet:
                print(f'{Path(key).name} -> {target}:')
            results.append(process_file(source, key, send, target, mode, (since, until), state['sent_until'],
                                        wear, replay, quiet))
            if not replay:
                state['done'].append(key)
    return results


def report(results):
    samples = sum(r['samples'] for r in results)
    print(f"Processed {len(results)} file(s): {samples} samples, {sum(r['windows'] for r in results)} CHAP windows, "
          f"{sum(r['would_have_alerted'] for r in results)} alert(s) that would have fired live, "
          f"{sum(r['not_worn_minutes'] for r in results)} minute(s) not worn.")


def load_state(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {'done': []}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', choices=('s3', 'local'), default='s3')
    parser.add_argument('--local-dir', type=Path, default=LOCAL_DIR)
    parser.add_argument('--bucket', default=S3_BUCKET)
    parser.add_argument('--prefix', default=S3_PREFIX)
    parser.add_argument('--date', action='append', help='UTC date folder (repeatable); default today and yesterday')
    parser.add_argument('--list', action='store_true', help='show which enrollments have data on the dates, then exit')
    parser.add_argument('--participant', help='enrollment on S3, e.g. 11 for folder 11-<device>')
    parser.add_argument('--as', dest='pid', help='anonymised CHAP participant ID (default E-<hash of enrollment>)')
    parser.add_argument('--since', help='session start, UTC, e.g. 2024-05-16T22:39 (earlier data is skipped)')
    parser.add_argument('--until', help='session end, UTC (later data is skipped)')
    parser.add_argument('--url', default=DEFAULT_URL, help='CHAP server (https://..., or http:// on this computer)')
    parser.add_argument('--poll', type=float, default=0, help='seconds between checks for new files; 0 runs once')
    parser.add_argument('--state', type=Path, help='remembers files already sent (default: one file per CHAP ID)')
    parser.add_argument('--replay-speed', type=float, default=0,
                        help='demo: re-time to now and replay at this many recorded seconds per second')
    args = parser.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env')
    except ImportError:
        pass
    source = LocalSource(args.local_dir) if args.source == 'local' else S3Source(args.bucket, args.prefix)
    today = lambda: [(datetime.now(timezone.utc) - timedelta(days=d)).strftime('%Y-%m-%d') for d in (1, 0)]
    if args.list:
        print(list_recordings(source, args.date or today(), explicit_dates=bool(args.date), url=args.url))
        return
    if args.pid:
        from chap.schema import check_participant
        check_participant(args.pid)
    utc = lambda text: datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() if text else None
    since, until = utc(args.since), utc(args.until)
    replay = Replay(args.replay_speed) if args.replay_speed else None
    if replay and args.poll:
        parser.error('--replay-speed replays recorded files once; do not combine it with --poll.')
    mode = 'demo' if replay else 'batch'
    send = Sender(args.url, os.environ.get('CHAP_TOKEN'))
    label = args.pid or (anonymous_id(args.participant) if args.participant else 'all')
    state_file = args.state or STATE_FILE.with_name(f'{STATE_FILE.stem}-{label}.json')
    state = {'done': []} if replay else load_state(state_file)
    try:
        while True:
            dates = args.date or today()
            results = run(source, dates, send, args.participant, args.pid, since, until, state, mode, replay)
            if not replay:
                state_file.parent.mkdir(parents=True, exist_ok=True)
                state_file.write_text(json.dumps(state))
            if results:
                report(results)
            else:
                print(explain_empty(source, dates, args.participant))
            if not args.poll:
                break
            time.sleep(args.poll)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
