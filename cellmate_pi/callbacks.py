"""Single pending appointment, no caller text or identifiers."""

import json
from datetime import datetime, timedelta


class Schedule:
    def __init__(self, cfg, present=lambda: True, quota_path=None):
        self.cfg = cfg
        self.present = present
        self.pending = self.last = None
        self.day = None
        self.count = 0
        self.path = quota_path
        self.blocked = False
        if cfg.enabled and self.path and self.path.exists():
            try:
                stamp, count = json.loads(self.path.read_text())
                self.last = datetime.fromisoformat(stamp)
                self.day, self.count = self.last.date(), int(count)
            except (OSError, ValueError, TypeError):
                self.blocked = True

    def request(self, dial, now):
        if self.cfg.enabled:
            self.pending = (dial, now + timedelta(minutes=self.cfg.delay_minutes))

    def cancel(self):
        self.pending = None

    def due(self, now):
        c = self.cfg
        if self.blocked or not c.enabled or c.do_not_disturb:
            return None
        if self.pending and now - self.pending[1] > timedelta(hours=c.expire_hours):
            self.cancel()
        start, end = c.quiet_start, c.quiet_end
        if start <= now.hour < end if start <= end else now.hour >= start or now.hour < end:
            return None
        if self.last and now - self.last < timedelta(minutes=c.interval_minutes):
            return None
        if self.day != now.date():
            self.day, self.count = now.date(), 0
        if not self.present():
            return None
        if self.pending:
            dial, when = self.pending
            if now < when:
                return None
            self.cancel()
        elif c.unsolicited and self.count < c.daily_max and now.hour >= 12:
            dial = 1 + now.toordinal() % 6
            self.count += 1
        else:
            return None
        if self.path:
            try:
                self.path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps([now.isoformat(), self.count]))
                tmp.replace(self.path)
            except OSError:
                self.blocked = True
                return None
        self.last = now
        return dial


class Earpiece:
    def __init__(self, audio):
        self.audio = audio

    def start(self):
        self.audio.player.loop(self.audio.tones.ring())

    def stop(self):
        self.audio.player.clear()
