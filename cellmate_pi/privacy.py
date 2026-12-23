"""Pi policy for the original encrypted store. No schema change."""

from datetime import date, timedelta

from cellmate.memory import Memory


class LocalMemory(Memory):
    def __init__(self, cfg):
        self.days = cfg.memory.retention_days
        super().__init__(cfg.path(cfg.memory.data_dir), cfg.memory.mode)
        self.expire()

    def expire(self):
        if self.days <= 0 or self.mode == "off":
            return
        cutoff = (date.today() - timedelta(days=self.days)).isoformat()
        with self._lock:
            kept = [s for s in self.state.sessions if s["date"] >= cutoff]
            # Legacy profile facts carry no dates. Do not retain them under a TTL.
            if len(kept) != len(self.state.sessions) or self.state.profile:
                self.state.sessions = kept
                self.state.profile.clear()
                self._save()

    def call_snapshot(self, *args, **kwargs):
        self.expire()
        return super().call_snapshot(*args, **kwargs)
