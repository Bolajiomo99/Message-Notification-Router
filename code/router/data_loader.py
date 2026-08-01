"""
Loads every dataset/*.csv file and builds fast lookup indexes so the
rules engine can pull all relevant context for a message in O(1).
"""
from __future__ import annotations
import os
import pandas as pd
from collections import defaultdict


class Dataset:
    def __init__(self, dataset_dir: str):
        self.dir = dataset_dir

        def load(name):
            path = os.path.join(dataset_dir, name)
            return pd.read_csv(path)

        self.messages = load("messages.csv")
        self.users = load("users.csv")
        self.groups = load("groups.csv")
        self.group_members = load("group_members.csv")
        self.business_accounts = load("business_accounts.csv")
        self.user_business_history = load("user_business_history.csv")
        self.message_history = load("message_history.csv")
        self.message_events = load("message_events.csv")
        self.images = load("images.csv")
        self.voice_notes = load("voice_notes.csv")
        self.daily_notification_summary = load("daily_notification_summary.csv")

        self._index()

    def _index(self):
        self.user_by_id = {r.user_id: r for r in self.users.itertuples()}
        self.group_by_id = {r.group_id: r for r in self.groups.itertuples()}
        self.business_by_id = {
            r.business_id: r for r in self.business_accounts.itertuples()
        }
        self.image_path_by_id = dict(
            zip(self.images.image_id, self.images.file_path)
        )
        self.voice_path_by_id = dict(
            zip(self.voice_notes.voice_note_id, self.voice_notes.file_path)
        )

        # (user_id, group_id) -> group_members row
        self.membership = {
            (r.user_id, r.group_id): r for r in self.group_members.itertuples()
        }

        # (user_id, business_id) -> user_business_history row
        self.biz_history = {
            (r.user_id, r.business_id): r
            for r in self.user_business_history.itertuples()
        }

        # message_id -> message_events row (assume evaluation is per receiving user)
        self.events_by_msgid = defaultdict(list)
        for r in self.message_events.itertuples():
            self.events_by_msgid[r.message_id].append(r)

        # history grouped by user, and by (user, sender)/(user, group)/(user, business)
        self.history_by_user = defaultdict(list)
        self.history_by_user_sender = defaultdict(list)
        self.history_by_user_group = defaultdict(list)
        self.history_by_user_business = defaultdict(list)
        for r in self.message_history.itertuples():
            self.history_by_user[r.user_id].append(r)
            if isinstance(r.sender_user_id, str):
                self.history_by_user_sender[(r.user_id, r.sender_user_id)].append(r)
            if isinstance(r.group_id, str):
                self.history_by_user_group[(r.user_id, r.group_id)].append(r)
            if isinstance(r.business_id, str):
                self.history_by_user_business[(r.user_id, r.business_id)].append(r)

    def get_events(self, message_id, user_id=None):
        evs = self.events_by_msgid.get(message_id, [])
        if user_id:
            evs = [e for e in evs if e.user_id == user_id]
        return evs
