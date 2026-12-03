"""D 組：定點提醒（第一階段：確認提醒時間＋存檔＋模擬提醒）。

流程：所有藥確認完（d_review.ready_for_reminders）→ build_plan() 依「一天幾次」與「飯前飯後、睡前」
排建議時間 → 使用者在 LINE 上改時間、按確認 → confirm_plan() → 存到本機 SQLite（ReminderStore）。

這一階段「不會」真的定時推播（不用 Push API、不花訊息額度）。成果展示用 simulate_due()
產生「時間到時會送出的提醒內容」，用回覆訊息顯示。

規則（C 組交接）：
- 需要時才吃（PRN, as_needed=True）的藥不排固定提醒。
- 無法從「一天幾次」判斷時間的藥，不自動猜，times 為空，必須由使用者設定至少一個時間才能確認。
- can_schedule_reminders 只有在使用者確認實際時間後才設為 True。
"""
from __future__ import annotations

import contextlib
import copy
import datetime as dt
import json
import re
import sqlite3
from typing import Any

import d_review as d

# 建議時間（可依需要調整）
MEAL_TIMES = {'飯後': ['08:30', '12:30', '18:30'], '飯前': ['07:30', '11:30', '17:30']}
BEDTIME = '21:30'
TIME_RE = re.compile(r'^([01]\d|2[0-3]):[0-5]\d$')
_CN_NUM = {'一': 1, '二': 2, '兩': 2, '三': 3, '四': 4}


class ReminderError(ValueError):
    """訊息是給使用者看的中文。"""


def times_per_day(frequency: str | None) -> int | None:
    """「每日三次」「一天2次」「睡前一次」→ 次數；看不出來回傳 None。"""
    if not frequency:
        return None
    m = re.search(r'(?:每日|每天|一天|一日|日)\s*([一二兩三四1-4])\s*次', frequency)
    if not m:
        m = re.search(r'^\s*(?:睡前)?\s*([一二兩三四1-4])\s*次', frequency)
    if not m:
        return None
    n = m.group(1)
    return int(n) if n.isdigit() else _CN_NUM[n]


def suggest_times(med: dict[str, Any]) -> list[str]:
    """依次數與時機詞排建議時間。看不出來就回傳 []（不猜）。"""
    if med.get('as_needed') is True:
        return []
    text = f"{med.get('frequency') or ''} {med.get('timing') or ''}"
    n = times_per_day(med.get('frequency'))
    if n is None:
        return []
    meal = MEAL_TIMES['飯前'] if ('飯前' in text or '餐前' in text) else MEAL_TIMES['飯後']
    if n == 1:
        if '睡前' in text:
            return [BEDTIME]
        if '晚' in text:
            return [meal[2]]
        return [meal[0]]
    if n == 2:
        return [meal[0], BEDTIME] if '睡前' in text else [meal[0], meal[2]]
    if n == 3:
        return list(meal)
    if n == 4:
        return list(meal) + [BEDTIME]
    return []


def duration_days(duration: str | None) -> int | None:
    m = re.search(r'(\d{1,3})\s*(?:天|日)', duration or '')
    return int(m.group(1)) if m and int(m.group(1)) > 0 else None


def build_plan(review: dict[str, Any], today: dt.date | None = None) -> dict[str, Any]:
    """全部確認後，產生提醒計畫（尚未確認時間）。"""
    meds = d.reminder_candidates(review)  # 未全部確認會丟 ReviewError；已排除 PRN
    today = today or dt.date.today()
    items = []
    for med in meds:
        days = duration_days(med.get('duration'))
        items.append({
            'candidate_id': med['candidate_id'],
            'name': med.get('name') or '這包藥',
            'dose': med.get('dose'),
            'timing': med.get('timing'),
            'times': suggest_times(med),
            'start_date': today.isoformat(),
            'end_date': (today + dt.timedelta(days=days - 1)).isoformat() if days else None,
        })
    skipped = [m.get('name') or '這包藥' for m in review['medications'] if m.get('as_needed') is True]
    return {'items': items, 'skipped_as_needed': skipped, 'confirmed': False}


def _item(plan: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for item in plan['items']:
        if item['candidate_id'] == candidate_id:
            return item
    raise ReminderError('找不到這個藥的提醒')


def set_time(plan: dict[str, Any], candidate_id: str, index: int, value: str) -> dict[str, Any]:
    """改第 index 個時間；index == len(times) 表示新增一個。改完要重新確認。"""
    if not TIME_RE.match(value or ''):
        raise ReminderError('時間格式不對，請用 08:30 這種格式')
    new = copy.deepcopy(plan)
    item = _item(new, candidate_id)
    if not 0 <= index <= len(item['times']):
        raise ReminderError('找不到這個時間')
    if index == len(item['times']):
        if len(item['times']) >= 6:
            raise ReminderError('一種藥最多設定 6 個時間')
        item['times'].append(value)
    else:
        item['times'][index] = value
    item['times'] = sorted(set(item['times']))
    new['confirmed'] = False
    return new


def remove_time(plan: dict[str, Any], candidate_id: str, index: int) -> dict[str, Any]:
    new = copy.deepcopy(plan)
    item = _item(new, candidate_id)
    if not 0 <= index < len(item['times']):
        raise ReminderError('找不到這個時間')
    item['times'].pop(index)
    new['confirmed'] = False
    return new


def confirm_plan(review: dict[str, Any], plan: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """使用者按「時間都對」。每種藥都要有至少一個時間。回傳 (review, plan)。"""
    if not d.ready_for_reminders(review):
        raise ReminderError('藥還沒全部確認，不能設定提醒')
    empty = [i['name'] for i in plan['items'] if not i['times']]
    if empty:
        raise ReminderError('、'.join(empty) + ' 還沒有設定提醒時間')
    if not plan['items']:
        raise ReminderError('沒有需要固定提醒的藥')
    new_plan = copy.deepcopy(plan)
    new_plan['confirmed'] = True
    new_review = copy.deepcopy(review)
    new_review['can_schedule_reminders'] = True  # 使用者已確認實際時間（C 組交接條件）
    return new_review, new_plan


def due_groups(plan: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """依時間排序，同一時間的藥合併：[('08:30', [item, ...]), ...]。"""
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in plan['items']:
        for t in item['times']:
            groups.setdefault(t, []).append(item)
    return sorted(groups.items())


def reminder_text(at: str, items: list[dict[str, Any]]) -> str:
    """時間到時要送出的提醒內容（一個時間一則，節省訊息額度）。"""
    lines = [f'⏰ {at} 吃藥時間到了！']
    for item in items:
        dose = f"，每次 {item['dose']}" if item.get('dose') else ''
        timing = f"（{item['timing']}）" if item.get('timing') else ''
        lines.append(f"・{item['name']}{dose}{timing}")
    lines.append('吃完請按「我吃了」。')
    return '\n'.join(lines)


# ---------------------------------------------------------------- 本機存檔

class ReminderStore:
    """本機 SQLite。只存 LINE userId 與提醒需要的藥品欄位，不存照片、OCR 原文或姓名。"""

    def __init__(self, path: str):
        self.path = path
        with self._conn() as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS reminder_plans ('
                         'user_id TEXT PRIMARY KEY, plan_json TEXT NOT NULL, updated_at TEXT NOT NULL)')
            conn.execute('CREATE TABLE IF NOT EXISTS dose_logs ('
                         'id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, '
                         'scheduled_time TEXT NOT NULL, taken_at TEXT NOT NULL, simulated INTEGER NOT NULL)')

    @contextlib.contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        try:
            with conn:  # 成功時 commit，失敗時 rollback
                yield conn
        finally:
            conn.close()  # Windows 上不關閉會鎖住檔案

    def save_plan(self, user_id: str, plan: dict[str, Any]) -> None:
        keep = ('candidate_id', 'name', 'dose', 'timing', 'times', 'start_date', 'end_date')
        slim = {'items': [{k: i.get(k) for k in keep} for i in plan['items']], 'confirmed': plan.get('confirmed')}
        with self._conn() as conn:
            conn.execute('INSERT OR REPLACE INTO reminder_plans VALUES (?, ?, ?)',
                         (user_id, json.dumps(slim, ensure_ascii=False), dt.datetime.now().isoformat(timespec='seconds')))

    def load_plan(self, user_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute('SELECT plan_json FROM reminder_plans WHERE user_id = ?', (user_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def log_taken(self, user_id: str, scheduled_time: str, simulated: bool = True) -> None:
        with self._conn() as conn:
            conn.execute('INSERT INTO dose_logs (user_id, scheduled_time, taken_at, simulated) VALUES (?, ?, ?, ?)',
                         (user_id, scheduled_time, dt.datetime.now().isoformat(timespec='seconds'), int(simulated)))

    def taken_count(self, user_id: str) -> int:
        with self._conn() as conn:
            return conn.execute('SELECT COUNT(*) FROM dose_logs WHERE user_id = ?', (user_id,)).fetchone()[0]
