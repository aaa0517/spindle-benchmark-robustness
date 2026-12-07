# -*- coding: utf-8 -*-
"""
MASS-SS2 标注与分期加载器
=========================
只读 EDF+ 注释文件（Base / Spindles_E1 / Spindles_E2 / KComplexes_E1），
不需要 PSG 波形即可运行。PSG 到手后另由 detect 脚本调用本模块取参考事件。

设计要点（均为实测踩坑后固化）：
  1. 记录时长是 1.999872 s，不是 2.0 —— 一律从 header 读 record_duration，
     绝不硬编码 2.0。
  2. TAL 里绝大多数记录是空文本（每 record 一个时间戳占位），
     读事件必须过滤 text 为空者，否则事件数虚增约 14 倍。
  3. 事件时间戳是相对 PSG 起点的秒数（onset），duration 为秒；
     两者都在 TAL 首行的 "onset\x15duration\x15text" 三元组里。
  4. 分期粒度 20 s，文本形如 "Sleep stage 2"；'?' 表示未判读。
  5. 缺失 Spindles_E2 的受试者共 4 人（0004/0008/0015/0016），
     双专家分析 n=15，单专家分析 n=19 —— 调用方必须显式选择口径。

用法：
    import load_mass_ss2 as M
    rec = M.load_subject('01-02-0001')        # -> SubjectRecord
    rec.spindles('E1')                        # [(onset, duration), ...]
    rec.stage_at(1234.5)                      # '2'
    M.summary()                               # 全库汇总
"""
import os
import re
import sys
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import edf_lib  # noqa: E402

# 标注目录（SS2 Sleep Annotations，72 个 EDF+ 注释文件）
ANN_DIR = os.path.join(
    os.path.dirname(HERE), "01_数据集", "MASS_SS2", "Annotations"
)

# 自报缺第二专家纺锤标注的受试者（由文件清单核实，勿凭记忆改）
NO_E2 = ("01-02-0004", "01-02-0008", "01-02-0015", "01-02-0016")

_FN = re.compile(
    r"(\d\d-\d\d-\d{4}) (Base|Spindles_E1|Spindles_E2|KComplexes_E1)\.edf$"
)
_STAGE = re.compile(r"Sleep stage (.+)$")

# AASM 阶段名映射（MASS 用 W/1/2/3/4/R，4 在 AASM 中并入 N3）
AASM_MAP = {"W": "W", "1": "N1", "2": "N2", "3": "N3", "4": "N3", "R": "R",
            "?": "?"}


# --------------------------------------------------------------------------
# 底层读取
# --------------------------------------------------------------------------
def _read_tal(path):
    """返回 [(onset, duration, text)]，已过滤空文本。"""
    h = edf_lib.read_header(path)
    sigs, _ = edf_lib.read_signals(path, h)
    raw = sigs["EDF Annotations"].tobytes()
    return [a for a in edf_lib.parse_tal(raw) if a[2]]


def list_subjects():
    """可用受试者编号（有 Base.edf 者）。"""
    if not os.path.isdir(ANN_DIR):
        raise IOError("标注目录不存在：%s" % ANN_DIR)
    subs = set()
    for f in os.listdir(ANN_DIR):
        m = _FN.match(f)
        if m and m.group(2) == "Base":
            subs.add(m.group(1))
    return sorted(subs)


def available_kinds(sub):
    """某受试者实际存在的标注种类集合。"""
    out = set()
    for f in os.listdir(ANN_DIR):
        m = _FN.match(f)
        if m and m.group(1) == sub:
            out.add(m.group(2))
    return out


# --------------------------------------------------------------------------
# 受试者记录
# --------------------------------------------------------------------------
class SubjectRecord(object):
    def __init__(self, sub):
        self.sub = sub
        self._cache = {}
        base = os.path.join(ANN_DIR, sub + " Base.edf")
        if not os.path.exists(base):
            raise IOError("缺少 Base.edf：%s" % base)
        self.stages = self._load_stages(base)
        self.total_sec = sum(d for _, d, _ in self.stages)

    # ---- 分期 ----
    @staticmethod
    def _load_stages(path):
        out = []
        for onset, dur, text in _read_tal(path):
            m = _STAGE.match(text.strip())
            if m:
                out.append((onset, dur if dur else 20.0, m.group(1).strip()))
        out.sort()
        return out

    def stage_at(self, t):
        """t 时刻（秒）的分期标签，未覆盖返回 None。"""
        for onset, dur, s in self.stages:
            if onset <= t < onset + dur:
                return s
        return None

    def stage_hours(self):
        """各分期累计小时数。"""
        c = collections.Counter()
        for _, d, s in self.stages:
            c[s] += d
        return {k: v / 3600.0 for k, v in c.items()}

    # ---- 事件 ----
    def _events(self, kind):
        if kind in self._cache:
            return self._cache[kind]
        path = os.path.join(ANN_DIR, "%s %s.edf" % (self.sub, kind))
        if not os.path.exists(path):
            self._cache[kind] = None
            return None
        ev = sorted((onset, dur if dur else 0.0)
                    for onset, dur, _ in _read_tal(path))
        self._cache[kind] = ev
        return ev

    def spindles(self, expert="E1"):
        """纺锤事件 [(onset, duration)]；缺失返回空列表并给出警告。"""
        kind = "Spindles_" + expert
        ev = self._events(kind)
        if ev is None:
            return []
        return ev

    def kcomplexes(self):
        return self._events("KComplexes_E1") or []

    def has_expert(self, expert="E1"):
        return self._events("Spindles_" + expert) is not None

    # ---- 派生口径 ----
    def spindles_in_stage(self, expert="E1", stages=("2",)):
        """仅保留 onset 落在指定分期区间内的事件（N2only 口径）。"""
        allow = set(stages)
        return [(o, d) for o, d in self.spindles(expert)
                if self.stage_at(o) in allow]

    def stage2_seconds(self):
        return sum(d for _, d, s in self.stages if s == "2")

    def __repr__(self):
        return "<SubjectRecord %s E1=%d E2=%s hours=%.2f>" % (
            self.sub, len(self.spindles("E1")),
            len(self.spindles("E2")) if self.has_expert("E2") else "-",
            self.total_sec / 3600.0)


_CACHE = {}


def load_subject(sub):
    if sub not in _CACHE:
        _CACHE[sub] = SubjectRecord(sub)
    return _CACHE[sub]


# --------------------------------------------------------------------------
# 一致性检查
# --------------------------------------------------------------------------
def check_events_against_stages(sub=None):
    """核实标注事件是否落在分期覆盖范围内（用于发现时间轴错位）。"""
    subs = [sub] if sub else list_subjects()
    bad = []
    for s in subs:
        r = load_subject(s)
        cover_end = r.stages[-1][0] + r.stages[-1][1] if r.stages else 0
        for who in ("E1", "E2"):
            for o, _ in r.spindles(who):
                if o > cover_end + 1e-6:
                    bad.append((s, who, o, cover_end))
                if r.stage_at(o) is None:
                    bad.append((s, who, o, "no-stage"))
    return bad


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
def summary(verbose=True):
    subs = list_subjects()
    tot = collections.Counter()
    stage_tot = collections.Counter()
    per_sub = []
    F = {"E1": 0, "E2": 0}
    N2h = 0.0
    for s in subs:
        r = load_subject(s)
        n1 = len(r.spindles("E1"))
        n2 = len(r.spindles("E2")) if r.has_expert("E2") else None
        F["E1"] += n1
        F["E2"] += n2 or 0
        h = r.total_sec / 3600.0
        n2h = r.stage2_seconds() / 3600.0
        N2h += n2h
        for k, v in r.stage_hours().items():
            stage_tot[k] += v
        per_sub.append((s, n1, n2, h, n2h))
        tot["E1"] += n1
        tot["E2"] += n2 or 0
        tot["KC"] += len(r.kcomplexes())

    if verbose:
        print("%-12s %6s %6s %8s %8s" % ("subject", "E1", "E2", "hours", "N2*h"))
        for s, n1, n2, h, n2h in per_sub:
            print("%-12s %6d %6s %8.2f %8.2f"
                  % (s, n1, "-" if n2 is None else n2, h, n2h))
        print()
        print("受试者 %d 人 | 双专家 %d 人 | 总时长 %.2f h | N2 %.2f h"
              % (len(subs), len(subs) - len(NO_E2),
                 sum(p[3] for p in per_sub), N2h))
        print("纺锤 E1 %d | E2 %d | K-complex %d"
              % (tot["E1"], tot["E2"], tot["KC"]))
        print()
        print("分期分布：")
        grand = sum(stage_tot.values())
        for k in ("W", "1", "2", "3", "4", "R", "?"):
            if k in stage_tot:
                print("  stage %-2s %6.2f h (%5.1f%%)  AASM=%s"
                      % (k, stage_tot[k], 100.0 * stage_tot[k] / grand,
                         AASM_MAP.get(k, k)))

    return {
        "n_subjects": len(subs),
        "n_dual_expert": len(subs) - len(NO_E2),
        "total_hours": sum(p[3] for p in per_sub),
        "n2_hours": N2h,
        "n_spindles_E1": tot["E1"],
        "n_spindles_E2": tot["E2"],
        "n_kcomplex": tot["KC"],
        "stage_hours": dict(stage_tot),
        "per_subject": per_sub,
    }


if __name__ == "__main__":
    print("标注目录：%s" % ANN_DIR)
    print("存在：%s" % os.path.isdir(ANN_DIR))
    print()
    r = summary()
    print()
    bad = check_events_against_stages()
    print("时间轴/分期覆盖异常事件数：%d" % len(bad))
    for x in bad[:5]:
        print("   ", x)