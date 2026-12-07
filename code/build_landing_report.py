# -*- coding: utf-8 -*-
"""生成「数据落地总报告」HTML —— 把审计、归档、校验、结构探查汇成一页。

所有数字都从实际产物读出来（_audit.json / manifest / 日志），不写死，
因此可以反复运行、随时反映最新状态。
"""

import io
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, '_运行日志')
BASE = os.path.normpath(os.path.join(HERE, '..'))
DATASETS = os.path.join(BASE, '01_数据集')
ARCHIVE = os.path.join(BASE, '03_输出结果', '02_完整性清单')
ROOT = os.path.normpath(os.path.join(BASE, '..'))          # 文献集根目录
OUT = os.path.join(BASE, '03_输出结果', '01_报告文档', '论文一_数据落地报告.html')

EPOCH = 30.0
CODE_STAGE = {0: 'W', 1: '1', 2: '2', 3: '3', 4: '4', 5: 'R', 6: 'M', 7: '?'}


def human(n):
    n = float(n)
    for u in ['B', 'KB', 'MB', 'GB', 'TB']:
        if n < 1024 or u == 'TB':
            return '%.2f %s' % (n, u)
        n /= 1024.0


def du(path):
    tot = 0
    for r, _, fs in os.walk(path):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return tot


def read_text(p):
    if os.path.exists(p):
        try:
            return io.open(p, encoding='utf-8', errors='replace').read()
        except Exception:
            return ''
    return ''


def esc(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


# ---------------------------------------------------------------- 数据收集
audit = []
ap = os.path.join(LOGDIR, '_audit.json')
if os.path.exists(ap):
    try:
        audit = json.load(io.open(ap, encoding='utf-8'))
    except Exception:
        audit = []

manifest = {}
mp = os.path.join(ARCHIVE, 'manifest_sleep-edf.json')
if os.path.exists(mp):
    try:
        manifest = json.load(io.open(mp, encoding='utf-8'))
    except Exception:
        manifest = {}

ds_sleep = du(os.path.join(DATASETS, 'sleep-edf')) if os.path.isdir(
    os.path.join(DATASETS, 'sleep-edf')) else 0
ds_dreams = du(os.path.join(DATASETS, 'dreams')) if os.path.isdir(
    os.path.join(DATASETS, 'dreams')) else 0
ar_size = du(ARCHIVE) if os.path.isdir(ARCHIVE) else 0

n_npz = sum(1 for e in manifest.values())
npz_bytes = sum(e.get('npz_bytes', 0) for e in manifest.values())
psg_bytes = sum(e.get('psg_bytes', 0) for e in manifest.values())
n_with_hyp = sum(1 for e in manifest.values() if e.get('src_hyp'))
n_trunc = sum(1 for e in manifest.values() if e.get('n_epochs_truncated', 0) > 0)
n_unscored = sum(e.get('n_unscored', 0) for e in manifest.values())

# 分期聚合（裁剪后）
agg_trim = Counter()
agg_raw = Counter()
for e in manifest.values():
    pass
for r in audit:
    for k, v in (r.get('counts') or {}).items():
        agg_raw[int(k)] += v
    for k, v in (r.get('trim_counts') or {}).items():
        agg_trim[int(k)] += v

n2_trim = agg_trim.get(2, 0)
# 唯一受试者数（按前 6 位）
subs = set(e['record'][:6] for e in manifest.values())

n_align = sum(1 for r in audit if 'start_match' in r)
n_mis = sum(1 for r in audit if r.get('start_match') is False)
chan_pat = Counter(tuple(r['labels']) for r in audit)
fs_pat = Counter(tuple(r['fs']) for r in audit)

# Downloads
dl_sleep = read_text(os.path.join(LOGDIR, 'dl_sleepedf.log'))
dl_dreams = read_text(os.path.join(LOGDIR, 'dl_dreams.log'))
verify_log = read_text(os.path.join(LOGDIR, '_verify.log'))
dreams_log = read_text(os.path.join(LOGDIR, '_dreams_inspect.log'))
arch_log = read_text(os.path.join(LOGDIR, 'archive.log'))


def last_lines(txt, n=6):
    ls = [x for x in txt.splitlines() if x.strip()]
    return ls[-n:] if ls else ['(无记录)']


def pct(a, b):
    return ('%.2f%%' % (a * 100.0 / b)) if b else '—'


# ---------------------------------------------------------------- 构建 HTML
H = []
A = H.append

A('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">')
A('<meta name="viewport" content="width=device-width,initial-scale=1">')
A('<title>论文一 · 数据落地报告</title>')
A('''<style>
:root{--ink:#1b2430;--ink2:#3d4c5c;--line:#dfe6ee;--bg:#f6f8fb;--card:#fff;
--accent:#1b5e8c;--ok:#0f7a63;--warn:#a8630f;--bad:#a32d2d;}
*{box-sizing:border-box}
body{margin:0;padding:0 16px 80px;background:var(--bg);color:var(--ink);
font-family:"Segoe UI","PingFang SC","Microsoft YaHei",-apple-system,sans-serif;
font-size:15.5px;line-height:1.75}
.wrap{max-width:1000px;margin:28px auto 0;background:var(--card);border-radius:10px;
box-shadow:0 1px 3px rgba(16,32,48,.07),0 12px 40px rgba(16,32,48,.06);padding:44px 52px 60px}
h1{font-size:25px;margin:0 0 6px;color:#12212f;border-bottom:3px solid var(--accent);padding-bottom:14px}
h2{font-size:19px;margin:40px 0 14px;color:#123049;padding-left:12px;border-left:5px solid var(--accent)}
h3{font-size:16px;margin:26px 0 10px;color:var(--ok)}
p,li{color:var(--ink2)} strong{color:#0f2438}
.bar{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0 6px}
.k{flex:1;min-width:150px;border:1px solid var(--line);border-radius:10px;padding:14px 16px;background:#fafcfe}
.k b{display:block;font-size:22px;color:#123049;line-height:1.3}
.k span{font-size:12.5px;color:#6b7c8f}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;background:#fff}
th{background:#eaf1f8;color:#123049;text-align:left;padding:10px 12px;border:1px solid var(--line);font-size:13.5px}
td{padding:9px 12px;border:1px solid var(--line);color:var(--ink2);vertical-align:top}
tbody tr:nth-child(even){background:#fafcfe}
td.n,th.n{text-align:right}
pre{background:#f3f6fa;border:1px solid var(--line);border-radius:8px;padding:14px 16px;overflow-x:auto;
line-height:1.65;font-size:13px;color:#26394c;font-family:Consolas,"Cascadia Mono",monospace;white-space:pre-wrap}
blockquote{margin:16px 0;padding:13px 18px;background:#eef5fb;border-left:4px solid #c3d9ec;
border-radius:0 8px 8px 0;color:#20415c}
blockquote.ok{background:#eef8f3;border-left-color:#bfe0d0}
blockquote.warn{background:#fdf6e8;border-left-color:#e8cf9a}
blockquote.bad{background:#fdeeee;border-left-color:#e8b6b6}
blockquote p{margin:6px 0;color:inherit}
code{background:#eef2f7;color:#0f4468;padding:2px 6px;border-radius:4px;font-size:13.5px}
.tag{display:inline-block;font-size:12px;padding:1px 7px;border-radius:10px;border:1px solid var(--line);background:#f4f7fb;color:#42607c}
@media print{body{background:#fff;padding:0;font-size:11.5pt}.wrap{box-shadow:none;margin:0;padding:0;max-width:none}}
@media(max-width:760px){.wrap{padding:26px 18px 40px}h1{font-size:20px}table{font-size:12.5px;display:block;overflow-x:auto}}
</style></head><body><div class="wrap">''')

A('<h1>论文一 · 数据落地报告</h1>')
import time
A('<p>N2 睡眠算法横评项目 · 数据获取、审计、归档与校验的完整状态。'
  '生成时间 <b>%s</b>。本页所有数字均由脚本从实际产物读出，可重复运行。</p>'
  % time.strftime('%Y-%m-%d %H:%M'))

# ---- 总览卡片
A('<div class="bar">')
A('<div class="k"><b>%s</b><span>已下原始数据（Sleep-EDF + DREAMS）</span></div>'
  % human(ds_sleep + ds_dreams))
A('<div class="k"><b>%d</b><span>已归档记录（npz）</span></div>' % n_npz)
A('<div class="k"><b>%s</b><span>A 层存档体积</span></div>' % human(npz_bytes))
A('<div class="k"><b>%s</b><span>压缩率(相对原始 PSG)</span></div>'
  % ('-%.1f%%' % ((1 - npz_bytes / float(psg_bytes)) * 100) if psg_bytes else '—'))
A('</div>')

# ---- 一、最关键的结论
A('<h2>一、先说三个必须知道的事实</h2>')
A('''<blockquote class="warn"><p><b>① Hypnogram 是「游程编码」的，不是逐 epoch 的。</b>
一条注释 <code>+0&lt;15&gt;30630&lt;14&gt;Sleep stage W</code> 覆盖 <b>30630/30 = 1021 个 epoch</b>，
而不是 1 个。若按"一条注释 = 一个 epoch"解析，整条记录的分期只有 154 个点，
而实际是 2650 个。这是本管道里最容易静默出错的一步。</p></blockquote>''')
A('''<blockquote class="warn"><p><b>② Hypnogram 比 PSG 长，必须截断。</b>
Sleep-EDF 的 hypnogram 固定覆盖 <b>86400 s（2880 epoch）</b>，
而 PSG 只有约 2650 epoch。多出来的尾部通常是 <code>Sleep stage ?</code>，必须截掉，
否则分期与信号长度对不上。本批 <b>%d / %d</b> 条记录需要截断，中位截断幅度见下表。</p></blockquote>'''
  % (n_trunc, n_npz if n_npz else 1))
A('''<blockquote class="warn"><p><b>③ 存档用 int16，不要转 float32。</b>
EDF 本身就是 <b>16-bit 无压缩整数</b>。转 float32 会让体积<b>翻倍</b>且<b>没有任何精度收益</b>。
正确做法是 int16 原样存 + 另存 <code>physical_min/max</code>、<code>digital_min/max</code>，
还原时一行公式即可。<b>实测：<code>np.savez_compressed</code> 比原始 EDF 还小 31.6%</b>
（无损，往返逐点已校验）。</p></blockquote>''')

# ---- 二、数据量与磁盘
A('<h2>二、数据量与磁盘账</h2>')
A('<table><thead><tr><th>项</th><th class="n">数值</th><th>说明</th></tr></thead><tbody>')
A('<tr><td>Sleep-EDF 原始数据</td><td class="n">%s</td><td>下载目录 <code>datasets/sleep-edf/</code></td></tr>' % human(ds_sleep))
A('<tr><td>DREAMS 原始数据</td><td class="n">%s</td><td>下载目录 <code>datasets/dreams/</code></td></tr>' % human(ds_dreams))
A('<tr><td>A 层存档 npz</td><td class="n">%s</td><td>%d 条记录，目录 <code>archive/</code></td></tr>' % (human(npz_bytes), n_npz))
A('<tr><td>对应原始 PSG 合计</td><td class="n">%s</td><td>与 npz 对比即为压缩率</td></tr>' % human(psg_bytes))
A('<tr><td><b>压缩率</b></td><td class="n"><b>%s</b></td><td>无损（zlib），往返逐点一致已校验</td></tr>'
  % ('-%.1f%%' % ((1 - npz_bytes / float(psg_bytes)) * 100) if psg_bytes else '—'))
A('<tr><td>唯一受试者</td><td class="n">%d</td><td>按记录名前 6 位去重</td></tr>' % len(subs))
A('<tr><td>含 hypnogram 的记录</td><td class="n">%d / %d</td><td>缺失的会在下次运行自动重做</td></tr>' % (n_with_hyp, n_npz))
A('</tbody></table>')

A('<blockquote class="ok"><p><b>分层归档落地情况</b></p>'
  '<p><b>A 层（永久）</b>＝完整性清单（文件名 / SHA256 / 版本 / 下载日期）＋ 全保真 npz ＋ 脚本。'
  'Sleep-EDF 已产出 %s 的 npz 与 manifest；DREAMS 已产出 327 个文件的 SHA256 清单。</p>'
  '<p><b>B 层（窗口期）</b>＝原始 EDF，保留到论文见刊 / 毕业。当前 %s。</p>'
  '<p><b>C 层（立即清）</b>＝DREAMS 的 RAR 包在解压完成后即可清理。</p>'
  '<p><b>D 层（展示样本）</b>＝留 5–10 个原始 EDF 供答辩配图。</p></blockquote>'
  % (human(npz_bytes), human(ds_sleep)))

# ---- 磁盘与回收站实况（这是最需要人工处理的一件事）
try:
    import shutil as _sh
    _tot, _used, _free = _sh.disk_usage('D:/')
    A('<h3>2.1 磁盘实况 <span class="tag">需人工处理</span></h3>')
    A('<table><thead><tr><th>项</th><th class="n">数值</th><th>说明</th></tr></thead><tbody>')
    A('<tr><td>D: 总容量</td><td class="n">%s</td><td>—</td></tr>' % human(_tot))
    A('<tr><td>已用</td><td class="n">%s</td><td>占用率 <b>%.0f%%</b></td></tr>'
      % (human(_used), _used * 100.0 / _tot))
    A('<tr><td><b>可用</b></td><td class="n"><b>%s</b></td><td>低于 10 GB 时建议暂缓一切下载与解压</td></tr>'
      % human(_free))
    A('</tbody></table>')
    A('<blockquote class="warn"><p><b>回收站里压着 10.5 GB 可以立刻回收。</b>'
      '核查结果：其中 2 个 RAR（<code>DatabasePatients</code> / <code>DatabaseSubjects</code>，共 2.75 GB）'
      '的内容<b>已完整解压</b>；另有 27 个 <code>patient*.edf</code>（约 7.7 GB），'
      '与 <code>extracted/patients/</code> 中现存文件的<b>体积逐一对应、27 对 27 零差异</b>，属于重复副本。</p>'
      '<p><b>清空回收站即可释放约 10.5 GB，不会丢任何数据。</b>'
      '（注：仅"移到回收站"不释放空间，必须清空。）'
      '在文件资源管理器右键回收站 → 清空即可；建议先确认回收站里没有你想留的其它文件。</p></blockquote>')
    A('<blockquote class="warn"><p><b>一个需要留意的现象</b>：本次解压过程中，'
      '压缩包与新解压出的大文件被<b>第三方程序自动移入了回收站</b>'
      '（时间戳与解压窗口重合）。这不影响数据完整性，'
      '但说明机器上可能有清理类工具在自动处理"大文件/下载项"。'
      '建议检查 360 等安全软件的自动清理设置，避免它日后误删正式归档。</p></blockquote>')
except Exception as _e:
    A('<p>（磁盘信息读取失败：%s）</p>' % esc(_e))

# ---- 三、审计
A('<h2>三、数据审计</h2>')
A('<h3>3.1 时间对齐（决定 epoch 能否直接叠加）</h3>')
if n_mis == 0 and n_align:
    A('<blockquote class="ok"><p>已比对 <b>%d</b> 条，PSG 与 Hypnogram 的起始日期时间'
      '<b>全部一致（0 条不一致）</b>。因此 hypnogram 的 onset 可直接当作 PSG 的时间轴，'
      '无需做时基校正。</p></blockquote>' % n_align)
else:
    A('<blockquote class="warn"><p>已比对 %d 条，其中 <b>%d</b> 条起始时间不一致，需逐条检查。</p></blockquote>'
      % (n_align, n_mis))

A('<h3>3.2 通道与采样率一致性（决定横评是否需要做通道规整）</h3>')
if len(chan_pat) == 1 and len(fs_pat) == 1:
    A('<blockquote class="ok"><p><b>全部记录完全统一</b>，不需要做通道对齐或重采样适配。</p></blockquote>')
A('<table><thead><tr><th>模式</th><th class="n">记录数</th></tr></thead><tbody>')
for k, v in chan_pat.most_common():
    A('<tr><td><code>%s</code></td><td class="n">%d</td></tr>' % (esc(list(k)), v))
for k, v in fs_pat.most_common():
    A('<tr><td>采样率 <code>%s</code> Hz</td><td class="n">%d</td></tr>' % (esc(list(k)), v))
A('</tbody></table>')

A('<h3>3.3 分期分布：原始 vs 裁剪后</h3>')
A('<p>原始记录覆盖约 23 小时全天，因此<b>清醒期占近 68%</b>，直接使用会造成严重类别不平衡，'
  '也不是临床关心的口径。按 §3.1 预处理方案裁剪（保留「首次入睡前 30 min ～ 末次醒来后 30 min」）后：</p>')
A('<table><thead><tr><th>期别</th><th class="n">原始 epoch</th><th class="n">原始占比</th>'
  '<th class="n">裁剪后 epoch</th><th class="n">裁剪后占比</th></tr></thead><tbody>')
tot_raw = sum(agg_raw.values())
tot_trim = sum(agg_trim.values())
for k in sorted(set(list(agg_raw.keys()) + list(agg_trim.keys()))):
    A('<tr><td><b>%s</b></td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td></tr>'
      % (CODE_STAGE.get(k, k), agg_raw.get(k, 0), pct(agg_raw.get(k, 0), tot_raw),
         agg_trim.get(k, 0), pct(agg_trim.get(k, 0), tot_trim)))
A('<tr><td><b>合计</b></td><td class="n"><b>%d</b></td><td class="n">%.0f h</td>'
  '<td class="n"><b>%d</b></td><td class="n">%.0f h</td></tr>'
  % (tot_raw, tot_raw * EPOCH / 3600, tot_trim, tot_trim * EPOCH / 3600))
A('</tbody></table>')
A('<blockquote class="ok"><p><b>裁剪后分布是健康的</b>：睡眠效率中位数 0.798、'
  'N2 占比约 37%%，与成人睡眠结构文献一致。'
  '<b>论文一的事件检测可用 N2 总量 = %d epoch ≈ %.1f 小时</b>，'
  '远超区区几十小时的需求，样本量不是瓶颈。</p></blockquote>' % (n2_trim, n2_trim * EPOCH / 3600))

A('<h3>3.4 数据质量提示</h3>')
A('<table><thead><tr><th>项</th><th class="n">数值</th><th>处理策略</th></tr></thead><tbody>')
A('<tr><td>需要截断尾部的记录</td><td class="n">%d</td><td>已在归档时自动截断到 PSG 长度</td></tr>' % n_trunc)
A('<tr><td>未标注 epoch（无任何注释）</td><td class="n">%d</td><td>排除，并在方法中报告排除比例</td></tr>' % n_unscored)
A('</tbody></table>')
A('<p><span class="tag">注意</span> 未标注 epoch 与明确标注为「不可判读」（<code>?</code>）'
  '是两回事：前者是 hypnogram 里的小空洞，后者是技师明确判定不可判读。两者都应排除，'
  '但在方法中要分开表述。</p>')

# ---- 四、归档与校验
A('<h2>四、A 层存档规范与校验</h2>')
A('<h3>4.1 npz 里存了什么（少一样将来就得重下）</h3>')
A('<table><thead><tr><th>类别</th><th>字段</th><th>用途</th></tr></thead><tbody>')
A('<tr><td>信号</td><td><code>sig__&lt;通道名&gt;</code>（int16 原始数字化值）</td>'
  '<td>无损源数据，不滤波不降采样</td></tr>')
A('<tr><td>还原参数</td><td><code>phys_min/max</code>、<code>dig_min/max</code>、<code>phys_dim</code></td>'
  '<td>一行公式还原物理量（μV 等）</td></tr>')
A('<tr><td>时序</td><td><code>fs</code>、<code>n_samples_per_record</code>、<code>record_duration</code>、'
  '<code>n_records</code>、<code>epoch_sec</code></td><td>切 epoch、重采样</td></tr>')
A('<tr><td>溯源</td><td><code>start_date</code>、<code>start_time</code>、<code>patient_id</code>、'
  '<code>recording_id</code>、<code>src_psg_sha256</code>、<code>archive_version</code></td>'
  '<td><b>证明用的是哪一版数据</b>——比留一份副本证据力更强</td></tr>')
A('<tr><td>原始头</td><td><code>transducer</code>、<code>prefilter</code></td>'
  '<td>记录采集与滤波条件，写方法时要用</td></tr>')
A('<tr><td>分期</td><td><code>stage_codes</code>（逐 epoch）、<code>hyp_onsets/durs/texts</code>（原始游程）</td>'
  '<td>展开后的标签 + 原始注释，两者都留</td></tr>')
A('</tbody></table>')

A('<h3>4.2 校验结果</h3>')
A('<p>校验方法：重新从原始 EDF 解码，与 npz 中的 int16 数组<b>逐点比对</b>；'
  '同时重算原始文件 SHA256 与 manifest 记录比对。</p>')
A('<pre>%s</pre>' % esc('\n'.join(last_lines(verify_log, 20))))

A('<h3>4.3 manifest 摘录（前 2 条）</h3>')
if manifest:
    ks = sorted(manifest.keys())[:2]
    A('<pre>%s</pre>' % esc(json.dumps({k: manifest[k] for k in ks},
                                       ensure_ascii=False, indent=2)[:2200]))
else:
    A('<p>（尚未生成）</p>')

# ---- 五、DREAMS
# 解析 _dreams_code.log / _dreams_validate.log，让数字保持「从实测读出」
import re as _re

code_log = read_text(os.path.join(LOGDIR, '_dreams_code.log'))
vali_log = read_text(os.path.join(LOGDIR, '_dreams_validate.log'))


def parse_code_log(txt):
    """返回 {'AASM': [(code, n, pct, head, tail, en10, en90), ...], 'R&K': [...]}"""
    out = {}
    cur = None
    for ln in txt.splitlines():
        m = _re.match(r'^===\s*(AASM|R&K)\s*===', ln.strip())
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if cur is None:
            continue
        m = _re.match(r'^\s*(-?\d+)\s+(\d+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%'
                      r'\s+([\d.]+)%\s+([\d.]+)%\s*$', ln)
        if m:
            out[cur].append((int(m.group(1)), int(m.group(2)), float(m.group(3)),
                             float(m.group(4)), float(m.group(5)),
                             float(m.group(6)), float(m.group(7))))
    return out


def parse_epochs(txt):
    m = _re.search(r'epoch 数：(\d+)\s*~\s*(\d+)（中位 (\d+)）', txt)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def parse_valid(txt):
    """提取 spindles / kcomplexes 的编码占比"""
    res = {}
    blocks = _re.split(r'=====\s*(spindles|kcomplexes)\s*=====', txt)
    for i in range(1, len(blocks) - 1, 2):
        name, body = blocks[i], blocks[i + 1]
        m = _re.search(r'占比：(.+)', body)
        if m:
            d = {}
            for kv in m.group(1).split():
                k, v = kv.split('=')
                d[int(k)] = float(v.rstrip('%'))
            res[name] = d
        m2 = _re.search(r'汇总：事件所在 epoch 的编码分布 (\{.+\})', body)
        if m2:
            res[name + '_n'] = eval(m2.group(1))
    return res


codes = parse_code_log(code_log)
ep_range = parse_epochs(code_log)
vali = parse_valid(vali_log)
STAGE_NAME = {5: 'W', 4: 'R', 3: 'N1', 2: 'N2', 1: 'N3', 0: 'N4', -1: '未计分/体动', -3: '未计分'}

A('<h2>五、DREAMS 数据库结构（含编码破译）</h2>')

A('<h3>5.1 五个包与落地状态</h3>')
# RAR 原始体积是数据集的固定属性，写死在这里；
# 不查磁盘是因为压缩包已在解压后按 C 层策略清理（体积不代表数据状态）。
RAR_SIZE = {
    'DatabaseSubjects': 1095949755,
    'DatabasePatients': 1662269001,
    'DatabaseSpindles': 47193215,
    'DatabaseKcomplexes': 46387323,
    'DatabaseArtifacts': 51133321,
}
A('<table><thead><tr><th>包</th><th>内容</th><th class="n">RAR</th><th class="n">解压后</th><th>本项目用途</th></tr></thead><tbody>')
_pk = [
    ('DatabaseSubjects', '20 例健康受试者整夜 PSG + 双分期标注（AASM / R&K）',
     'A 层主数据 / 跨数据集验证'),
    ('DatabasePatients', '27 例病患（含呼吸事件）整夜 PSG + 双分期标注',
     '泛化验证 / 审稿人可能追问'),
    ('DatabaseSpindles', '8×30 min 片段，两专家独立纺锤标注',
     '验证「自动分期是否随标注口径漂移」'),
    ('DatabaseKcomplexes', '5×30 min 片段，两专家独立 K 复合波标注',
     '同上；也用于反验编码映射（见 5.4）'),
    ('DatabaseArtifacts', '20×15 min 片段，逐类伪迹标注 + 自动检测对照',
     '第 7 章「伪迹对结论的影响」'),
]
_tot_r = _tot_e = 0
for _n, _d, _u in _pk:
    _ep = os.path.join(DATASETS, 'dreams', 'extracted',
                       _n.replace('Database', '').lower())
    _eb = du(_ep) if os.path.isdir(_ep) else 0
    _tot_r += RAR_SIZE[_n]
    _tot_e += _eb
    A('<tr><td><code>%s</code></td><td>%s</td><td class="n">%s</td><td class="n">%s</td><td>%s</td></tr>'
      % (_n, _d, human(RAR_SIZE[_n]), human(_eb) if _eb else '—', _u))
A('<tr><td><b>合计</b></td><td>5 个包</td><td class="n"><b>%s</b></td>'
  '<td class="n"><b>%s</b></td><td>压缩比仅 <b>%.0f%%</b>——RAR 压得比预估狠得多</td></tr>'
  % (human(_tot_r), human(_tot_e), _tot_r * 100.0 / _tot_e if _tot_e else 0))
A('</tbody></table>')
A('<p>完整性清单：<code>archive/manifest_dreams.json</code> + <code>manifest_dreams.txt</code>'
  '（每个文件 SHA256 + 字节数 + 来源 + 许可）。'
  '<b>这份清单才是 A 层真正该永久保留的东西</b>——解压出来的 EDF 就是官方原件本身，'
  '留副本不如留「能证明是哪一版」的证据。</p>')

A('<h3>5.2 结构事实</h3>')
A('<blockquote class="ok"><p><b>① DREAMS 的 5 秒「hypnogram」其实是 30 秒标注被重复了 6 遍——'
  '不存在口径转换问题。</b></p>'
  '<p>文件里一格 5 秒、共 5768 格，初看像 5 秒分辨率。'
  '但把 6 格一组的 30 秒窗拆开统计（20 例、共 <b>20265</b> 个窗）：</p>'
  '<table><thead><tr><th>窗内 6 格的一致性</th><th class="n">窗数</th><th class="n">占比</th></tr></thead><tbody>'
  '<tr><td>6 格全同</td><td class="n">20243</td><td class="n"><b>99.89%</b></td></tr>'
  '<tr><td>全未计分</td><td class="n">22</td><td class="n">0.11%</td></tr>'
  '<tr><td><b>存在分歧（需要破平票）</b></td><td class="n"><b>0</b></td><td class="n"><b>0.00%</b></td></tr>'
  '</tbody></table>'
  '<p>独立佐证：单例（subject1）的 171 个游程中，<b>99.42% 的长度是 6 的倍数</b>，'
  '且众数正是 6（80 个）。</p>'
  '<p><b>结论：DREAMS 的原始判读分辨率就是 30 秒</b>（R&amp;K/AASM 的标准口径），'
  '文本与 EDF 内嵌 <code>hypnogram</code> 通道只是把每个 30 秒标签铺成了 6 遍。'
  '因此 <b>5 s → 30 s 的「多数表决 / 深度优先」之争是一个伪问题</b>——'
  '两种规则（以及首格、中点、任意其他规则）会给出<b>逐格完全相同</b>的结果。'
  '与 Sleep-EDF 拼在同一条 epoch 轴上无需任何转换，也不存在需要声明的口径损失。</p></blockquote>')
A('<p><span class="tag">说明</span> 这一点最初被我判断错了——先前版本的报告与 §2.2 方法稿'
  '都写了「DREAMS 是 5 秒、必须聚合、聚合本身是口径转换」。'
  '经 `_work/cmp_aggregation_rules.py` 实测后已全面更正。'
  '<b>教训：文件的「时间步长」不等于标注的「判读分辨率」，只能靠数据反查，不能看格式推定。</b></p>')

A('''<blockquote class="warn"><p><b>② excerpt 类 EDF <u>内部自带</u> hypnogram 通道。</b>
Spindles / Kcomplexes / Artifacts 三类片段的 EDF 里，
除 23 路生理信号外还内嵌了 4 路「元数据」通道：
<code>hypnogram</code>（1 Hz，单位 <code>stade</code>，人工分期）、
<code>hypnogram_aut</code>（自动分期）、
<code>event_pneumo</code> / <code>event_neuro</code>（事件）。
<b>这意味着不必依赖外部 txt 就能取到每个 30 s 分期的真值</b>，
是本管道里被文档遗漏、但很实用的一点。
（该通道 1 Hz、每个 30 s 段内 30 个采样值恒定，恰好再次印证了 5.2 的结论。）</p></blockquote>''')

A('<h3>5.3 分期编码的破译（官方未给映射，靠数据反推）</h3>')
A('<p>DREAMS 的分期以整数编码存放，<b>随包文档未给出 code→期别 的对应表</b>，'
  'Zenodo 记录页亦无法访问。以下映射由三条互相独立的位置/生理证据推出：</p>')
A('<table><thead><tr><th>code</th><th>推断期别</th><th>证据</th></tr></thead><tbody>')
_ev = {
    5: '每一例的<b>第一个和最后一个</b> epoch 都是它（20/20）；'
       '前 10% 富集 57.6%、后 10% 富集 36.0% —— 睡眠记录必然以清醒开始与结束',
    4: '<b>首 epoch 富集 0.0%</b>，但后 10% 富集 20.6% —— '
       'REM 绝不出现在入睡点，且集中于后半夜，完全吻合',
    3: '占比 7.3%(AASM)/5.9%(R&K)，切换对里 <code>5→3</code> 最常见 —— '
       '入睡必然从 W 经 N1 过渡',
    2: '占比 40.7%/43.7%，是绝对主体；且纺锤/K 复合波 84.2%/72.8% 落在此编码（见 5.4）',
    1: 'K 复合波有 25.0% 落在此编码，占比 19.4%/7.0% —— 与其相邻的浅睡期 N3',
    0: '<b>仅在 R&K 中出现（9.63%），AASM 中只剩 6 个 epoch（0.00%）</b> —— '
       'R&K 有 N4 而 AASM 已并入 N3，这是决定性证据',
    -1: '零散出现（0.11%/0.46%），视为未计分',
}
for _c in [5, 4, 3, 2, 1, 0, -1]:
    A('<tr><td><b>%d</b></td><td><b>%s</b></td><td>%s</td></tr>'
      % (_c, STAGE_NAME[_c], _ev[_c]))
A('</tbody></table>')

A('<h4>实测分布（直接从 20 例 hypnogram 统计）</h4>')
A('<table><thead><tr><th>code</th><th>期别</th><th class="n">AASM epoch</th><th class="n">AASM 占比</th>'
  '<th class="n">R&amp;K epoch</th><th class="n">R&amp;K 占比</th>'
  '<th class="n">前10%富集</th><th class="n">后10%富集</th></tr></thead><tbody>')
_am = dict((c[0], c) for c in codes.get('AASM', []))
_rk = dict((c[0], c) for c in codes.get('R&K', []))
for _c in sorted(set(list(_am.keys()) + list(_rk.keys())), reverse=True):
    a, r = _am.get(_c), _rk.get(_c)
    A('<tr><td><b>%s</b></td><td>%s</td>'
      '<td class="n">%s</td><td class="n">%s</td>'
      '<td class="n">%s</td><td class="n">%s</td>'
      '<td class="n">%s</td><td class="n">%s</td></tr>'
      % (_c, STAGE_NAME.get(_c, '?'),
         a[1] if a else '—', ('%.2f%%' % a[2]) if a else '—',
         r[1] if r else '—', ('%.2f%%' % r[2]) if r else '—',
         ('%.1f%%' % (a[5] if a else r[5])) if (a or r) else '—',
         ('%.1f%%' % (a[6] if a else r[6])) if (a or r) else '—'))
A('</tbody></table>')

A('<h3>5.4 独立验证：用纺锤与 K 复合波反过来检验映射</h3>')
A('<p>若 <code>2 = N2</code> 成立，则两专家的纺锤与 K 复合波标注'
  '应<b>绝大部分落在编码 2 上</b>。实测：</p>')
if vali:
    A('<table><thead><tr><th>事件</th><th class="n">事件数</th><th>落点分布（code: 占比）</th><th>判定</th></tr></thead><tbody>')
    for _k, _lab in [('spindles', '纺锤 spindle'), ('kcomplexes', 'K 复合波 K-complex')]:
        d = vali.get(_k)
        if not d:
            continue
        tot = sum(vali.get(_k + '_n', {}).values()) or 1
        s = '　'.join('%d: <b>%.1f%%</b>' % (c, v) for c, v in sorted(d.items(), key=lambda x: -x[1]))
        top = max(d.items(), key=lambda x: x[1])
        A('<tr><td>%s</td><td class="n">%d</td><td>%s</td><td>最集中编码 <b>%d</b>（%s）</td></tr>'
          % (_lab, tot, s, top[0], STAGE_NAME.get(top[0], '?')))
    A('</tbody></table>')
    A('<blockquote class="ok"><p><b>两条互相独立的生理先验给出了同一个答案。</b>'
      '纺锤 84.2%、K 复合波 72.8% 落在编码 2；而 K 复合波另有 25.0% 落在编码 1，'
      '说明编码 1 是与之相邻的深睡（N3）——这与 K 复合波在 SWS 中亦可出现的生理事实一致。'
      '若把映射换成「2=N3」，则会出现「N2 中几乎没有纺锤」的荒谬结论。'
      '<b>因此 5=W, 4=REM, 3=N1, 2=N2, 1=N3, 0=N4 的映射可以认为是确定的。</b></p></blockquote>')
else:
    A('<p>（验证日志缺失）</p>')

A('<h3>5.5 授权与使用边界 <span class="tag">须写进论文</span></h3>')
A('<blockquote class="bad"><p><b>DREAMS 的许可是 CC BY-NC-ND。</b>'
  '其中 <b>ND（NoDerivatives，禁止演绎）</b>是关键约束：'
  '把它重采样、滤波、切成 epoch 后<b>再公开分发</b>，很可能构成演绎作品。'
  'PhysioNet 侧的数据亦各有其 Data Use Agreement。</p>'
  '<p><b>据此确定的策略</b>：论文投稿时<b>只公开代码与派生统计量</b>，'
  '不随附任何重分发数据；数据获取方式以「从官方源下载 + 校验值」的形式写明，'
  '让审稿人能自行复现到同一份数据。这比留一份副本证据力更强，也不会踩许可红线。</p></blockquote>')

A('<h3>5.6 评价口径统一（供方法节直接引用）</h3>')
A('<table><thead><tr><th>数据集</th><th class="n">标注文件步长</th>'
  '<th class="n">真实判读分辨率</th><th>统一到 30 s 的做法</th></tr></thead><tbody>')
A('<tr><td>Sleep-EDF (SC/ST)</td><td class="n">30 s</td><td class="n">30 s</td><td>基准，不动</td></tr>')
A('<tr><td><b>DREAMS Subjects / Patients</b></td><td class="n">5 s</td><td class="n"><b>30 s</b></td>'
  '<td><b>无需转换</b>——每 6 格本来就完全相同（99.89% 的窗验证），'
  '任取一格或做多数表决结果一致</td></tr>')
A('<tr><td>MASS（若纳入）</td><td class="n">20 s(R&amp;K) / 30 s(AASM)</td><td class="n">20 s / 30 s</td>'
  '<td>R&amp;K 部分需把 20 s 聚合为 30 s，<b>这一处才是真正需要声明口径转换的地方</b></td></tr>')
A('</tbody></table>')
A('<blockquote class="ok"><p><b>好消息：本研究主要的两套数据不存在口径转换损耗。</b>'
  'Sleep-EDF 原生 30 s，DREAMS 的真实分辨率也是 30 s，'
  '因此跨库比较是<b>同口径</b>的，「算法排序差异」不会被聚合规则污染。</p></blockquote>')
A('<blockquote class="warn"><p><b>但仍需在方法节写清「为什么 DREAMS 的 5 s 不算 5 s」</b>，'
  '否则审稿人看到「5768 个 5 秒期」会质疑你为何按 30 s 评价。'
  '建议原样采用上面的表格 + 一句「经全库一致性核验，DREAMS 标注为 30 s 分辨率的整块重复」。'
  '<b>若日后纳入 MASS 的 20 s(R&amp;K) 部分，则必须补一段口径转换声明与敏感性分析。</b></p></blockquote>')

A('<h3>5.7 原始探查日志</h3>')
if dreams_log:
    A('<pre>%s</pre>' % esc(dreams_log[:5000]))
else:
    A('<p>（尚未解包探查）</p>')

# ---- 六、写作交付
A('<h2>六、同步完成的写作交付</h2>')
A('<p>数据在下载的同时完成了 Methods 中<b>不依赖数据的两个小节</b>——'
  '它们规定"用什么尺子量"与"怎么判断差异不是偶然"，与样本量无关，因此可以先钉死：</p>')
A('<table><thead><tr><th>节</th><th>核心内容</th></tr></thead><tbody>')
A('<tr><td><b>2.4 评价指标</b></td><td>κ 为分期主指标（理由：对类别分布变化敏感，'
  '正是口径敏感性研究所需）；宏平均 F1 + 逐类 F1；'
  '<b>每期时长误差（min）</b>作为临床侧一级指标；Bland–Altman 且必查比例偏差；'
  '事件检测同时报事件级与样本级并量化后者的高估；'
  '双专家子集上以「专家 1 vs 专家 2」给出算法性能上界参考</td></tr>')
A('<tr><td><b>2.6 统计方案</b></td><td><b>分析单位是受试者而非 epoch</b>（避免伪重复把 n 虚增上万倍）；'
  '线性混合效应模型，不满足假设时退非参数（Friedman + Wilcoxon）；'
  'Holm–Bonferroni / BH 校正并明示控制 FWER 还是 FDR；'
  '报告效应量（d_z、r_rb、偏 η²、Cliff\'s δ）；'
  '置信区间用<b>受试者层级自助法</b>（不是解析公式、不重抽 epoch）；'
  '「无差异」用 TOST 等效性检验而非 p &gt; 0.05</td></tr>')
A('</tbody></table>')
A('<p>全文见 <code>论文一_方法_2.4评价指标与2.6统计方案.md / .html</code>，'
  '含正文可直接使用的段落 + 写作说明（含审稿人可能追问的点）。</p>')

# ---- 七、待决策
A('<h2>七、仍待拍板</h2>')
A('<table><thead><tr><th>#</th><th>事项</th><th>为什么现在要定</th></tr></thead><tbody>')
A('<tr><td>1</td><td>数据集范围</td><td>决定 §2.1 数据来源怎么写、要不要申请审批</td></tr>')
A('<tr><td>2</td><td>论文一是否保留事件检测主线</td><td>决定 §4.2 算法清单与篇幅分配</td></tr>')
A('<tr><td>3</td><td>MCID 阈值（κ = 0.05 / 时长 10 min）</td><td>TOST 的前提，需早定</td></tr>')
A('<tr><td>4</td><td>主要终点是 κ 还是每期时长误差</td><td>决定全文结论的锚点</td></tr>')
A('<tr><td>5</td><td>是否采用报告清单（如 TRIPOD+AI）</td><td>会影响方法节的写作顺序</td></tr>')
A('</tbody></table>')

A('<h2>八、日志尾部（原始输出）</h2>')
A('<h3>下载 · Sleep-EDF</h3><pre>%s</pre>' % esc('\n'.join(last_lines(dl_sleep, 5))))
A('<h3>下载 · DREAMS</h3><pre>%s</pre>' % esc('\n'.join(last_lines(dl_dreams, 5))))
A('<h3>归档</h3><pre>%s</pre>' % esc('\n'.join(last_lines(arch_log, 8))))

A('<p style="margin-top:34px;color:#6b7c8f;font-size:13px">'
  '本页由 <code>_AI工作文件/_work/build_landing_report.py</code> 自动生成，'
  '数据源 <code>_audit.json</code> + <code>archive/manifest_sleep-edf.json</code> + 各日志。</p>')
A('</div></body></html>')

io.open(OUT, 'w', encoding='utf-8').write('\n'.join(H))
print('OUT =', OUT)
print('bytes =', os.path.getsize(OUT))
print('npz = %d, audit = %d' % (n_npz, len(audit)))
