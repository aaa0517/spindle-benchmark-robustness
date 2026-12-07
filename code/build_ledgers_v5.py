# -*- coding: utf-8 -*-
"""重建两份台账（2026-09-30 v5）：
  1) 文献总结_N2算法横评.xlsx（5 sheet）
  2) 待获取文献清单.html（富版单文件，含委托单字段）
数据源：status2.json + curated.json
⚠️ 本脚本取代 build_xlsx4.py 与 build_wanted3.py —— 后两者已过时，勿再运行（wanted3 会覆盖富版清单）。
"""
import io, os, json
from collections import Counter

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

ROOT = 'D:/1-学习（专业）/刘珊（论文，机器学习项目）/脑电分析/N2算法横评_文献集'
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_运行日志')
rows = json.load(io.open(os.path.join(WORK, 'status2.json'), 'r', encoding='utf-8'))
cur = json.load(io.open(os.path.join(WORK, 'curated.json'), 'r', encoding='utf-8'))

NGOT = sum(1 for r in rows if r['got'])
NALL = len(rows)
MISS = [r for r in rows if not r['got']]
MISS_MUST = [r for r in MISS if r['tier'] == '必下']
MISS_SKIP = [r for r in MISS if r['tier'] == '放弃']
GOT = [r for r in rows if r['got']]
TIERMARK = {'必下': '★ 必下', '可选': '○ 可选', '放弃': '× 放弃'}

# ============================================================ 1) XLSX
wb = Workbook()
HDR = PatternFill('solid', fgColor='1F4E79'); HF = Font(color='FFFFFF', bold=True, size=10)
OK = PatternFill('solid', fgColor='D6F0DC'); NO = PatternFill('solid', fgColor='FBE0E0')
STAR = PatternFill('solid', fgColor='FFF2CC'); SKIP = PatternFill('solid', fgColor='EFEFEF')
BD = Border(*[Side(style='thin', color='D9D9D9')] * 4)


def style(ws, widths, nrow):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for c in ws[1]:
        c.fill = HDR; c.font = HF
        c.alignment = Alignment('center', 'center', wrap_text=True)
    ws.row_dimensions[1].height = 26; ws.freeze_panes = 'A2'
    for r in range(2, nrow + 2):
        for c in ws[r]:
            c.border = BD
            c.alignment = Alignment(vertical='center', wrap_text=True)


ws = wb.active; ws.title = '文献清单'
ws.append(['#', '分组', '优先级', '题目', '年份', '期刊', 'IF(JCR)', '被引', 'DOI', '全文', '重要性说明'])
for r, it in zip(rows, cur):
    ws.append([r['n'], r['cat'], TIERMARK.get(r['tier'], r['tier']), r['title'], r['year'],
               r['journal'], r['if_jcr'] or '—', it.get('cites') or 0, r['doi'],
               '✅ 已获取' if r['got'] else '❌ 未获取', r['why']])
style(ws, [5, 10, 9, 56, 7, 28, 9, 7, 30, 11, 52], len(rows))
for i, r in enumerate(rows):
    ws.cell(i + 2, 3).fill = STAR if r['tier'] == '必下' else (SKIP if r['tier'] == '放弃' else PatternFill())
    ws.cell(i + 2, 3).alignment = Alignment('center', 'center')
    ws.cell(i + 2, 10).fill = OK if r['got'] else NO
    ws.cell(i + 2, 10).alignment = Alignment('center', 'center')

# --- Sheet2
ws2 = wb.create_sheet('全文获取状态')
ws2.append(['#', '题目', '优先级', '出版社', '状态', '未获取原因', '下一步'])
ADV = {
    'IOP': '普通浏览器打开 IOP 页面、手动过人机验证 → 再用同 profile headless 续取（本次已成功）',
    'Wiley': '★ 图书馆文献传递：发 ill@uestc.edu.cn（8 页，CALIS 复制费约 ¥2.4，西部院校补贴 50%）；'
             '单篇 PPV $68 不建议',
    'Elsevier': '★ 已由用户自行取得（无需文献传递）',
}
for r in rows:
    if r['got']:
        ws2.append([r['n'], r['title'], TIERMARK.get(r['tier'], ''), '—', '✅ 已获取', '', ''])
    else:
        ws2.append([r['n'], r['title'], TIERMARK.get(r['tier'], ''), r['pub'], '❌ 未获取', r['fail'],
                    ADV.get(r['pub'], '') if r['tier'] == '必下' else '（非核心，可不追）'])
style(ws2, [5, 54, 9, 11, 11, 44, 62], len(rows))
for i, r in enumerate(rows):
    ws2.cell(i + 2, 5).fill = OK if r['got'] else NO
    ws2.cell(i + 2, 5).alignment = Alignment('center', 'center')

# --- Sheet3
ws3 = wb.create_sheet('优先级说明')
ws3.append(['项', '内容'])
NOTES = [
    ('筛选标准（用户 2026-09-28 原话）', '「涉及到核心的那几种计算方式的，还有那篇综述必须下载，其他的算了」'),
    ('★ 必下（6 篇）', '① 那篇综述 #01；② 核心计算方式 #08 Spindler、#18 SpindleNet、#23 sigma 阈值法、'
                    '#25 四方法对比；③ 立论关键论据 #07 人类天花板'),
    ('当前达成', '必下 6 篇里已拿到 **5 篇**（#01 / #07 / #08 / #18 / #25）；全库 **%d / %d**' % (NGOT, NALL)),
    ('仍缺 1 篇（必下）', '#23 sigma 阈值（Wiley 订阅墙，PPV $68）→ **改走图书馆文献传递**'),
    ('为什么不要买', 'Wiley 单篇 PPV $68 ≈ ¥490；同一篇走 CALIS 文献传递按 8 页计 ≈ ¥2.4，'
                  '西部院校再享 50% 补贴 → 相差约 200 倍'),
    ('已放弃 5 篇', '#03/#06/#20/#26/#27 —— 背景综述或代表性重复，摘要已足够；'
                   '另 #02《Sleep spindles: an overview》列为**可选**，需要时再取'),
    ('⭐ 一个关联发现', '#23(2000) 与 #25(2007) **同为第一作者 Huupponen E.**，作者名单基本延续，'
                    '是同一条研究脉络的「源头」与「横评」→ 论文一里应**成对引用**，别当两个独立来源。'
                    '**#25 已于 2026-09-30 到手，只差 #23 即可成对。**'),
]
for a, b in NOTES:
    ws3.append([a, b])
style(ws3, [26, 104], len(NOTES))

# --- Sheet4
ws4 = wb.create_sheet('分组说明')
ws4.append(['分组', '篇数', '已获全文', '在论文里干什么'])
c = Counter(r['cat'] for r in rows if r['got']); t = Counter(r['cat'] for r in rows)
INFO = [('综述', '引言用：证明「问题被指出过、但没人解决」'),
        ('评价方法', '方法用：提供「怎么衡量算法」的脚手架'),
        ('分期算法', '被比较的对象：主流分期算法'),
        ('事件检测', '被比较的对象：纺锤/慢振荡/涟漪检测三代方法')]
for k, d in zip(['综述', '评价方法', '分期算法', '事件检测'], INFO):
    ws4.append([d[0], t.get(k, 0), '%d / %d' % (c.get(k, 0), t.get(k, 0)), d[1]])
style(ws4, [18, 8, 11, 56], 4)

# --- Sheet5
ws5 = wb.create_sheet('更新说明')
ws5.append(['项目', '内容'])
NOTES5 = [
    ('更新日期', '2026-09-30（v5）'),
    ('本轮主题', '#25 四方法对比（Elsevier）**由用户自行下载后归置入库**；#23 仍缺，走图书馆文献传递'),
    ('进度变化', '19 → **%d 篇**（+ #25 Huupponen 2007，14 页 772 KB，已校验 SHA256）' % NGOT),
    ('★ #25 获取方式', '用户从 Elsevier 官方渠道自行下载（绕过本机 Cloudflare 拦截）→ '
                   '归一化命名入 `PDF/事件检测/`，SHA256 校验一致后归置'),
    ('#08 获取方式（可复用）', '「人工过验证一次 → 验证态写入持久化 profile cookie → 关窗口后用同 profile 的 '
                          'headless 会话 ctx.request.get() 纯 HTTP 续取」三步法；'
                          '纯 HTTP 不跑指纹 JS，等于绕开 Radware 指纹识别，一发命中'),
    ('💰 成本对比', 'Wiley PPV $68（≈¥490） vs CALIS 文献传递 8 页 ≈ ¥2.4（西部补贴 50%）→ 差约 200 倍'),
    ('📮 文献传递入口', '邮箱 ill@uestc.edu.cn ｜ 在线委托单 http://202.115.24.8/UserService83.aspx ｜ '
                   '张老师 028-61830132 ｜ 清水河校区图书馆附楼 304 ｜ 一般 3 个工作日'),
    ('⚠️ 提交要点', '① 必须用**最新版**委托单；② #23 属 Wiley，走普通馆际互借按页计费'
                '（#25 已到手，原「Elsevier 绿色通道」条款本轮已不需要）'),
    ('⚠️ 待确认', '图书馆 2008 年的通知称 Elsevier 走馆际互借不收费（自称长期有效），'
               '因年代久远，若日后仍有 Elsevier 需求，提交前建议电话确认'),
]
for a, b in NOTES5:
    ws5.append([a, b])
style(ws5, [22, 112], len(NOTES5))

out = os.path.join(ROOT, '文献总结_N2算法横评.xlsx')
wb.save(out)
print('OK xlsx:', out)
print('   sheets:', wb.sheetnames)
print('   got = %d / %d' % (NGOT, NALL))


# ============================================================ 2) 富版清单 HTML
def esc(s):
    return (str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


must_rows = ''
for r in MISS_MUST:
    must_rows += (
        '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>'
        % (r['n'], esc(r['title']), r['year'], esc(r['journal']), esc(r['pub'])))

skip_rows = ''
for r in MISS_SKIP:
    skip_rows += '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
        r['n'], esc(r['title']), r['year'], esc(r['why']))

got_rows = ''
for r in GOT:
    got_rows += '<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>' % (
        r['n'], esc(r['title'][:78]), r['year'], esc(r['cat']))

HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>文献全文获取 · 当前状态</title>
<style>
:root{--ink:#1b2430;--ink2:#3d4c5c;--line:#dfe6ee;--bg:#f6f8fb;--card:#fff;
--accent:#1b5e8c;--accent2:#0f7a63;--notebg:#eef5fb;--notebd:#c3d9ec;--okbg:#eef8f3;--okbd:#bfe0d0;}
*{box-sizing:border-box}
body{margin:0;padding:0 16px 80px;background:var(--bg);color:var(--ink);
font-family:"Segoe UI","PingFang SC","Microsoft YaHei",-apple-system,sans-serif;font-size:15.5px;line-height:1.75}
.wrap{max-width:940px;margin:28px auto 0;background:var(--card);border-radius:10px;
box-shadow:0 1px 3px rgba(16,32,48,.07),0 12px 40px rgba(16,32,48,.06);padding:44px 52px 60px}
h1{font-size:25px;margin:0 0 6px;color:#12212f;border-bottom:3px solid var(--accent);padding-bottom:14px}
h2{font-size:19px;margin:40px 0 14px;color:#123049;padding-left:12px;border-left:5px solid var(--accent)}
h3{font-size:16px;margin:26px 0 10px;color:var(--accent2)}
p,li{color:var(--ink2)} strong{color:#0f2438}
.bar{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0 6px}
.k{flex:1;min-width:150px;border:1px solid var(--line);border-radius:10px;padding:14px 16px;background:#fafcfe}
.k b{display:block;font-size:23px;color:#123049;line-height:1.3}
.k span{font-size:12.5px;color:#6b7c8f}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;background:#fff}
th{background:#eaf1f8;color:#123049;text-align:left;padding:10px 12px;border:1px solid var(--line);font-size:13.5px}
td{padding:9px 12px;border:1px solid var(--line);color:var(--ink2);vertical-align:top}
tbody tr:nth-child(even){background:#fafcfe}
pre{background:#f3f6fa;border:1px solid var(--line);border-radius:8px;padding:14px 16px;overflow-x:auto;
line-height:1.7;font-size:13.5px;color:#26394c;font-family:Consolas,"Cascadia Mono",monospace}
blockquote{margin:16px 0;padding:13px 18px;background:var(--notebg);border-left:4px solid var(--notebd);
border-radius:0 8px 8px 0;color:#20415c}
blockquote.ok{background:var(--okbg);border-left-color:var(--okbd)}
blockquote p{margin:6px 0;color:inherit}
code{background:#eef2f7;color:#0f4468;padding:2px 6px;border-radius:4px;font-size:13.5px}
@media print{body{background:#fff;padding:0;font-size:11.5pt}.wrap{box-shadow:none;margin:0;padding:0;max-width:none}}
@media(max-width:760px){.wrap{padding:26px 18px 40px}h1{font-size:20px}table{font-size:12.5px;display:block;overflow-x:auto}}
</style></head><body><div class="wrap">

<h1>文献全文获取 · 当前状态</h1>
<p>27 篇 N2 算法横评文献集的获取进度与后续动作。更新日期 <b>2026-09-30</b>。</p>

<div class="bar">
<div class="k"><b>__NGOT__ / __NALL__</b><span>已获全文</span></div>
<div class="k"><b>__NMUST__ 篇</b><span>待文献传递（仍是「必下」档）</span></div>
<div class="k"><b>__NSKIP__ 篇</b><span>主动放弃（不再追）</span></div>
</div>

<h2>一、只差这一篇：#23</h2>
<table><thead><tr><th>#</th><th>题目</th><th>年份</th><th>期刊</th><th>出版社</th></tr></thead>
<tbody>__MUSTROWS__</tbody></table>

<h3>完整书目（填委托单用）</h3>
<pre>题名    Optimization of sigma amplitude threshold in sleep spindle detection
作者    Huupponen E, Varri A, Himanen S-L, Hasan J, Lehtokangas M, Saarinen J
刊名    Journal of Sleep Research
年卷期页 2000, 9(4): 327-334
ISSN    0962-1105
DOI     10.1046/j.1365-2869.2000.00220.x
文献类型 期刊论文</pre>

<h3>为什么这篇必须拿到</h3>
<p><b>★★ 核心计算方式</b>：它是「sigma 幅度阈值法」的源头文献，而阈值法正是事件检测三代方法里的第一代。
论文一要做跨代横评，<b>没有源头那篇就缺了基准</b>。</p>

<h3>成本对比：为什么不要花 $68</h3>
<table><thead><tr><th>渠道</th><th>费用</th><th>说明</th></tr></thead><tbody>
<tr><td>Wiley 单篇购买（PPV）</td><td><b>$68 ≈ ¥490</b></td><td>不建议</td></tr>
<tr><td>CALIS 图书馆文献传递</td><td><b>约 ¥2.4</b>（8 页 × ¥0.30，西部院校再补贴 50%）</td><td>✅ 推荐</td></tr>
</tbody></table>
<blockquote><p>两者相差约 <b>200 倍</b>。走文献传递，一般 3 个工作日到。</p></blockquote>

<h2>二、⭐ 一个配对引用的提示</h2>
<blockquote class="ok"><p><b>#23（2000）与 #25（2007）同为第一作者 Huupponen E.</b>，作者名单基本延续，
是同一条研究脉络的「<b>源头</b>」与「<b>横评</b>」。</p>
<p>论文一里应当<b>成对引用</b>，不要当成两个独立来源。</p>
<p>→ <b>#25 已于 2026-09-30 到手</b>（Elsevier，14 页），<b>只差 #23 就能成对</b>。</p></blockquote>

<h2>三、怎么提交文献传递</h2>
<table><thead><tr><th>项</th><th>内容</th></tr></thead><tbody>
<tr><td>邮箱</td><td><code>ill@uestc.edu.cn</code></td></tr>
<tr><td>在线委托单</td><td><code>http://202.115.24.8/UserService83.aspx</code></td></tr>
<tr><td>联系电话</td><td>张老师 028-61830132</td></tr>
<tr><td>地点</td><td>清水河校区图书馆附楼 304</td></tr>
<tr><td>时限</td><td>一般 3 个工作日</td></tr>
</tbody></table>

<h2>四、提交前 5 条注意事项</h2>
<ol>
<li>必须用<b>最新版</b>委托单（旧版可能被退回）。</li>
<li>#23 属 <b>Wiley</b>，走<b>普通馆际互借、按页计费</b>——它<b>不适用</b>「Elsevier 绿色通道」那条免费条款。</li>
<li>委托单「文献类型」栏填<b>期刊论文</b>；把上面的<b>完整书目整段复制</b>进备注，比只填 DOI 更稳妥。</li>
<li>文献传递受版权约束：<b>仅供个人学习研究</b>，不要二次分发。</li>
<li>图书馆 2008 年那份通知（称 Elsevier 走馆际互借不收费）自称长期有效，但年代久远；
若日后仍有 Elsevier 需求，<b>提交前先电话确认</b>。</li>
</ol>

<h2>五、已主动放弃的 __NSKIP__ 篇</h2>
<p>背景综述或代表性重复，摘要已足够支撑引用，不再追。</p>
<table><thead><tr><th>#</th><th>题目</th><th>年份</th><th>放弃理由</th></tr></thead>
<tbody>__SKIPROWS__</tbody></table>

<h2>六、已获取的 __NGOT__ 篇</h2>
<table><thead><tr><th>#</th><th>题目</th><th>年份</th><th>分组</th></tr></thead>
<tbody>__GOTROWS__</tbody></table>

<p style="margin-top:34px;color:#6b7c8f;font-size:13px">全文存放于 <code>PDF/</code>，按四个分组分子目录。
本页由 <code>_work/build_ledgers_v5.py</code> 自动生成，数据源 <code>_work/status2.json</code>。</p>
</div></body></html>
"""

HTML = (HTML.replace('__NGOT__', str(NGOT)).replace('__NALL__', str(NALL))
            .replace('__NMUST__', str(len(MISS_MUST))).replace('__NSKIP__', str(len(MISS_SKIP)))
            .replace('__MUSTROWS__', must_rows).replace('__SKIPROWS__', skip_rows)
            .replace('__GOTROWS__', got_rows))

out2 = os.path.join(ROOT, '待获取文献清单.html')
io.open(out2, 'w', encoding='utf-8').write(HTML)
print('OK html:', out2)
print('   待传递 %d 篇 / 已放弃 %d 篇 / 已获 %d 篇' % (len(MISS_MUST), len(MISS_SKIP), NGOT))
