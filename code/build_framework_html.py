# -*- coding: utf-8 -*-
# 论文框架 HTML 生成器：把 build_framework.py 的数据渲染成自包含单文件 HTML
# 注意：中文长文本一律用单引号 Python 字符串 + 转义用 html.escape
import os, sys, html
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_framework import GENERAL, TYPES, P1, MISTAKES, ORDER, TODAY

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     '..', '03_输出结果', '01_报告文档'))
OUT = os.path.join(ROOT, '论文写作框架_零基础版.html')

E = html.escape


def esc(t):
    return E(str(t)).replace('\n', '<br>')


# ---------- 通用节 ----------
gen_cards = []
for s in GENERAL:
    how = ''.join('<li><b>%s</b>：%s</li>' % (E(k), E(v)) for k, v in s['how'])
    gen_cards.append('''
<div class="card" id="sec%s">
  <div class="card-h">
    <span class="num">%s</span>
    <div class="ttl"><h3>%s</h3><span class="en">%s</span></div>
    <span class="words">%s</span>
  </div>
  <p class="what">%s</p>
  <ul class="how">%s</ul>
  <p class="pit"><b>⚠️ 坑</b> %s</p>
</div>''' % (s['no'], E(s['no']), E(s['zh']), E(s['en']), E(s['words']),
            E(s['what']), how, E(s['pit'])))

# ---------- 两类论文 ----------
type_blocks = []
for i, t in enumerate(TYPES):
    lines = ''.join('<div class="sl">%s</div>' % E(x) for x in t['struct'])
    pits = ''.join('<li>%s</li>' % E(p) for p in t['pitfalls'])
    cls = 'ta' if i == 0 else 'tb'
    type_blocks.append('''
<div class="typebox %s">
  <h3>%s</h3>
  <p class="target">%s</p>
  <pre class="struct">%s</pre>
  <p class="note">%s</p>
  <div class="pits"><b>最容易翻车的地方</b><ul>%s</ul></div>
</div>''' % (cls, E(t['name']), E(t['target']), lines, E(t['note']), pits))

# ---------- 论文一逐节 ----------
p1_rows = []
for p in P1:
    sec = ('%s %s' % (p['no'], p['sec'])).strip()
    need = p['need']
    cls = 'ok' if need in ('无，可动笔', '—') else ('warn' if need.startswith('⚠️') else '')
    p1_rows.append('''<tr>
  <td class="sec">%s</td>
  <td>%s</td>
  <td class="have">%s</td>
  <td class="need %s">%s</td>
</tr>''' % (E(sec), esc(p['fill']), E(p['have']), cls, E(need)))

# ---------- 错误 ----------
mis = ''.join('''
<div class="mis %s">
  <span class="mn">%s</span>
  <div><b>%s</b><p>%s</p></div>
</div>''' % ('hot' if n == '4' else '', E(n), E(k), E(v)) for n, k, v in MISTAKES)

# ---------- 顺序 ----------
order_rows = ''.join(
    '<tr><td class="st">%s</td><td class="sk">%s</td><td>%s</td></tr>' % (E(s), E(k), E(v))
    for s, k, v in ORDER)

CHECK = [
    '摘要里的每个数字都能在正文找到出处',
    '引言每一条「没人做过」都有「有人提过」做铺垫',
    '方法节能让读者完全复现实验',
    '训练/测试集是<b>按被试</b>划分的',
    'Results 里没有混入解释性句子',
    'Discussion 里没有复述 Results 段落',
    '有独立的局限性段落，且写了 3 条以上',
    '所有图表在正文中都被引用过',
    '参考文献用软件生成，格式统一',
    '无「首次」「填补空白」「国际领先」等夸大表述',
    'Funding 写了国创项目编号',
    'Data Availability 声明已填',
]
checks = ''.join('<li><span class="cb"></span>%s</li>' % c for c in CHECK)

HTML = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>论文写作框架 · 零基础版</title>
<style>
:root{
  --bg:#f7f8fa; --card:#ffffff; --ink:#1a1d21; --ink2:#4a5058; --ink3:#858c96;
  --line:#e3e6ea; --line2:#eef1f4;
  --blue:#2b6cb0; --blue-bg:#ebf3fb; --blue-line:#c8ddf0;
  --red:#c53030; --red-bg:#fdeceb; --red-line:#f5c6c3;
  --green:#2f855a; --green-bg:#eaf6ef; --green-line:#c3e3d1;
  --amber:#b7791f; --amber-bg:#fdf6e6; --amber-line:#eed9a8;
  --violet:#6b46c1; --violet-bg:#f1ecfb; --violet-line:#d6c9f0;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;
  font-size:15px;line-height:1.75;-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:0 24px 80px}

/* header */
header{background:linear-gradient(135deg,#1d3a5f 0%,#2b6cb0 100%);color:#fff;
  padding:44px 0 40px;margin-bottom:32px}
header .wrap{padding-bottom:0}
header h1{margin:0 0 10px;font-size:30px;font-weight:700;letter-spacing:.5px}
header .sub{opacity:.88;font-size:14.5px;line-height:1.8}
header .meta{margin-top:16px;display:flex;gap:10px;flex-wrap:wrap}
header .meta span{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.24);
  border-radius:20px;padding:3px 12px;font-size:12.5px}

/* section titles */
h2.sec{font-size:21px;margin:44px 0 6px;padding-left:12px;border-left:4px solid var(--blue)}
h2.sec .hint{display:block;font-size:13px;font-weight:400;color:var(--ink3);
  margin-top:5px;padding-left:0;line-height:1.7}

/* intro note */
.note-top{background:var(--blue-bg);border:1px solid var(--blue-line);border-radius:10px;
  padding:18px 22px;margin:0 0 8px;font-size:14.5px;line-height:1.85}
.note-top b{color:var(--blue)}
.imrad{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:18px 0 6px}
.imrad .box{background:#fff;border:1.5px solid var(--blue);color:var(--blue);
  border-radius:8px;padding:8px 16px;font-weight:600;font-size:14px}
.imrad .box.head{border-color:var(--ink3);color:var(--ink3);border-style:dashed}
.imrad .arw{color:var(--ink3);font-weight:700}

/* general cards */
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
  padding:18px 22px;margin:12px 0;transition:box-shadow .15s}
.card:hover{box-shadow:0 2px 12px rgba(29,58,95,.07)}
.card-h{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap}
.card-h .num{background:var(--blue);color:#fff;width:26px;height:26px;border-radius:7px;
  display:inline-flex;align-items:center;justify-content:center;font-size:13.5px;
  font-weight:700;flex:none}
.card-h .ttl{display:flex;align-items:baseline;gap:9px;flex:1;min-width:200px}
.card-h h3{margin:0;font-size:16.5px}
.card-h .en{font-size:12.5px;color:var(--ink3);font-style:italic}
.card-h .words{font-size:12px;color:var(--amber);background:var(--amber-bg);
  border:1px solid var(--amber-line);border-radius:12px;padding:2px 10px;white-space:nowrap}
.what{margin:12px 0 10px;color:var(--ink2);font-size:14.5px}
ul.how{margin:0;padding-left:0;list-style:none}
ul.how li{position:relative;padding-left:16px;margin:5px 0;font-size:14px;
  color:var(--ink2);line-height:1.7}
ul.how li:before{content:"";position:absolute;left:3px;top:11px;width:5px;height:5px;
  border-radius:50%;background:var(--blue);opacity:.55}
ul.how li b{color:var(--ink)}
.pit{margin:12px 0 0;background:var(--red-bg);border-left:3px solid var(--red);
  border-radius:0 6px 6px 0;padding:9px 14px;font-size:13.5px;color:#7a2020}
.pit b{color:var(--red)}

/* types */
.typebox{background:#fff;border:1px solid var(--line);border-radius:10px;
  padding:20px 24px;margin:14px 0}
.typebox.ta{border-top:3px solid var(--blue)}
.typebox.tb{border-top:3px solid var(--violet)}
.typebox h3{margin:0 0 6px;font-size:17px}
.typebox.ta h3{color:var(--blue)}
.typebox.tb h3{color:var(--violet)}
.typebox .target{font-size:13px;color:var(--ink3);margin:0 0 14px;font-style:italic}
pre.struct{background:#fbfcfd;border:1px solid var(--line2);border-radius:8px;
  padding:16px 20px;margin:0 0 14px;font-size:13px;line-height:1.9;
  font-family:"SF Mono",Consolas,"Courier New",monospace;white-space:pre-wrap;
  color:var(--ink2);overflow-x:auto}
.sl{white-space:pre-wrap}
.typebox .note{font-size:14px;color:var(--ink2);background:var(--line2);
  border-radius:7px;padding:11px 15px;margin:0 0 12px}
.typebox.ta .note{background:var(--blue-bg)}
.typebox.tb .note{background:var(--violet-bg)}
.pits{font-size:13.5px;color:var(--ink2)}
.pits>b{color:var(--red)}
.pits ul{margin:6px 0 0;padding-left:20px}
.pits li{margin:4px 0;line-height:1.7}

/* table */
table{width:100%;border-collapse:collapse;background:#fff;border-radius:10px;
  overflow:hidden;border:1px solid var(--line);font-size:13.5px;margin:14px 0}
th{background:#f2f5f8;text-align:left;padding:11px 13px;font-weight:600;
  color:var(--ink);border-bottom:1px solid var(--line);font-size:13px;white-space:nowrap}
td{padding:11px 13px;border-bottom:1px solid var(--line2);vertical-align:top;
  line-height:1.7;color:var(--ink2)}
tr:last-child td{border-bottom:none}
tr:hover td{background:#fafbfc}
td.sec{font-weight:600;color:var(--ink);white-space:nowrap}
td.have{color:var(--green);font-size:13px}
td.need{font-size:13px}
td.need.warn{color:var(--amber);font-weight:600}
td.need.ok{color:var(--green)}
td.st{font-weight:600;color:var(--blue);white-space:nowrap}
td.sk{font-weight:600;color:var(--ink);white-space:nowrap}

/* mistakes */
.mis{display:flex;gap:13px;background:#fff;border:1px solid var(--line);
  border-radius:9px;padding:13px 17px;margin:9px 0;align-items:flex-start}
.mis.hot{background:var(--red-bg);border-color:var(--red-line)}
.mis .mn{background:var(--ink3);color:#fff;width:24px;height:24px;border-radius:6px;
  display:inline-flex;align-items:center;justify-content:center;font-size:12.5px;
  font-weight:700;flex:none;margin-top:2px}
.mis.hot .mn{background:var(--red)}
.mis b{font-size:14.5px;color:var(--ink)}
.mis p{margin:3px 0 0;font-size:13.5px;color:var(--ink2);line-height:1.7}

/* checklist */
ul.checks{list-style:none;padding:0;margin:12px 0;display:grid;
  grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:8px}
ul.checks li{background:#fff;border:1px solid var(--line);border-radius:8px;
  padding:10px 14px;font-size:13.5px;color:var(--ink2);display:flex;gap:10px;
  align-items:flex-start;line-height:1.65}
.cb{width:15px;height:15px;border:1.5px solid #c3c9d1;border-radius:4px;flex:none;margin-top:4px}

/* footer quote */
.foot{background:linear-gradient(135deg,var(--blue-bg),#f4f8fc);
  border:1px solid var(--blue-line);border-radius:10px;padding:20px 24px;margin-top:36px}
.foot p{margin:0;font-size:14.5px;color:var(--ink2);line-height:1.9}
.foot b{color:var(--blue)}
@media(max-width:640px){
  header h1{font-size:23px}.wrap{padding:0 14px 60px}
  .card-h .words{display:none}
  table{font-size:12.5px}td,th{padding:8px 9px}
}
</style>
</head>
<body>

<header>
  <div class="wrap">
    <h1>论文写作框架 · 零基础版</h1>
    <div class="sub">给第一次写学术论文的你：从骨架到逐节填写指南</div>
    <div class="meta">
      <span>IMRaD 通用结构</span><span>两类论文差异</span>
      <span>论文一逐节填写</span><span>10 个高频错误</span><span>写作顺序</span>
    </div>
  </div>
</header>

<div class="wrap">

  <div class="note-top">
    <b>先说清楚一件事：学术论文只有一种骨架。</b><br>
    不管你写的是横评、算法创新还是临床研究，结构都是同一个 —— <b>IMRaD</b>：引言 → 方法 → 结果 → 讨论，
    再加头（题目/摘要）和尾（结论/参考文献）。这不是某个期刊的偏好，是整个科学界的共同约定。
    你读过的论文看起来结构各异，只是因为<b>小节划分的粒度不同</b>，骨架本身完全一致。
    <div class="imrad">
      <span class="box head">题目 / 摘要</span><span class="arw">→</span>
      <span class="box">Introduction<br>引言</span><span class="arw">→</span>
      <span class="box">Methods<br>方法</span><span class="arw">→</span>
      <span class="box">Results<br>结果</span><span class="arw">→</span>
      <span class="box">Discussion<br>讨论</span><span class="arw">→</span>
      <span class="box">Conclusion<br>结论</span><span class="arw">→</span>
      <span class="box head">参考文献</span>
    </div>
    <p style="margin:16px 0 0;color:var(--red);font-size:14px">
      <b>⚠️ 最关键的一条：</b>IMRaD 的顺序是<b>读者的阅读顺序</b>，不是你的<b>写作顺序</b>。
      正确的写作顺序见下方第五部分 —— 那一步能省你很多时间。
    </p>
  </div>

  <h2 class="sec">第一部分 · 通用论文结构（逐节指南）
    <span class="hint">按 IMRaD 顺序，每节写明：这一节干什么、具体怎么填、新手最容易踩的坑。字数按中文期刊/学位论文量级，投英文期刊一般要压缩 30% 左右。</span>
  </h2>
  @@GENERAL@@

  <h2 class="sec">第二部分 · 两类论文的结构差异
    <span class="hint">你的两篇论文属于不同类型，结构有实质差别。论文一（横评）对应类型 A，论文二（含优化算法）对应类型 B。</span>
  </h2>
  @@TYPES@@

  <h2 class="sec">第三部分 · 论文一逐节填写指南
    <span class="hint">这一部分是你能立刻动手的部分。每节写明：填什么、你手上已有什么、还缺什么。绿色 = 可以动笔，橙色 = 有待确认的前提。</span>
  </h2>
  <table>
    <thead><tr><th style="width:130px">节</th><th>要填什么</th><th style="width:150px">已备好的素材</th><th style="width:140px">还缺什么</th></tr></thead>
    <tbody>@@P1@@</tbody>
  </table>

  <div class="note-top" style="background:var(--green-bg);border-color:var(--green-line);margin-top:18px">
    <b style="color:var(--green)">现在就能动手的三节</b><br>
    引言第 ①②④ 三段（骨架文件里的对应小节）素材<b>已经完全齐备</b>，不需要等实验结果。
    建议先写第②段「现状」—— 它是纯粹的文献罗列，最容易下笔，写顺了再回头写①和④。
    <br><br>
    <b style="color:var(--green)">卡在实验上的部分</b><br>
    方法 2.1 / 2.3 / 2.5 和结果、讨论、结论都要等实验。但<b>方法节 2.4（评价指标）和 2.6（统计方案）现在就能写</b>，因为不依赖数据。
  </div>

  <h2 class="sec">第四部分 · 新手最容易犯的 10 个错
    <span class="hint">按严重程度排序 —— 第 4 条最致命，属于技术硬伤，审稿人一眼就能抓到。</span>
  </h2>
  @@MISTAKES@@

  <h2 class="sec">第五部分 · 正确的写作顺序（重要）
    <span class="hint">不要从引言开始写。这是新手最常见的时间浪费。</span>
  </h2>
  <table>
    <thead><tr><th style="width:90px">步骤</th><th style="width:190px">做什么</th><th>为什么这个顺序</th></tr></thead>
    <tbody>@@ORDER@@</tbody>
  </table>
  <div class="note-top" style="background:var(--violet-bg);border-color:var(--violet-line);margin-top:16px">
    <b style="color:var(--violet)">核心逻辑</b><br>
    先写<b>不受结果影响</b>的部分（Methods）→ 再写<b>依赖结果</b>的部分（Results / Discussion）→
    最后写<b>必须知道全部结论才能写准</b>的部分（Introduction / Abstract）。
    <br><br>
    <b style="color:var(--violet)">引言为什么最后写</b><br>
    引言第③段（缺口声明）需要你准确说出「前人没做过什么」。只有当你把实验做完、把文献读透之后，
    你才知道那个「没人做过的事」到底是什么。提前写 —— 一定写偏。
  </div>

  <h2 class="sec">附 · 投稿前自检清单</h2>
  <ul class="checks">@@CHECKS@@</ul>

  <div class="foot">
    <p><b>给第一次写论文的你：</b>第一稿写得不好是必然的，所有人都一样。
    先把每一节填满（哪怕文字粗糙），再回头打磨。
    <b>空着不动的章节，永远比写得差的章节更致命。</b></p>
  </div>

</div>
</body>
</html>'''

_REP = {
    '@@GENERAL@@': ''.join(gen_cards),
    '@@TYPES@@': ''.join(type_blocks),
    '@@P1@@': ''.join(p1_rows),
    '@@MISTAKES@@': mis,
    '@@ORDER@@': order_rows,
    '@@CHECKS@@': checks,
}
for _k, _v in _REP.items():
    HTML = HTML.replace(_k, _v)

with open(OUT, 'w', encoding='utf-8') as f:
    f.write(HTML)
print('已生成: %s  (%d 字节)' % (OUT, len(HTML.encode('utf-8'))))
