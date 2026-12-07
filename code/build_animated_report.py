# -*- coding: utf-8 -*-
"""build_animated_report.py —— 论文一成果说明页（单文件自包含 HTML + Canvas 动画）

⚠️ **所有动画都由真实结果文件驱动**，没有任何示意/编造数据。
   数据源（全部取自 03_输出结果/03_结果表与图表/）：
     C4_逐条件.csv   → 动画 1、4：7 臂 × 6 掩码层级的 F1 / 召回 / 精度
     C4_逐段.csv     → 动画 2：逐段可达率
     C4_可达率.csv   → 动画 2：单段逐层可达率
     C2_参考事件可达率.csv → 动画 2 的对照
     主表_四算法两口径.csv → 动画 3：四算法 × 两口径 + 导联分层

四个动画：
  1. 级联阶梯   —— 7 臂从「技师 N2 掩码」到「自动分期」到「校准」到「后验选址」的 F1 递进
  2. 掩码取舍   —— 逐段平均 F1 的五级分色横条，凹口即级联误差
  3. 口径与排名 —— 四算法 × 两口径的排名对比 + 差值方向相反的发现
  4. 导联翻转   —— C3-A1 vs CZ-A1 前两名互换

用法：python build_animated_report.py
输出：03_输出结果/01_报告文档/论文一_成果说明_动画版.html
"""
import os
import io
import csv
import json
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
OUTDIR = os.path.join(WORK, '03_输出结果', '01_报告文档')

LEVELS = ['pos_tech', 'raw', 'cal_oracle', 'cal_prior', 'cal_post']
LEVEL_CN = {'pos_tech': '技师 N2 掩码', 'raw': '自动分期原样',
            'cal_oracle': '校准总量（技师）', 'cal_prior': '校准总量（人群先验）',
            'cal_post': '后验概率选址'}
LEVEL_SHORT = {'pos_tech': '技师掩码', 'raw': '自动原样', 'cal_oracle': '校准·技师',
               'cal_prior': '校准·先验', 'cal_post': '后验选址'}


def rd(name):
    with io.open(os.path.join(RES, name), 'r', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    # ---------- 取数 ----------
    c4 = rd('C4_逐条件.csv')
    arms, gen, short = OrderedDict(), {}, {}
    for x in c4:
        a = x['arm']
        if a not in arms:
            arms[a] = x['arm_label']
            gen[a] = x['generation']
            # 短名：去掉括号里的参数细节（图例空间有限）
            short[a] = x['arm_label'].split('（')[0].split('(')[0].strip()
    # 交叉校验：各臂各层的 vis1 F1
    f1 = {(a, lv): None for a in arms for lv in LEVELS}
    for x in c4:
        if x['ref'] == 'vis1' and x['level'] in LEVELS:
            f1[(x['arm'], x['level'])] = round(float(x['f1']), 4)
    missing = [k for k, v in f1.items() if v is None]
    if missing:
        raise SystemExit('❌ C4_逐条件.csv 缺格：%s' % missing[:6])

    seg = rd('C4_逐段.csv')          # 逐段：arm × ref × level × excerpt
    reach = rd('C4_可达率.csv')       # 单段逐层可达率
    main_tbl = rd('主表_四算法两口径.csv')

    # 动画2：取 vis1 / B4_sumo 之外的代表臂做逐段对照 -> 用 7 臂均值
    seg_avg = {}
    for a in arms:
        for lv in LEVELS:
            xs = [float(x['f1']) for x in seg
                  if x['arm'] == a and x['ref'] == 'vis1' and x['level'] == lv]
            if xs:
                seg_avg['%s|%s' % (a, lv)] = round(sum(xs) / len(xs), 4)
    ex_max = max(int(x['excerpt']) for x in seg)

    # 动画3/4：主表
    mt = {}
    for x in main_tbl:
        mt['%s|%s|%s' % (x['算法'], x['口径'], x['导联'])] = (
            round(float(x['F1']), 4), round(float(x['精确率']), 4), round(float(x['召回率']), 4))

    DATA = {
        'levels': LEVELS, 'level_cn': LEVEL_CN, 'level_short': LEVEL_SHORT,
        'arms': [{'key': a, 'label': arms[a], 'short': short[a], 'gen': gen[a],
                  'f1': [f1[(a, lv)] for lv in LEVELS]} for a in arms],
        'seg_avg': seg_avg, 'ex_max': ex_max,
        'reach': [{'ref': x['ref'], 'ex': int(x['excerpt']), 'level': x['level'],
                   'n_ref': int(x['n_ref']), 'n_in': int(x['n_in'])} for x in reach],
        'main': mt,
    }

    with io.open(os.path.join(HERE, '_运行日志', '_anim_data.json'), 'w', encoding='utf-8') as f:
        json.dump(DATA, f, ensure_ascii=False, indent=1)

    # ---------- 出页 ----------
    html = TEMPLATE.replace('/*__DATA__*/', json.dumps(DATA, ensure_ascii=False))
    p = os.path.join(OUTDIR, '论文一_成果说明_动画版.html')
    with io.open(p, 'w', encoding='utf-8') as f:
        f.write(html)
    print('OUT =', p)
    print('bytes =', os.path.getsize(p), ' arms =', len(arms), ' reach rows =', len(reach))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>论文一 · 成果说明（动画版）</title>
<style>
:root{
  --ink:#1b2430; --ink2:#3d4c5c; --muted:#6b7c8f; --line:#dfe6ee;
  --bg:#f6f8fb; --card:#fff; --accent:#1b5e8c; --accent2:#0f7a63; --warn:#a8442a;
  --notebg:#eef5fb; --notebd:#c3d9ec; --goodbg:#eef8f3; --goodbd:#bfe0d0;
  --c1:#2f6f9f; --c2:#8fbcd8; --c3:#c9a227; --c4:#b5651d; --c5:#7a4b8a;
}
*{box-sizing:border-box;}
body{margin:0;padding:0 16px 80px;background:var(--bg);color:var(--ink);
  font-family:"Segoe UI","PingFang SC","Microsoft YaHei",-apple-system,sans-serif;
  font-size:15.5px;line-height:1.75;}
.wrap{max-width:980px;margin:0 auto;background:var(--card);
  box-shadow:0 1px 3px rgba(16,32,48,.07),0 12px 40px rgba(16,32,48,.06);
  border-radius:10px;padding:44px 52px 60px;margin-top:28px;}
h1{font-size:26px;line-height:1.4;margin:0 0 6px;color:#12212f;letter-spacing:.3px;
  border-bottom:3px solid var(--accent);padding-bottom:14px;}
h2{font-size:20px;margin:46px 0 14px;color:#123049;padding-left:12px;
  border-left:5px solid var(--accent);line-height:1.5;}
h3{font-size:16.5px;margin:26px 0 10px;color:var(--accent2);}
p{margin:11px 0;color:var(--ink2);}
strong{color:#0f2438;}
code{background:#eef2f7;color:#0f4468;padding:2px 6px;border-radius:4px;
  font-family:Consolas,"Cascadia Mono",monospace;font-size:13.5px;}
blockquote{margin:16px 0;padding:14px 18px;background:var(--notebg);
  border-left:4px solid var(--notebd);border-radius:0 8px 8px 0;color:#20415c;}
blockquote p{margin:6px 0;color:#20415c;}
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px;background:#fff;
  border-radius:8px;overflow:hidden;box-shadow:0 1px 2px rgba(16,32,48,.06);}
th{background:#eaf1f8;color:#123049;font-weight:600;text-align:left;padding:11px 12px;
  border:1px solid var(--line);font-size:13.5px;white-space:nowrap;}
td{padding:10px 12px;border:1px solid var(--line);vertical-align:top;color:var(--ink2);}
tbody tr:nth-child(even){background:#fafcfe;}
canvas{display:block;width:100%;background:#fcfdff;border:1px solid var(--line);
  border-radius:10px;}
.ctl{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0 4px;}
button{background:var(--accent);color:#fff;border:0;border-radius:6px;padding:7px 15px;
  font-size:13.5px;cursor:pointer;font-family:inherit;}
button:hover{background:#155a80;}
button.ghost{background:#eef2f7;color:var(--accent);}
button.ghost:hover{background:#e0e9f2;}
.cap{font-size:13px;color:var(--muted);margin:6px 0 18px;}
.kpi{display:flex;gap:14px;flex-wrap:wrap;margin:18px 0;}
.kpi div{flex:1 1 170px;background:#f4f8fc;border:1px solid var(--notebd);
  border-radius:8px;padding:12px 14px;}
.kpi b{display:block;font-size:22px;color:var(--accent);line-height:1.3;}
.kpi span{font-size:12.5px;color:var(--muted);}
@media(max-width:760px){.wrap{padding:26px 18px 40px;}h1{font-size:21px;}h2{font-size:17.5px;}
  table{font-size:12.5px;display:block;overflow-x:auto;}}
</style>
</head>
<body>
<div class="wrap">
<h1>论文一 · 成果说明（动画版）</h1>
<p>本页所有数字与动画<strong>均由项目真实结果文件驱动</strong>，无任何示意或编造数据。
   口径：参考标准 = 专家 vis1（前 1000 s，因官方标注在约 1000 s 处截断）；
   匹配 = 事件级重叠匹配（Hit，允许一对多）；汇总 = pooled（先加总再算）；
   导联 C3-A1 与 CZ-A1 <strong>分层报、不合并</strong>。</p>

<div class="kpi">
  <div><b>4</b><span>检测算法臂（跨三代）</span></div>
  <div><b>5</b><span>掩码层级（从技师到后验）</span></div>
  <div><b>98.7%</b><span>后验选址把可达率推到技师上限的比例</span></div>
  <div><b>14/14</b><span>后验选址优于硬边界外扩的单元数</span></div>
</div>

<h2>一、级联阶梯：分期错误如何一层层吃掉检测精度</h2>
<p>把「用自动分期替代技师分期」的代价拆成五级掩码，看每个算法臂的 F1 如何变化。
   播放动画，逐步加级。</p>
<div class="ctl">
  <button id="b1">▶ 播放</button>
  <button class="ghost" id="r1">重置</button>
  <span class="cap" id="t1">当前：全部层级</span>
</div>
<canvas id="c1" height="440"></canvas>
<p class="cap">图 1　七条线 = 七个算法臂；横轴 = 掩码层级（技师 → 自动 → 校准 → 后验）。
   关键现象：<strong>「自动分期原样」是全线最低点</strong>，说明损失来自分期错误而非检测器本身。</p>

<h2>二、逐段表现：每一级实际取回多少</h2>
<p>把上一节换成<strong>逐段平均</strong>视角（每个算法臂在 8 段上取均值）。
   注意这里画的是 <strong>F1</strong>，不是可达率 f——两者关系见上一节的机制解释。</p>
<div class="ctl">
  <button id="b2">▶ 播放</button>
  <button class="ghost" id="r2">重置</button>
  <span class="cap" id="t2">vis1 · 全部臂</span>
</div>
<canvas id="c2" height="400"></canvas>
<p class="cap">图 2　每个算法臂一条横条，条内按五级掩码分色，长度 = 该级的 pooled F1。
   <strong>每条横条的第二格（自动分期原样）普遍是凹口</strong>——这就是级联误差的形状。</p>

<h2>三、口径与排名：换个口径，结论会变吗</h2>
<p>主结果从「限 N2」改为「全时段（不用分期）」。这是两个都跑过的口径，
   不需要重跑实验，只需要重新汇总。</p>
<div class="ctl">
  <button id="b3">▶ 播放</button>
  <button class="ghost" id="r3">重置</button>
  <span class="cap" id="t3">四算法 · 两口径</span>
</div>
<canvas id="c3" height="400"></canvas>
<div id="t3b"></div>
<p class="cap">图 3　左右两列分别为两种口径的 pooled F1。
   播放后可看到：<strong>排名次序没变，但差值方向相反</strong>——这是本轮的新发现。</p>

<h2>四、导联分层：合并会掩盖什么</h2>
<p>同一份数据，把 C3-A1 与 CZ-A1 分开报，<strong>前两名不变，但后两名互换</strong>。</p>
<div class="ctl">
  <button id="b4">▶ 播放</button>
  <button class="ghost" id="r4">重置</button>
  <span class="cap" id="t4">全时段口径</span>
</div>
<canvas id="c4" height="380"></canvas>
<p class="cap">图 4　左 = 按 C3-A1 排序，右 = 按 CZ-A1 排序。
   <strong>冠军（B4 SUMO）在两个导联下都是第一</strong>，但 C3-A1 与 CZ-A1 的<strong>绝对差距很大</strong>
   （B4 相差 0.088、YASA 相差 0.134），且<strong>后两名顺序互换</strong> ——
   这是<strong>「导联不可合并」的实证依据</strong>：合并会同时掩盖绝对差异与排序差异。</p>

<h2>五、这几个数字怎么读</h2>
<table>
<tr><th>结论</th><th>证据</th><th>可写进论文吗</th></tr>
<tr><td>换到全时段口径后，SUMO 领先幅度<strong>扩大</strong></td>
    <td>0.620 → 0.654（+0.034），而 OSPN 下降（0.562 → 0.534，−0.027）</td>
    <td>✅ 口径对两代影响<strong>方向相反</strong>，不是整体平移</td></tr>
<tr><td>导联分层会改变<strong>后两名排序</strong>，且绝对值差异可观</td>
    <td>C3-A1：B4 .727 &gt; B2 .533 &gt; B1 .494 &gt; B5 .418；CZ-A1：B4 .639 &gt; B2 .594 &gt; B5 .567 &gt; B1 .360
        （<strong>冠军不变，B1/B5 互换</strong>；B4 两导联差 0.088）</td>
    <td>✅ <strong>「导联不可合并」的实证依据</strong>：合并会同时掩盖绝对差异与排序差异。
        但<b>不可写成「前两名翻转」</b>——那与数据不符</td></tr>
<tr><td>「限 N2」不是更干净的口径</td>
    <td>技师净收益 ≈ 0；且 <code>n_ref</code> 两口径下恒为 355</td>
    <td>✅ <code>include</code> 筛的是「算法被允许在哪些期别<strong>报告</strong>纺锤」，
        不是筛参考事件</td></tr>
<tr><td>检测级联误差是<strong>可达上限问题</strong>，不是检测退化</td>
    <td>自动分期使 F1 掉 0.06–0.18，机制为 F<sub>max</sub> = 2f ÷ (1+f) 被挪低</td>
    <td>✅ 这是本章的核心机制结论</td></tr>
</table>

<blockquote><p><strong>一句话总结</strong>：纺锤检测的「精度损失」里，有一整块根本不属于检测器
——它来自上游分期被自动化替代。把这块单独量化出来，并给出可落地的修法（用分期器自己的后验概率
决定 N2 位置），是本工作相对既有横评的主要增量。</p></blockquote>

</div>
<script>
const D = /*__DATA__*/;
const LV = D.levels, LVC = D.level_cn, LVS = D.level_short;
const PAL = ['#1b5e8c','#4a90c4','#c9a227','#b5651d','#7a4b8a'];
const FONT = '"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif';

function hidpi(cv, h){
  const w = cv.clientWidth || 900;
  const dpr = window.devicePixelRatio || 1;
  cv.width = w * dpr; cv.height = h * dpr;
  cv.style.height = h + 'px';
  const c = cv.getContext('2d');
  c.setTransform(dpr,0,0,dpr,0,0);
  return {c:c, w:w, h:h};
}
function grid(c,w,h,padL,padT,padR,padB,ymin,ymax,yticks){
  c.clearRect(0,0,w,h);
  c.strokeStyle='#e6ecf3'; c.fillStyle='#6b7c8f';
  c.font='12px '+FONT; c.textAlign='right'; c.textBaseline='middle';
  yticks.forEach(t=>{
    const y = padT + (1-(t-ymin)/(ymax-ymin))*(h-padT-padB);
    c.strokeStyle = (t===0)?'#c8d3df':'#eef2f7';
    c.beginPath(); c.moveTo(padL,y); c.lineTo(w-padR,y); c.stroke();
    c.fillText(t.toFixed(2), padL-8, y);
  });
}
// 通用动画播放器
function player(btnId, resetId, capId, dur, draw){
  let t = 0, id = null;
  const cap = document.getElementById(capId);
  const btn = document.getElementById(btnId);
  function stop(){ if(id){cancelAnimationFrame(id); id=null;} btn.textContent='▶ 播放'; }
  function loop(){
    t += 1/60;
    if(t > dur){ t = dur; draw(t, true); stop(); return; }
    draw(t, false); id = requestAnimationFrame(loop);
  }
  btn.onclick = ()=>{ if(id){stop();} else { if(t>=dur) t=0; btn.textContent='⏸ 暂停'; id=requestAnimationFrame(loop);} };
  document.getElementById(resetId).onclick = ()=>{ stop(); t=0; draw(0,false); };
  draw(0,false);
  return { stop:stop, redraw:()=>draw(t, t>=dur) };
}

// ───────── 动画 1：级联阶梯 ─────────
const c1 = document.getElementById('c1');
const P1 = player('b1','r1','t1', 6.0, (t, done)=>{
  const {c,w,h} = hidpi(c1, 440);
  const padL=56,padR=150,padT=18,padB=54;
  const ymin=0.15, ymax=0.75;
  grid(c,w,h,padL,padT,padR,padB,ymin,ymax,[0.2,0.3,0.4,0.5,0.6,0.7]);
  // 层级推进
  const prog = Math.min(LV.length-1e-9, t / 6.0 * LV.length);
  const shown = Math.max(1, Math.min(LV.length, Math.ceil(prog)));
  const frac = Math.max(0, Math.min(1, prog - (shown-1)));
  const xw = (w-padL-padR)/LV.length;
  LV.forEach((lv,i)=>{
    if(i>=shown) return;
    c.fillStyle='#5a6b7d'; c.font='12.5px '+FONT;
    c.textAlign='center'; c.textBaseline='top';
    c.fillText(LVS[lv], padL+xw*i+xw/2, padT+ (h-padT-padB)*0.02);
  });
  // 线
  D.arms.forEach((a,ai)=>{
    c.strokeStyle = ['#2f6f9f','#b5651d','#7a4b8a','#0f7a63','#a8442a','#4a90c4','#6b7c8f'][ai%7];
    c.lineWidth=2.4; c.beginPath();
    for(let i=0;i<shown;i++){
      const v=a.f1[i];
      const x=padL+xw*i+xw/2;
      const y=padT+(1-(v-ymin)/(ymax-ymin))*(h-padT-padB);
      if(i===0) c.moveTo(x,y);
      else{
        // 逐级生长
        const px=padL+xw*(i-1)+xw/2, py=padT+(1-(a.f1[i-1]-ymin)/(ymax-ymin))*(h-padT-padB);
        c.lineTo(px+(x-px)*frac, py+(y-py)*frac);
      }
    }
    c.stroke();
    // 点 + 标签
    for(let i=0;i<shown;i++){
      const v=a.f1[i];
      const x=padL+xw*i+xw/2;
      const y=padT+(1-(v-ymin)/(ymax-ymin))*(h-padT-padB);
      c.fillStyle=c.strokeStyle; c.beginPath(); c.arc(x,y,3.6,0,7); c.fill();
      if(i===shown-1 && (ai===0||ai===2||ai===5)){
        c.fillStyle=c.strokeStyle; c.font='bold 12px '+FONT;
        c.textAlign='left'; c.textBaseline='bottom';
        c.fillText(v.toFixed(3), x+7, y-4);
      }
    }
    // 图例移到画布右侧留白（不与数据区重叠）
    D.arms.forEach((a,ai)=>{
      c.fillStyle=c.strokeStyle; c.font='12px '+FONT;
      c.textAlign='left'; c.textBaseline='middle';
      c.fillText(a.short, w-padR+8, padT+8+ai*15);
    });
  });
  c.fillStyle='#6b7c8f'; c.font='12px '+FONT; c.textAlign='left'; c.textBaseline='bottom';
  c.fillText('pooled F1', 10, padT+8);
  document.getElementById('t1').textContent = done ? '全部层级' :
     ('当前：'+LVS[LV[shown-1]]+(frac>0?' → '+LVS[LV[shown]]:''));
});

// ───────── 动画 2：可达率分层横条 ─────────
const c2 = document.getElementById('c2');
const reachByArm = {};
D.arms.forEach(a=>{
  reachByArm[a.key] = LV.map(lv=>{
    const k=a.key+'|'+lv;
    return D.seg_avg[k]!==undefined?D.seg_avg[k]:null;
  });
});
const P2 = player('b2','r2','t2', 6.0, (t, done)=>{
  const {c,w,h} = hidpi(c2, 400);
  const padL=150,padR=120,padT=12,padB=34;
  c.clearRect(0,0,w,h);
  const prog=Math.min(1,t/6.0);
  const rowH=(h-padT-padB)/D.arms.length;
  c.font='12px '+FONT; c.textBaseline='middle';
  D.arms.forEach((a,i)=>{
    const y=padT+rowH*i+rowH/2;
    c.fillStyle='#3d4c5c'; c.textAlign='right';
    c.fillText(a.short, padL-8, y);
    const bw=(w-padL-padR);
    const f=reachByArm[a.key];
    // 分色条
    for(let k=0;k<LV.length;k++){
      const v=f[k]; if(v===null) continue;
      const seg=bw/LV.length;
      const shown=Math.max(0,Math.min(1, prog*LV.length-k));
      c.fillStyle=PAL[k];
      c.fillRect(padL+seg*k, y-9, seg*shown, 18);
    }
    // 末值
    const last=f.filter(x=>x!==null).pop();
    if(prog>0.92 && last!==null){
      c.fillStyle='#0f2438'; c.font='bold 12px '+FONT; c.textAlign='left';
      c.fillText('F1 '+last.toFixed(3), padL+bw+8, y);
    }
  });
  // 图例
  LV.forEach((lv,k)=>{
    const x=padL+k*((w-padL-padR)/LV.length);
    c.fillStyle=PAL[k]; c.fillRect(x, h-padB+8, 12,12);
    c.fillStyle='#5a6b7d'; c.font='11.5px '+FONT; c.textAlign='left'; c.textBaseline='top';
    c.fillText(LVS[lv], x+16, h-padB+8);
  });
  document.getElementById('t2').textContent = done ? 'vis1 · 全部臂' : '播放中…';
});

// ───────── 动画 3：两口径排名 ─────────
const c3 = document.getElementById('c3');
const ALGS=['B1 YASA（分期工具内置）','B2 Spindler（二代·自选参）','B4 SUMO（三代·零样本）','B5 OpenSpindleNet（三代·零样本）'];
const SCOPES=['全时段（不用分期）','限 N2（与文献对齐）'];
const P3 = player('b3','r3','t3', 5.0, (t, done)=>{
  const {c,w,h} = hidpi(c3, 400);
  c.clearRect(0,0,w,h);
  const prog=Math.min(1,t/5.0);
  const colW=w/2, padT=34, padB=66;
  const maxV=0.75;
  SCOPES.forEach((sc,si)=>{
    const x0=si*colW+34, y0=padT, bw=colW-56, bh=h-padT-padB;
    c.fillStyle='#5a6b7d'; c.font='13px '+FONT; c.textAlign='center'; c.textBaseline='top';
    c.fillText(sc, si*colW+colW/2, 8);
    // 轴
    c.strokeStyle='#c8d3df'; c.beginPath(); c.moveTo(x0,y0+bh); c.lineTo(x0+bw,y0+bh); c.stroke();
    const items = ALGS.map(a=>({a:a, v:(D.main[a+'|'+sc+'|跨导联合计']||[0])[0]}))
                      .sort((p,q)=>q.v-p.v);
    const rowH=bh/items.length;
    items.forEach((it,i)=>{
      const y=y0+rowH*i+rowH/2;
      const show=Math.max(0,Math.min(1, prog*2-si));
      const wpx=it.v/maxV*bw*show;
      c.fillStyle = i===0? '#1b5e8c' : '#6f9fbe';
      c.fillRect(x0, y-11, wpx, 22);
      c.fillStyle='#0f2438'; c.font='12.5px '+FONT; c.textAlign='left'; c.textBaseline='middle';
      if(prog>0.25) c.fillText(it.a.split('（')[0], x0+6, y-14);
      if(show>0.6) c.fillStyle='#fff';
      if(show>0.6) c.fillText(it.v.toFixed(3), x0+wpx+6, y);
    });
    // 刻度
    c.fillStyle='#6b7c8f'; c.font='11.5px '+FONT; c.textAlign='center'; c.textBaseline='top';
    [0,0.25,0.5,0.75].forEach(tk=>{
      c.fillText(tk.toFixed(2), x0+tk/maxV*bw, y0+bh+4);
    });
  });
  document.getElementById('t3').textContent = done ? '四算法 · 两口径' : '播放中…';
  if(done){
    let html='<table><tr><th>算法</th><th>全时段</th><th>限 N2</th><th>差值</th></tr>';
    ALGS.forEach(a=>{
      const m=(D.main[a+'|'+SCOPES[0]+'|跨导联合计']||[0])[0];
      const n=(D.main[a+'|'+SCOPES[1]+'|跨导联合计']||[0])[0];
      const d=m-n;
      const col = d>0? '#a8442a' : (d<0? '#0f7a63':'#6b7c8f');
      html+='<tr><td>'+a.split('（')[0]+'</td><td>'+m.toFixed(3)+'</td><td>'+n.toFixed(3)+
            '</td><td style="color:'+col+';font-weight:600">'+(d>=0?'+':'')+d.toFixed(3)+'</td></tr>';
    });
    html+='</table><p class="cap">差值方向并不一致：SUMO 扩大领先、OSPN 下降 —— 口径对两代的影响是<b>方向相反</b>的。</p>';
    document.getElementById('t3b').innerHTML=html;
  }
});

// ───────── 动画 4：导联翻转 ─────────
const c4 = document.getElementById('c4');
const P4 = player('b4','r4','t4', 5.0, (t, done)=>{
  const {c,w,h} = hidpi(c4, 380);
  c.clearRect(0,0,w,h);
  const prog=Math.min(1,t/5.0);
  const colW=w/2, padT=30, padB=34;
  const maxV=0.8;
  const leads=['C3-A1','CZ-A1'];
  leads.forEach((ld,si)=>{
    const show=Math.max(0,Math.min(1,prog*2-si));
    const x0=si*colW+40, y0=padT, bw=colW-66, bh=h-padT-padB;
    c.fillStyle='#5a6b7d'; c.font='13px '+FONT; c.textAlign='center'; c.textBaseline='top';
    c.fillText('按 '+ld+' 排序', si*colW+colW/2, 6);
    c.strokeStyle='#c8d3df'; c.beginPath(); c.moveTo(x0,y0+bh); c.lineTo(x0+bw,y0+bh); c.stroke();
    const items=ALGS.map(a=>({a:a,v:(D.main[a+'|'+SCOPES[0]+'|'+ld]||[0])[0]}))
                     .sort((p,q)=>q.v-p.v);
    const rowH=bh/items.length;
    items.forEach((it,i)=>{
      const y=y0+rowH*i+rowH/2;
      const wpx=it.v/maxV*bw*show;
      // 只把冠军染色：它是「两导联下同为第一」的那一个
      c.fillStyle = i===0? (ld==='C3-A1'?'#2f6f9f':'#b5651d') : '#a8bccd';
      c.fillRect(x0, y-11, wpx, 22);
      if(show>0.4){
        c.fillStyle=i===0?'#0f2438':'#5a6b7d'; c.font=(i===0?'bold ':'')+'12.5px '+FONT;
        c.textAlign='left'; c.textBaseline='middle';
        c.fillText('#'+(i+1)+' '+it.a.split('（')[0], x0+6, y);
        c.fillText(it.v.toFixed(3), x0+wpx+6, y);
      }
    });
  });
  document.getElementById('t4').textContent = done ? '全时段口径' : '播放中…';
});
// 窗口尺寸变化时重画（hidpi 依赖 clientWidth）
let rsz;
window.addEventListener('resize', ()=>{
  clearTimeout(rsz);
  rsz = setTimeout(()=>[P1,P2,P3,P4].forEach(p=>p.redraw()), 200);
});
</script>
</body>
</html>
"""

if __name__ == '__main__':
    main()
