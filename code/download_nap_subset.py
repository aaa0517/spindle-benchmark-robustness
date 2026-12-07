# -*- coding: utf-8 -*-
"""download_nap_subset.py v2 —— NAP EEG 下载器（curl 传输层版）

⭐ 为什么用 curl 而不是 requests（2026-10-14 实测）：
   对 storage.googleapis.com / api.osf.io 存在 TLS 指纹级阻断——同一时刻
   curl 直连 3/3 成功、Python requests 直连 3/3 被 SSLError reset。
   传输层全部走 curl（-C - 原生断点续传 + --retry 自动重试），
   Python 只负责编排（解析清单、挑文件、调 curl）。

NAP（Ellmore/Mei, OSF chav7）：
  - 原始 EEG 在子节点 yb6ft（BrainVision 三件套，~460 MB/条，只有 suj11–suj32）
  - 人工标注在子节点 h68a3 → Manual Spindle Files（逐被试 txt）
选 8 被试 suj11/12/13/16/17/18/19/20 × 2 天 ≈ 16 条记录 ≈ 7.4 GB → D:\\NAP_ext\\
"""
import os
import io
import sys
import json
import time
import subprocess

# ⚠️ stdout 重包装只在直接运行时做——被其他脚本 import 时会把宿主进程的
# stdout 换掉再关闭，导致宿主 print 抛 "I/O operation on closed file"（v3 实测崩溃）
if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = r'D:\NAP_ext'
RAW = os.path.join(OUT, 'raw')
ANN = os.path.join(OUT, 'annotations')
SUBJ = ['suj11', 'suj12', 'suj13', 'suj16', 'suj17', 'suj18', 'suj19', 'suj20']
LOG = os.path.join(OUT, '_download_log.txt')
CURL = 'curl'

os.makedirs(RAW, exist_ok=True)
os.makedirs(ANN, exist_ok=True)


def log(msg):
    with io.open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')
    print(msg, flush=True)


def curl_text(url, tries=8):
    """GET 文本（API JSON），直连，失败重试。body 落临时文件，stdout 只取状态码。
    404 不重试——抛 Http404（清单末页的正常结束信号）。"""
    tmp = os.path.join(OUT, '_body.tmp')
    for i in range(tries):
        r = subprocess.run([CURL, '-s', '--ssl-no-revoke', '--noproxy', '*', '--max-time', '40',
                            '-o', tmp, '-w', '%{http_code}', url],
                           capture_output=True, text=True, timeout=60)
        code = r.stdout.strip()
        if code == '200' and os.path.exists(tmp):
            with io.open(tmp, 'r', encoding='utf-8', errors='replace') as f:
                return f.read()
        if code == '404':
            raise Http404(url)
        log('curl_text %s -> %s（第 %d 次）' % (url[:80], code or r.stderr[:60], i + 1))
        time.sleep(min(3 * (i + 1), 15))
    raise RuntimeError('curl_text 放弃: ' + url[:80])


class Http404(Exception):
    pass


def curl_download(url, dest, tries=60):
    """大文件下载：-C - 断点续传，--speed 兜底防僵死，成功后原子改名。"""
    tmp = dest + '.part'
    for i in range(tries):
        r = subprocess.run([CURL, '-L', '--ssl-no-revoke', '--noproxy', '*', '-C', '-', '-o', tmp,
                            '--max-time', '900', '--speed-time', '45', '--speed-limit', '10240',
                            url], capture_output=True, text=True, timeout=960)
        if r.returncode == 0:
            os.replace(tmp, dest)
            return
        log('curl_download %s -> exit=%d（第 %d 次，.part 保留续传）'
            % (os.path.basename(dest), r.returncode, i + 1))
        time.sleep(min(4 * (i + 1), 20))
    raise RuntimeError('curl_download 放弃: ' + dest)


def list_all(node_id):
    out, page = [], 1
    while True:
        try:
            body = curl_text('https://api.osf.io/v2/nodes/%s/files/osfstorage/?page=%d' % (node_id, page))
        except Http404:
            log('清单翻页 %d -> 404，列表结束' % page)
            break
        d = json.loads(body)
        data = d.get('data', [])
        if not data:
            break
        out += data
        page += 1
        if page > 50:
            break
    return out


def main():
    # 1) 标注（小文件，全下；已存在跳过）
    ann = json.loads(curl_text('https://api.osf.io/v2/nodes/h68a3/files/osfstorage/'))
    for it in ann.get('data', []):
        a = it['attributes']
        if a['kind'] == 'folder' and 'Manual' in a['name']:
            url = it['relationships']['files']['links']['related']['href']
            out, u = [], url
            while u:
                dd = json.loads(curl_text(u))
                out += dd.get('data', [])
                u = (dd.get('links') or {}).get('next')
            for it2 in out:
                a2 = it2['attributes']
                if a2['kind'] != 'file':
                    continue
                dest = os.path.join(ANN, a2['name'])
                if not os.path.exists(dest):
                    curl_download(it2['links']['download'], dest)
                    log('标注 ' + a2['name'])
    log('标注完成')

    # 2) 信号：yb6ft 根清单，选 SUBJ 的三件套
    files = list_all('yb6ft')
    want = []
    for it in files:
        a = it['attributes']
        if a['kind'] != 'file':
            continue
        sj = a['name'].split('_')[0]
        if sj in SUBJ:
            want.append((it, a))
    log('选中文件数 %d' % len(want))
    for it, a in want:
        dest = os.path.join(RAW, a['name'])
        if os.path.exists(dest):
            continue
        t0 = time.time()
        curl_download(it['links']['download'], dest)
        sz = os.path.getsize(dest) / 2**20
        log('%s  %.0f MB  %.0f s' % (a['name'], sz, time.time() - t0))
    log('全部完成')


if __name__ == '__main__':
    main()
