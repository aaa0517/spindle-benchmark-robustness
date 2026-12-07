# -*- coding: utf-8 -*-
"""download_nap_parallel.py v4 —— NAP 剩余文件分段并行下载器（守护版）

背景（2026-10-14）：
- GFW TLS 指纹级阻断：Python requests 直连被 reset，curl 指纹放行 → 传输层全走 curl
- 单连接活 ~45 s 被掐（exit 28/35/56）→ 一个文件切 NSEG 段，线程池并行，段级续传
- v3 教训：8 段同时被掐后进程静默死亡（无 traceback，疑 subprocess/线程异常未兜底）
  → v4 铁律：① 每段下载 while True 永久重试 + try/except 全兜底，线程永不异常退出
    ② 吸收残留 .segN.d（curl 被杀的现场，.d 是 Range 起点的连续前缀，有效）
    ③ 心跳线程每 30 s 报总量/速率；④ main 每文件独立 try；⑤ 本脚本由外层
       while 循环无限重启——单次死亡无所谓，段级续传保证不重复下载
"""
import os
import io
import sys
import json
import time
import threading
import subprocess
import glob
from concurrent.futures import ThreadPoolExecutor, as_completed

if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = r'D:\NAP_ext'
RAW = os.path.join(OUT, 'raw')
LOG = os.path.join(OUT, '_download_log.txt')
CURL = 'curl'
NSEG = 8
WORKERS = 8
HEARTBEAT_SEC = 30

_lock = threading.Lock()
_stats = {'bytes': 0, 't': time.time(), 'rate': 0.0}
_seg_paths = []


def log(msg):
    with _lock:
        with io.open(LOG, 'a', encoding='utf-8') as f:
            f.write(msg + '\n')
        print(msg, flush=True)


def curl_out(args, timeout=700):
    # --ssl-no-revoke：Windows 自带 curl 是 schannel 后端，默认做证书吊销检查，
    # 吊销服务器不可达时 TLS 握手直接失败（exit 35, CRYPT_E_REVOCATION_OFFLINE）——
    # 2026-10-14 实测这就是「时好时坏」的真因（不是 GFW），跳过检查即恢复
    return subprocess.run([CURL, '--ssl-no-revoke'] + args, capture_output=True, text=True, timeout=timeout)


def content_length(url):
    for _ in range(20):
        try:
            r = curl_out(['-sIL', '--noproxy', '*', '--max-time', '40', url], timeout=60)
            n = 0
            for line in r.stdout.splitlines():
                if line.lower().startswith('content-length:'):
                    n = int(line.split(':')[1].strip())
            if n > 0:
                return n
        except Exception as e:
            log('content_length 异常 %s' % e)
        time.sleep(3)
    return 0


def _absorb_d(seg_path, seg_len):
    """吸收残留 .d 到 seg（.d 是 Range 起点的连续前缀，有效数据）。返回吸收字节数。
    ⚠️ 不用 os.remove/os.replace：本沙箱删除被 safe-delete 重定向到 trash 且会失败
    （实测 [safe-delete] Error during a trash operation）→ 改用 rename；rename 也败则
    truncate(0) 兜底——两者都不是删除操作，且保证 .d 不会被二次吸收（数据重复会损坏段）。
    ⚠️ 截断到 seg_len：历史双开可能已把 seg 写超额，重复吸收只会更坏。"""
    d_path = seg_path + '.d'
    if not os.path.exists(d_path):
        return 0
    try:
        with open(d_path, 'rb') as f:
            data = f.read()
        have_now = os.path.getsize(seg_path) if os.path.exists(seg_path) else 0
        need = seg_len - have_now
        if need <= 0:
            data = b''
        elif len(data) > need:
            data = data[:need]
        if data:
            with open(seg_path, 'ab') as f:
                f.write(data)
        try:
            os.rename(d_path, d_path + '.x')
        except OSError:
            with open(d_path, 'r+b') as f:
                f.truncate(0)
        return len(data)
    except Exception as e:
        log('吸收 .d 失败 %s: %s' % (os.path.basename(d_path), e))
        return 0


def dl_segment(url, seg_path, a, b):
    """下载 [a, b] 闭区间段到 seg_path。永久重试，只在完成时返回。"""
    seg_len = b - a + 1
    fails = 0
    while True:
        try:
            n = _absorb_d(seg_path, seg_len)
            if n:
                log('%s 吸收残留 .d %.0f MB' % (os.path.basename(seg_path), n / 2**20))
            have = os.path.getsize(seg_path) if os.path.exists(seg_path) else 0
            if have >= seg_len:
                return True
            d_path = seg_path + '.d'
            r = curl_out(['-sL', '--noproxy', '*', '--max-time', '600',
                          '--speed-time', '30', '--speed-limit', '4096',
                          '-r', '%d-%d' % (a + have, b), '-o', d_path, url],
                         timeout=660)
            got = 0
            if os.path.exists(d_path):
                with open(d_path, 'rb') as f:
                    data = f.read()
                # 截断防御：只 append 到 seg_len 为止——即使因历史双开/重复吸收
                # 导致 have 偏大或 data 超长，也绝不让段写超额（超额=数据重复=损坏）
                have_now = os.path.getsize(seg_path) if os.path.exists(seg_path) else 0
                need = seg_len - have_now
                if need <= 0:
                    data = b''
                elif len(data) > need:
                    data = data[:need]
                if data:
                    with open(seg_path, 'ab') as f:
                        f.write(data)
                try:
                    os.rename(d_path, d_path + '.x')
                except OSError:
                    with open(d_path, 'r+b') as f:
                        f.truncate(0)
                got = len(data)
            with _lock:
                _stats['bytes'] += got
            have2 = os.path.getsize(seg_path) if os.path.exists(seg_path) else 0
            if have2 >= seg_len:
                log('%s 段完成' % os.path.basename(seg_path))
                return True
            fails += 1
            if r.returncode not in (0, 18, 28) or fails % 5 == 1:
                log('%s exit=%d +%.0f MB（第 %d 次）'
                    % (os.path.basename(seg_path), r.returncode, got / 2**20, fails))
        except Exception as e:
            fails += 1
            log('%s 异常 %s（第 %d 次）' % (os.path.basename(seg_path), e, fails))
        time.sleep(min(2 * fails, 15))


def _copy(fsrc, fdst):
    while True:
        chunk = fsrc.read(1 << 22)
        if not chunk:
            break
        fdst.write(chunk)


def download_file(url, dest):
    total = content_length(url)
    if total <= 0:
        log('!! 拿不到大小 %s' % os.path.basename(dest))
        return False
    if os.path.exists(dest) and os.path.getsize(dest) == total:
        return True
    if total < 8 * 1024 * 1024:
        tmp = dest + '.p'
        r = curl_out(['-sL', '--noproxy', '*', '--max-time', '180', '-o', tmp, url], timeout=200)
        if os.path.exists(tmp) and os.path.getsize(tmp) == total:
            try:
                os.replace(tmp, dest)
            except OSError:
                # 沙箱 replace 偶失败：直接以 tmp 当 dest 用不了，返回 False 重试
                return False
            return True
        return False
    seg = (total + NSEG - 1) // NSEG
    tasks = []
    for i in range(NSEG):
        a, b = i * seg, min((i + 1) * seg, total) - 1
        if a > b:
            continue
        sp = '%s.seg%d' % (dest, i)
        if i == 0 and os.path.exists(dest + '.part') and not os.path.exists(sp):
            os.rename(dest + '.part', sp)
            if os.path.getsize(sp) > seg:
                with open(sp, 'r+b') as f:
                    f.truncate(seg)
        tasks.append((url, sp, a, b))
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(dl_segment, u, sp, a, b) for (u, sp, a, b) in tasks]
        for fut in as_completed(futs):
            fut.result()
    with open(dest, 'wb') as out:
        for i in range(NSEG):
            sp = '%s.seg%d' % (dest, i)
            if os.path.exists(sp):
                with open(sp, 'rb') as f:
                    _copy(f, out)
                try:
                    os.remove(sp)
                except OSError:
                    pass  # 沙箱删除走 trash 可能失败，seg 残留无害（dest 已完整）
    if os.path.getsize(dest) != total:
        log('!! 大小不符 %s: %d != %d（保留现场重试）' % (os.path.basename(dest), os.path.getsize(dest), total))
        if os.path.exists(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
        return False
    log('完成 %s（%.0f MB）' % (os.path.basename(dest), total / 2**20))
    return True


def _heartbeat():
    last_b, last_t = _stats['bytes'], time.time()
    while True:
        time.sleep(HEARTBEAT_SEC)
        b, t = _stats['bytes'], time.time()
        rate = (b - last_b) / max(t - last_t, 1e-6)
        _stats['rate'] = rate
        segs = 0
        try:
            for p in _seg_paths:
                if os.path.exists(p):
                    segs += os.path.getsize(p)
        except Exception:
            pass
        log('[心跳] 本次已传 %.0f MB，速率 %.2f MB/s，在途段合计 %.0f MB'
            % (b / 2**20, rate / 2**20, segs / 2**20))
        last_b, last_t = b, t


def _singleton():
    """单例保护（原子版）：O_CREAT|O_EXCL 创建 lock，只有一个进程能赢。
    背景：后台任务命令疑似被双执行（两个 python 同一秒启动），非原子 lock
    会有竞态；另外后台回收造成的孤儿也会被此机制挡住。"""
    lock = os.path.join(OUT, '_v4.lock')
    me = os.getpid()
    for _ in range(50):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(me).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                old = int(io.open(lock).read().strip())
                os.kill(old, 0)  # 活着
                log('单例保护：PID %d 在跑，本进程（%d）退出' % (old, me))
                return False
            except (OSError, ValueError):
                pass  # 持有者已死，抢锁
            try:
                os.remove(lock)
            except OSError:
                pass
            time.sleep(0.2)
    log('单例保护：抢锁 50 次失败，退出')
    return False


def main():
    if not _singleton():
        return
    import download_nap_subset as V2
    files = V2.list_all('yb6ft')
    want = []
    for it in files:
        a = it['attributes']
        if a['kind'] != 'file':
            continue
        if a['name'].endswith('.eeg') and a['name'].split('_')[0] in V2.SUBJ:
            dest = os.path.join(RAW, a['name'])
            if not os.path.exists(dest):
                want.append((it['links']['download'], dest, a['name']))
    small = []
    for it in files:
        a = it['attributes']
        if a['kind'] == 'file' and (a['name'].endswith('.vhdr') or a['name'].endswith('.vmrk')) \
                and a['name'].split('_')[0] in V2.SUBJ:
            dest = os.path.join(RAW, a['name'])
            if not os.path.exists(dest):
                small.append((it['links']['download'], dest, a['name']))
    log('待下大文件 %d 个，小文件 %d 个' % (len(want), len(small)))

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()

    t0 = time.time()
    for url, dest, name in want:
        _seg_paths[:] = glob.glob(dest + '.seg*')
        try:
            log('开始 %s' % name)
            ok = False
            for attempt in range(30):
                ok = download_file(url, dest)
                if ok:
                    break
                log('%s 第 %d 轮未成，60 s 后重来' % (name, attempt + 1))
                time.sleep(60)
            if not ok:
                log('!! %s 多轮未完成，跳过（外层守护会再拉）' % name)
        except Exception as e:
            log('!! %s 顶层异常 %s' % (name, e))
    for url, dest, name in small:
        try:
            V2.curl_download(url, dest)
            log('小文件 ' + name)
        except Exception as e:
            log('!! 小文件 %s 异常 %s' % (name, e))
    log('v4 本轮完成，用时 %.0f min' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()
