# -*- coding: utf-8 -*-
"""Sleep-EDF Expanded 下载器
- 以 PhysioNet 官方 SHA256SUMS.txt 为权威文件清单（398 条）
- 并发 + 断点续传 + 逐文件 SHA256 校验 + 失败重试
用法: python dl_sleepedf.py
"""
import os, sys, time, hashlib, threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# 数据走 PhysioNet 官方 AWS 开放桶：实测 2.8-3.1 MB/s，而官网只有 ~50 KB/s（60 倍差距）
# 官方通道，内容与 SHA256SUMS 完全一致，可校验
BASE = "https://physionet-open.s3.us-east-1.amazonaws.com/sleep-edfx/1.0.0/"
# 校验清单从 PhysioNet 权威站取（小文件，慢也无所谓）
SUMS_BASE = "https://physionet.org/files/sleep-edfx/1.0.0/"
DEST = r"D:\1-学习（专业）\刘珊（论文，机器学习项目）\脑电分析\N2算法横评_文献集\论文一_工作区\01_数据集\sleep-edf"
LOG = r"D:\1-学习（专业）\刘珊（论文，机器学习项目）\脑电分析\N2算法横评_文献集\_AI工作文件\_work\dl_sleepedf.log"

WORKERS = 6
CHUNK = 1 << 18          # 256 KB
MAX_RETRY = 4

_lock = threading.Lock()
_stat = {"ok": 0, "skip": 0, "fail": 0, "bytes": 0}


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    with _lock:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch(url, dest, expect):
    """下载单个文件；带 Range 续传。返回 'ok' / 'skip' / 'fail'"""
    part = dest + ".part"
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        if expect is None or sha256_of(dest) == expect:
            _stat["skip"] += 1
            return "skip"
        os.remove(dest)          # 校验不过，重下

    for attempt in range(1, MAX_RETRY + 1):
        try:
            done = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {"User-Agent": "Mozilla/5.0 (research data fetch)"}
            if done:
                headers["Range"] = "bytes=%d-" % done
            r = requests.get(url, headers=headers, stream=True, timeout=(20, 180))
            if r.status_code == 416:      # 已完整
                r.close()
            elif r.status_code not in (200, 206):
                raise RuntimeError("HTTP %d" % r.status_code)

            mode = "ab" if (done and r.status_code == 206) else "wb"
            if mode == "wb":
                done = 0
            with open(part, mode) as f:
                for blk in r.iter_content(CHUNK):
                    if blk:
                        f.write(blk)
                        done += len(blk)
            r.close()

            if expect and sha256_of(part) != expect:
                log("  ! SHA256 不符，重下 %s (第%d次)" % (os.path.basename(dest), attempt))
                if os.path.exists(part):
                    os.remove(part)
                continue
            os.replace(part, dest)

            sz = os.path.getsize(dest)
            _stat["ok"] += 1
            _stat["bytes"] += sz
            return "ok"
        except Exception as e:
            if attempt == MAX_RETRY:
                _stat["fail"] += 1
                log("  X 失败 %s : %s" % (os.path.basename(dest), e))
                return "fail"
            time.sleep(2 * attempt)


def main():
    os.makedirs(DEST, exist_ok=True)
    open(LOG, "a", encoding="utf-8").write("\n===== %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))

    log("抓取 SHA256SUMS.txt ...")
    sums_url = SUMS_BASE + "SHA256SUMS.txt"
    txt = requests.get(sums_url, timeout=60).text
    if not os.path.exists(os.path.join(DEST, "SHA256SUMS.txt")):
        open(os.path.join(DEST, "SHA256SUMS.txt"), "w", encoding="utf-8").write(txt)

    jobs = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        h, rel = parts[0], parts[1].lstrip("*").strip()
        jobs.append((rel, h.replace("sha256:", "")))

    # 只取 sleep-cassette 与 sleep-telemetry 下的 edf + 顶层元数据
    keep = [j for j in jobs if j[0].startswith(("sleep-cassette/", "sleep-telemetry/"))
            or j[0] in ("RECORDS", "RECORDS-v1", "SC-subjects.xls", "ST-subjects.xls")]
    log("清单条目 %d（总 %d），开始并发下载（%d 线程）" % (len(keep), len(jobs), WORKERS))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {}
        for rel, h in keep:
            dest = os.path.join(DEST, rel.replace("/", os.sep))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            futs[ex.submit(fetch, BASE + rel, dest, h)] = rel
        for i, fu in enumerate(as_completed(futs), 1):
            fu.result()
            if i % 25 == 0 or i == len(keep):
                el = time.time() - t0
                log("进度 %d/%d   OK=%d SKIP=%d FAIL=%d  已下 %.2f GB  用时 %.0fs"
                    % (i, len(keep), _stat["ok"], _stat["skip"], _stat["fail"],
                       _stat["bytes"] / 1e9, el))
    log("完成: OK=%d SKIP=%d FAIL=%d 新增 %.2f GB 总用时 %.0fs"
        % (_stat["ok"], _stat["skip"], _stat["fail"], _stat["bytes"] / 1e9, time.time() - t0))


if __name__ == "__main__":
    main()
