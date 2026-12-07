# -*- coding: utf-8 -*-
"""DREAMS 数据集下载器（Zenodo record 2650142）
- 只取论文需要的 5 个包（其余 REM / PLM / Apnea 不下）
- 断点续传 + MD5 校验（Zenodo 官方 md5 已硬编码）
用法: python dl_dreams.py
"""
import os, time, hashlib, threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

REC = "https://zenodo.org/records/2650142/files/"
DEST = r"D:\1-学习（专业）\刘珊（论文，机器学习项目）\脑电分析\N2算法横评_文献集\论文一_工作区\01_数据集\dreams"
LOG = r"D:\1-学习（专业）\刘珊（论文，机器学习项目）\脑电分析\N2算法横评_文献集\_AI工作文件\_work\dl_dreams.log"

# 文件名 -> (官方 md5, 用途)
FILES = {
    "DatabaseSubjects.rar":   ("2317b904a9f7fd07ce7eeb2c78f7d3a8", "20 健康夜 R&K+AASM 双标注"),
    "DatabasePatients.rar":   ("18e361cb74277c5feef1a364a1e6837d", "27 病患夜 双标注"),
    "DatabaseSpindles.rar":   ("2f8a101194e133dd4324f21047dce579", "8x30min 双专家纺锤标注"),
    "DatabaseKcomplexes.rar": ("0bfc5bde8e36bcb1edcded50077423de", "5x30min 双专家 K 复合波"),
    "DatabaseArtifacts.rar":  ("7947989e047cdc7ae5c32e29bf9aeb75", "20x15min 逐类伪迹标注"),
}
WORKERS = 3
CHUNK = 1 << 18
MAX_RETRY = 4

_lock = threading.Lock()


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + msg
    with _lock:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch(name, expect, use):
    dest = os.path.join(DEST, name)
    part = dest + ".part"
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        if md5_of(dest) == expect:
            log("跳过（已存在且校验通过）: %s" % name)
            return "skip"
        os.remove(dest)

    for attempt in range(1, MAX_RETRY + 1):
        try:
            done = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {"User-Agent": "Mozilla/5.0 (research data fetch)"}
            if done:
                headers["Range"] = "bytes=%d-" % done
            r = requests.get(REC + name + "?download=1", headers=headers,
                             stream=True, timeout=(20, 300))
            if r.status_code == 416:
                r.close()
            elif r.status_code not in (200, 206):
                raise RuntimeError("HTTP %d" % r.status_code)
            mode = "ab" if (done and r.status_code == 206) else "wb"
            if mode == "wb":
                done = 0
            t0, mark = time.time(), 0
            with open(part, mode) as f:
                for blk in r.iter_content(CHUNK):
                    if blk:
                        f.write(blk)
                        done += len(blk)
                        if done - mark > (100 << 20):      # 每 100 MB 报一次
                            mark = done
                            log("  %s  %.0f%% (%.2f/%.2f GB) %.1f MB/s"
                                % (name, done * 100.0 / TOTAL_EXPECT.get(name, done),
                                   done / 1e9, TOTAL_EXPECT.get(name, done) / 1e9,
                                   done / max(time.time() - t0, 1e-6) / 1e6))
            r.close()

            if md5_of(part) != expect:
                log("  ! MD5 不符，重下 %s (第%d次)" % (name, attempt))
                if os.path.exists(part):
                    os.remove(part)
                continue
            os.replace(part, dest)
            log("✔ %s 完成 %.2f GB  [%s]" % (name, os.path.getsize(dest) / 1e9, use))
            return "ok"
        except Exception as e:
            if attempt == MAX_RETRY:
                log("X %s 失败: %s" % (name, e))
                return "fail"
            time.sleep(2 * attempt)


TOTAL_EXPECT = {
    "DatabaseSubjects.rar": 1095949755,
    "DatabasePatients.rar": 1700000000,
    "DatabaseSpindles.rar": 47200000,
    "DatabaseKcomplexes.rar": 46400000,
    "DatabaseArtifacts.rar": 51100000,
}

if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    open(LOG, "a", encoding="utf-8").write("\n===== %s =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log("开始下载 DREAMS 5 个包（约 3 GB）")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch, n, m, u) for n, (m, u) in FILES.items()]
        for f in as_completed(futs):
            f.result()
    log("全部结束，用时 %.0fs" % (time.time() - t0))
