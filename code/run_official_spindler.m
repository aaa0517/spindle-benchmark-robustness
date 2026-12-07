function out = run_official_spindler(inFile, outFile)
% run_official_spindler —— 用**官方 MATLAB 版** spindler 在一段 EEG 上检测纺锤
%
% 用途：核验本文 Python 移植版（spindler.py）与官方实现的等价性。
%   审稿风险点：原论文发布的是 MATLAB 工具箱，本文用的是 Python 移植，
%   若不核验，读者无法判断移植是否忠实。
%
% 输入
%   inFile   : .mat，含 x（单声道 double、100 Hz）与 fs
%   outFile  : 输出 .mat，含全网格的 events（秒）
%
% ⚠️ 参数对齐：官方 spindler() 的第 5 个参数若传 [] 会报 fieldnames 错，
%    必须传 struct()。此处**显式传入与 Python 移植版一致的参数**，
%    否则比对的不是「同一配置下两个实现」，而是「两套不同配置」。

here = fileparts(mfilename('fullpath'));

% ⚠️⚠️ shim 必须**最先**加入路径：它把旧名 pop_eegfiltnew 映射到新版 pop_eegfilt。
%   若 EEGLAB 路径在前，MATLAB 会先找到同名/更新的实现，shim 失效。
addpath(here);          % 含 pop_eegfiltnew.m

% ⚠️ 官方 spindler 依赖 EEGLAB 的两个函数：
%     eeg_emptyset()（建标准 EEG 结构）、pop_eegfiltnew()（FIR 滤波）
%   故必须先把 EEGLAB 加入路径，否则报「函数或变量 eeg_emptyset 无法识别」。
eeglabDir = fullfile(here, 'eeglab');
if exist(eeglabDir, 'dir')
    addpath(genpath(eeglabDir));
    fprintf('已加入 EEGLAB 路径: %s\n', eeglabDir);
else
    error('找不到 EEGLAB 目录：%s', eeglabDir);
end

repo = fullfile(here, 'EEG-Spindles-master', 'spindler');
addpath(genpath(repo));
% ⚠️ 不能在此处 rmpath(here)：shim 必须在 spindler() 运行期间保持在路径上，
%   否则 pop_eegfiltnew 无人解析。批次跑完后由驱动端 exit 自动清理。

m = load(inFile);
data = double(m.x(:)');
fs   = double(m.fs);
if numel(fs) > 1
    fs = fs(1);            % ⚠️ MATLAB 无「表达式 if else 内联」写法，必须分行
end
fprintf('信号 %.1f s (%d 样本) @ %g Hz\n', length(data)/fs, length(data), fs);

% ── 显式指定参数：与 Python 版（spindler.py）对齐 ──────────────────────
p = struct();
% ⚠️ params.name 不在默认参数里，由官方驱动脚本（runSpindler.m 等）负责填，
%   只用于画图标题。直接调 spindler() 必须自己补，否则 spindlerGetParameterCurves
%   读 params.name 报「无法识别的字段」。
p.name = 'verify';
% 官方字段名：spindlerAtomsPerSecond / spindlerThresholds / ...
p.spindlerAtomsPerSecond      = 0.01:0.01:0.4;   % Python: N_GRID
p.spindlerThresholds          = [0, power(10, -5:1:-2), 0.02:0.01:0.1, 0.2:0.1:1];
p.spindlerGaborFrequencyResolution = 0.5;
p.spindlerGaborScales         = [0.125, 0.25, 0.5];
p.spindlerFilterFrequencies   = [0.3 35];            % 与统一预处理一致
p.spindleLengthMin            = 0.5;                 % Python: MIN_LENGTH
p.spindleLengthMax            = 3.0;                 % Python: MAX_LENGTH
p.spindleSeparationMin        = 0.25;                % Python: MIN_SEPARATION
p.spindleFrequencyRange       = [11 17];             % Python: FREQ_RANGE

% ⚠️ 依据官方 processParameters/getStructureParameters 的实现：
%   参数值是**裸数值**直接放进 struct（p = mystruct.(myfield)），
%   四元组 {value, classes, ...} 只是 defaults 的内部表示，不用于传参。
%   （曾误按四元组包装 → validateattributes 报「其类型为 struct」。）

t0 = tic;
[spindles, addInfo, params] = spindler(data, fs, [], '', p);
fprintf('官方版耗时 %.1f s\n', toc(t0));

[numAtoms, numThresholds] = size(spindles);
fprintf('网格 %d × %d = %d 组\n', numAtoms, numThresholds, numAtoms*numThresholds);

out = struct();
out.numAtoms = numAtoms;
out.numThresholds = numThresholds;
out.atomsPerSecond = [spindles.atomsPerSecond];
out.threshold = [spindles.threshold];
out.numberSpindles = reshape([spindles.numberSpindles], numAtoms, numThresholds);
out.events = cell(numAtoms, numThresholds);
for k = 1:numAtoms
    for j = 1:numThresholds
        out.events{k, j} = spindles(k, j).events;
    end
end
out.warn = addInfo.warningMsgs;

save(outFile, 'out', '-v7');
ns = out.numberSpindles(:);
fprintf('检出数 %d ~ %d，中位 %.0f\n', min(ns), max(ns), median(ns));
fprintf('已写出 %s\n', outFile);
end
