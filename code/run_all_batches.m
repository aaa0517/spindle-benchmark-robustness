% run_all_batches —— 依次对 8 段信号跑官方 spindler，输出到 mat_out/
here = fileparts(mfilename('fullpath'));
inDir  = fullfile(here, 'mat_in');
outDir = fullfile(here, 'mat_out');
if ~exist(outDir, 'dir'); mkdir(outDir); end
for k = 1:8
    inFile  = fullfile(inDir,  sprintf('excerpt%d.mat', k));
    outFile = fullfile(outDir, sprintf('excerpt%d_official.mat', k));
    if exist(outFile, 'file')
        fprintf('=== excerpt%d 已有输出，跳过 ===\n', k);
        continue;
    end
    fprintf('=== excerpt%d 开始 ===\n', k);
    run_official_spindler(inFile, outFile);
end
disp('全部完成');
