# libbayes

自家 C Bayesian inference library，零依賴（只用 libm；OpenMP 可選，`OPENMP=0` 移除），俾欣欣研究用。
唔係 Stan 替代品：每一層用已知 posterior／理論值驗證，先至算完成。

## Phase 1（2027-01-01 完成）
- Scalar reverse-mode autodiff tape（動態擴容、stable log1pexp）
- Log densities：normal、student-t、bernoulli-logit、poisson-log
- HMC sampler（固定 step size、divergence 計數）
- 診斷：R-hat、ESS（Geyer initial monotone）、posterior mean/sd
- 測試全 PASS：gradient vs finite diff 誤差 1.9e-10；
  normal-normal conjugate posterior 對 exact 解；
  logistic regression 參數回收；ESS 對 iid／AR(1) 理論值

已知限制：
- ESS 喺強 antithetic chain 可以大過總樣本數（HMC 震盪），
  Phase 2 要同 Stan 嘅 ESS 對照校準，唔好直接引用誇張值。
- Step size 人手定；無 mass matrix；無約束變換。

## Phase 2（2027-01-01 完成）
- NUTS（Hoffman & Gelman Alg. 6）+ dual-averaging step size adaptation
  + diagonal mass matrix（Stan 式 window schedule）
- SBC 測試：200 次 replication rank histogram chi2=8.60（df=9），
  sampler 正確性有統計證據，唔係靠感覺
- 相關 Gaussian（10 維、scale ratio 28x、corr 0.8）：參數回收 PASS、
  零 divergence；但 min ESS=137、max R-hat=1.020——diagonal mass
  matrix 修唔到 correlation，呢個係已知邊界，dense mass 排 Phase 4
- ESS 對照 Stan 校準未做（本機無 Stan），誇張 ESS 值仍然唔引用

## Phase 3（2027-01-01 完成）
- 約束變換 + log Jacobian：positive（exp）、bounded（logit）、
  simplex（stick-breaking，log|J| 對 numeric determinant 誤差 <1e-5）
- Hierarchical partial pooling 範例：11 組、non-centered、
  sufficient statistics；mu/tau 回收，細 n 組 shrinkage 方向正確
- Neal's funnel 對照：centered v mean=0.86/sd=2.56（有偏），
  non-centered v mean=-0.17/sd=3.04（真值 0/3）——參數化影響有實測
- Correlation/LKJ 變換要 matrix 層，排 Phase 4

## Phase 4（2027-01-01 完成）
- Matrix 層：Cholesky、三角求解、MVN logpdf 連 analytic gradient
  （grad_mu、grad_L 對 finite diff 誤差 2.4e-10）
- LKJ correlation：partial-correlation Cholesky 參數化上 tape，
  log Jacobian 對 numeric determinant 驗證（n=3 完全吻合）
- Dense mass matrix：warmup covariance 估計 + shrinkage + jitter
  fallback；相關 Gaussian min ESS 137 -> 686（5x），R-hat 1.020 -> 1.004
- MVN posterior end-to-end sampling 對理論 sd 驗證

## Phase 5（2027-01-01 完成）
- Python binding（ctypes）：python/bayes.py，NUTS + R-hat/ESS
- Built-in hierarchical logistic model（C analytic gradient，
  唔經 Python callback，快約 4x；callback 版保留俾自訂模型）
- Ledger 校準：python/ledger_calibration.py，<60 scored calls
  拒絕 fit（record-only 規則）；合成數據驗證 beta 回收
- 已知：hierarchical logistic geometry 難，ESS ~100/2000 draws，
  結果要連 ESS 一齊報告，唔好只報 posterior mean

## Phase 6（2027-01-01 完成）：Bayes 深化
Repo 名 c-ml-bayes，Bayes 係招牌，呢期集中補齊推斷方法同模型檢查。

- 近似推斷 src/vi.c：ADVI mean-field + full-rank（reparameterization
  gradient + Adam）、Laplace（L-BFGS MAP + numeric Hessian）、
  Pathfinder 簡化版（L-BFGS 路徑上逐點 diagonal-Laplace ELBO 揀最佳；
  同原版差異：無 full inverse-Hessian 路徑估計、無 importance
  resampling、單路徑唔係 multi-path）
  - 驗證（相關 Gaussian rho=0.8）：Laplace/Pathfinder 對 exact 解；
    ADVI mean-field sd~0.64 低估真值 1.0（理論 sqrt(1-rho^2)=0.6，
    低估 variance 係 mean-field 預期行為，唔係 bug）；
    full-rank 回收 cov01=0.82（真 0.8）
- MCMC 擴充 src/mcmc.c：adaptive MH（Haario covariance adaptation）、
  coordinate slice sampling、Gibbs（Normal conjugate 示範）
- 模型庫 src/models2.c：GLM logistic/Poisson/negative-binomial、
  robust Student-t regression、local-level state-space（Kalman）、
  GP regression exact marginal likelihood（hyperparameter 可 NUTS）、
  2-component normal mixture
  - 參數回收全部 PASS；robust-t 喺 5% outlier 下 beta 誤差 <0.02
  - 警告：mixture 有 label switching，post-processing 要按 mu 排序識別；
    GP 係 O(n^3)，n 大要用近似（未做）
- 模型檢查 src/checks.c：posterior/prior predictive check（Bayesian
  p-value）、PSIS-LOO（Pareto k 診斷，PWM GPD fit）、WAIC、E-BFMI、
  divergence 報告
  - PSIS-LOO 對 exact LOO（normal mean 模型）：-43.68 vs -43.72，
    p_loo=0.99（真 1），max k=0.038
- SBC 框架 src/sbc.c：通用 harness（prior sampler + simulator +
  fit callback），rank histogram chi2
  - 正確 sampler chi2=7.05（df=9）；故意偏移 +0.8 嘅錯誤 sampler
    chi2=608——分辨能力實證
- Python binding 擴充：advi/laplace/pathfinder/mh_sample/
  slice_sample/loo_psis/waic

已知限制：
- ADVI 偏差：mean-field 低估 variance、full-rank 仍假設 Gaussian，
  多峰/skew posterior 唔啱；ELBO 係隨機估計，唔好跨模型直接比較
- Pathfinder 係簡化版，唔好同 Stan 嘅 Pathfinder 混為一談
- PSIS GPD 用 PWM 估計（原版用 Zhang-Stephens），k 接近 0.7 邊界時
  要保守解讀；k>0.7 嘅 observation 應該 refit 或 moment matching（未做）
- models2 部分模型 gradient 用 finite difference（negbin/robust/
  state-space/GP/mixture），dim 大時慢；GLM logistic/Poisson 係 analytic

## 路線圖
- 之後：同 libml 整合、ESS 對照 Stan、GP 近似（inducing points）、
  moment-matching LOO、Stan 式 Pathfinder

## 用法
    make test

## Batch models（2027-01-01）：全 C logpost，修 callback 輸項
Benchmark 發現 NUTS 經 Python callback（logistic n=2000,P=11）89.1s、
ESS/s=10，輸手寫 numpy HMC（7.75s、ESS/s=35）——邊界穿越食晒 C 優勢。
新 `src/models_batch.c`：data 一次傳入 copy（X transpose 做 Xt[P][n]），
logpost+gradient 全 C，Python 只入 data、出 draws。

- C API：`bayes_batch_model_new(family,y,X,t_idx,n,P,G,prior_sd)` /
  `bayes_batch_model_free` / `bayes_batch_model_dim` /
  `bayes_batch_logpost`（BayesLogPost 簽名）/
  `bayes_nuts_sample_batch(model,cfg,init,out)`（cfg.dim 忽略，由 model
  決定；cfg=NULL 用預設 4 chains/1000/1000/target 0.8）。
  Family：`BAYES_BATCH_LOGISTIC/POISSON/LINEAR/NEGBIN/ROBUST_T/HIER_LOGISTIC`。
- Logistic/Poisson/linear analytic gradient，blocked Xt axpy/dot；
  `models_batch.o` 單獨 `-ffast-math -fno-math-errno -fPIC` 編譯
  （Makefile BATCH_CFLAGS，CI CFLAGS override 仍生效），exp/log 向量化
  （libmvec AVX2/AVX-512）。Prior：beta ~ N(0,prior_sd^2)，預設 2.5
  （var 6.25，同 models2.c）；linear theta=[beta,log_sigma]，
  log_sigma ~ N(0,2^2)。
- NegBin/robust-t/hier dispatch 現有 logpost（前兩者 numeric gradient，
  prior 沿用現有：negbin beta sd 2.5、robust-t beta sd 5、hier beta
  sd 1）；傳非預設 prior_sd 俾 dispatch family 會 fail（C 回 NULL、
  Python raise），唔靜靜忽略。
- Python：`bayes.nuts_sample_model(family,y,X,groups=None,prior_sd=2.5,
  chains=4,warmup=1000,draws=1000,target_accept=0.8,seed=2027,
  dense_mass=False,init=None)`，回傳同 `nuts_sample` 一樣 dict。
- 精度（tests/test_batch.c）：batch vs scalar logpost+grad scaled
  relative diff logistic 6.3e-16、Poisson 1.9e-15（容差 1e-9）；
  linear grad vs finite diff 4.8e-11；dispatch 三家同現有 logpost
  bitwise 相同；NUTS logistic/linear 參數回收 PASS。
- 實測（同 benchmark 設定 n=2000,P=11,4 chains,warmup 500,draws 1000,
  seed=3；VM 共享 CPU 時間浮動）：14.6–18.3s（多次量度，VM 越跑越慢）、min ESS=1379、
  ESS/s≈75–95、accept 0.796、0 divergence、max R-hat 1.004。
  對照 callback 版 89.1s/ESS/s=10、numpy HMC 7.75s/ESS/s=35：
  ESS/s 反超約 2.1–2.7x（wall time 仍長過 HMC，因為 NUTS 出多約 5x ESS）。
  dense_mass=True：12.7s、ESS/s≈91。單次 logpost eval ~21us
  （scalar 版 ~160us），NUTS 時間由 eval 數（~120/iteration）主導。
- 限制：單一 model 唔可以俾多個 thread 同時 call `bayes_batch_logpost`
  （scratch 喺 model 入面，一 thread 一個 model）；經
  `bayes_nuts_sample_batch` 跑 chains 則自動每 chain 一個 clone 並行
  （見下節）。-ffast-math 只影響 models_batch.c，
  NaN/Inf 輸入唔保證 IEEE 傳播；negbin/robust-t 仍係 numeric gradient，
  dim 大時慢（同之前一樣）。

## 多線程（OpenMP，可選）
Chains（NUTS／HMC／batch）同 SBC reps 可以並行。跟 libml 模式：
`OPENMP ?= 1`，`OMPFLAGS=-fopenmp` 獨立於 `CFLAGS`（CI override
`CFLAGS="-O2 -Wall -Wextra -Iinclude"` 唔會甩 OpenMP）；
`make OPENMP=0` 純 libm build（`ldd` 無 libgomp，`n_threads` 忽略、
順序跑、結果不變）。**切換 OPENMP 要先 `make clean`**（object 唔會因
flag 改變自動重編）。

`n_threads` 語意（`BayesNutsConfig`／`BayesHmcConfig` 尾加欄位，舊
positional init 零填=0；threads 數 cap 喺 chains／reps 數）：

| 入口 | `<=0` | `=1` | `>1` |
|---|---|---|---|
| `bayes_nuts_sample`／`bayes_hmc_sample`（generic） | 順序（預設安全） | 順序 | 並行，opt-in |
| `bayes_nuts_sample_batch` | 全部 cores（預設並行） | 順序 | 指定數目 |
| `bayes_sbc_run_mt(...,n_threads,...)` | 全部 cores | 順序 | 指定數目 |
| Python `nuts_sample_model`／`nuts_sample_hier_logistic` | 全部 cores（預設 0） | 順序 | 指定數目 |
| Python `nuts_sample`（callback） | 順序 | 順序 | raise `ValueError` |

- Generic 預設順序，因為 caller 嘅 logpost／ctx 未必 thread-safe
  （Python callback 更加唔可以多線程 call）。`n_threads>1` 即係你保證
  logpost+ctx thread-safe：ctx 唯讀或自行同步；每 chain 有自己
  scratch 同 RNG，library 嗰邊無共享可變狀態。Batch 每 chain 一個
  model clone（data 唯讀共享、eta/resid scratch 獨立；dispatch family
  嘅 glm/hier ctx 指向共享唯讀 data），用完釋放，原 model 唔郁。
  SBC mt 嘅 prior/simulate/fit callbacks 同 ctx 一樣要 thread-safe
  （傳入嘅 rng／theta／draws buffer 每 rep 私有）。
  `bayes_sbc_run` 保留做順序版（= mt 單線程）。
- **Seed 分流**：每 chain／rep 獨立 RNG，seed 由 `cfg.seed` 經
  splitmix64 式 hash（chain/rep index 入 hash）衍生，init jitter 都用
  per-chain RNG。結果 bitwise 同線程數無關（1 vs 4 threads draws／
  accept／step size／divergences 完全一致，`tests/test_mt.c` 驗證；
  SBC counts 順序合併，chi2 一致）。**代價：同舊版單一 stream 嘅
  draws 唔同——同一 seed 唔再重現舊 draws**（統計性質不變，舊測試
  照 PASS；要重現舊結果要用舊版 code）。
- 加速上限係 chains 數（4 chains 最多 4 線程有用）；chain 之間
  warmup／treedepth 唔平衡會令尾段有 thread 閒置。SBC reps 多而
  均勻，擴展通常好過 chains。
- **P/E 混合核**：chains／SBC reps 用 `schedule(dynamic,1)` 派工，
  快嘅 P-core 做多啲、慢嘅 E-core 做少啲（例如 8P+16E 嘅
  Ultra 7 270K Plus 開 24 線程，吞吐唔會係單 P-core 嘅 24 倍，
  但唔會俾最慢嘅靜態份額拖住尾段）。Seed 分流保證派工次序
  唔影響結果。Schedule 寫死喺 code，`OMP_SCHEDULE` 唔會覆蓋；
  控制線程數用 `n_threads`／`OMP_NUM_THREADS`。
- **容器提示**：`OMP_WAIT_POLICY=PASSIVE`。libgomp 預設 spin-wait，
  喺 CPU quota 容器入面 spin 嘅 thread 會食 quota、拖慢做嘢嘅
  thread，可以慢過單線程（libml 已有呢個教訓）。Benchmark 一律
  PASSIVE 量度。
- 實測（VM 4 vCPU，`OMP_WAIT_POLICY=PASSIVE`，3 次中位數，1 vs 4
  threads 交替次序；VM 有其他 load，數字係下限唔係上限）：
  batch logistic n=2000、P=11（連 intercept，即 1+10 covariates）、
  4 chains、warmup 1000、draws 1000：1 thread 22.71s、4 threads
  17.56s，**1.29x**（另一輪 load 較高時 41.87s vs 21.40s，1.96x；
  draws checksum 兩邊相同）。SBC reps=1024（每 rep fit=1-chain NUTS
  warmup/draws 500、n=200）：2.63s vs 2.02s，**1.30x**，chi2 相同。
  加速遠低過 4x 主要係 VM 本身：純運算 microbench 1→2 threads 得
  1.5x、4 threads 無再快（0.93s/0.62s/0.68s），即呢部 VM 實際並行
  吞吐約 1.5–2 cores，唔係 code 串行化；喺真 4 cores 機器預期接近
  chains 數上限（扣 warmup 唔平衡尾段）。

## Windows / CMake (untested on Windows)

The Makefile detects Windows/MinGW (`$(OS)`/uname) and builds
`libbayes.dll` + `.exe` tests without `-lm`; macOS gets `.dylib`,
Linux is unchanged. A `CMakeLists.txt` (standalone or via the
top-level c-ml-bayes one) covers MinGW/MSVC/Linux: C11, optional
OpenMP (`-DCML_OPENMP=OFF` for serial), tests via CTest. Windows
has **not been tested yet** (no Windows CI); MSYS2/MinGW is the
intended route — see the top-level README "Windows" section. Fast-math stays on `src/models_batch.c` only (`/fp:fast` under MSVC; that file uses C99 `restrict`, a possible MSVC blocker). The Python binding searches `.dll`/`.so`/`.dylib`, registers the DLL folder via `os.add_dll_directory`, and an OpenMP build needs `libgomp-1.dll` findable (next to the DLL or MSYS2 bin on `PATH`).

## Workflow 加速（2027-01-02）：non-centered 模板、診斷工具箱、自動調參
Hierarchical 模型慢，樽頸通常唔係 sampler 本身，係砌模型、逐項
check R-hat/ESS/divergence、再估下一輪 config。呢期將三樣收埋入
library，一 call 搞掂；只加新 API，舊行為不變。

- **模型模板** `src/models_hier.c`：hierarchical normal / Student-t /
  logistic 各有 centered 同 non-centered 版（analytic gradient、
  ctx 唯讀、chains 預設並行）；Student-t regression（analytic，
  nu 可估計，取代 models2.c 嘅 finite-difference 版做首選）；
  robust alpha（策略超額收益 `r_i ~ t_nu(alpha,sigma)`，nu 估計，
  alpha prior 預設懷疑嘅 sd=0.02/期，可調）。入口
  `bayes_nuts_sample_template(...)` / Python
  `bayes.nuts_sample_template(name,y,X,groups,nu,prior_sd,...)`，
  回傳 dict 連 `diagnostics`。Prior：mu_a~N(0,2^2)、tau~half-N(0,1)、
  log_sigma~N(0,2^2)、hier beta~N(0,1)。
- **Funnel benchmark**（`tests/test_workflow.c`，11 組、每組 3 obs、
  真 tau=0.1、sigma=1、4 chains、warmup/draws 1000、target 0.9、
  diagonal mass、單線程計時）：centered minESS=7、ESS/s≈2、
  max R-hat=1.62（chain 困喺 funnel 頸，0 divergence 都係假象）；
  non-centered minESS=1490、ESS/s≈527、max R-hat=1.004。
  **ESS/s 約 300x**。弱組數據用 non-centered 係預設建議；組數據強
  時 centered 可以反贏，兩個都留低俾你量度，唔好靠信仰揀。
- **診斷工具箱** `bayes_diagnostics(draws,chains,n,dim,nuts,energy,out)`
  / Python `bayes.diagnostics(...)`：rank-normalized split R-hat
  （rank 同 folded 取 max）、bulk ESS、tail ESS（5/95% quantile
  indicator）、MCSE、divergence/treedepth 總數同比例、E-BFMI
  （要 caller 俾 energy；現有 NUTS result 唔保留 per-draw energy，
  無 energy 時 min_ebfmi=NaN）、warning bitmask（R-hat>1.01、
  ESS<400、divergence、treedepth>1%、E-BFMI<0.3）。ESS 用 Geyer
  initial-monotone + FFT autocorrelation，cap 喺 S*log10(S)
  （同 Stan 一樣，防 antithetic 誇張值）。驗證：iid ESS≈S、
  AR(1) phi=0.9 ESS 278 對理論 ~211、shifted chains R-hat=2.83
  正確 flag。舊 `bayes_rhat/bayes_ess` 行為不變。
- **自動調參** `bayes_default_nuts_config(dim,hierarchical,seed)`
  （hierarchical target_accept=0.9、dim<=64 dense mass）同
  `bayes_autotune(diag,pilot_draws,...)` / Python `bayes.autotune(...)`：
  divergence→升 target_accept（按 divergence 率升 0.05–0.15，
  cap 0.99）；treedepth 飽和→升 max_treedepth（效率問題唔係 bias，
  唔好用 target_accept 解決）；pilot max|corr|>0.6 且 dim<=100→
  dense mass，dim>100→diagonal；pilot 唔收斂→warmup x1.5；
  pilot 乾淨（R-hat<=1.01、ESS>=400、0 divergence）→warmup 減半
  （floor 250）。**Warmup 縮短取捨講明**：只啱同一 model+data 重跑，
  mass-matrix window 太短估唔準 covariance，改咗模型唔好用；
  收斂但 ESS 低係加 draws 唔係加 warmup。建議連 reasons bitmask
  一齊回傳，係 heuristic 唔係保證。
- 驗證：八個模板 logpost gradient vs finite diff 誤差 <7e-9；
  robust alpha 回收 0.0079（真 0.01，5% outlier 下）、Student-t
  beta 回收 (0.97,1.94)（真 (1,2)）；`make test` 全 PASS、
  CI CFLAGS override PASS、`OPENMP=0` PASS（ldd 無 libgomp）。
