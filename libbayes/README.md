# libbayes

自家 C Bayesian inference library，零依賴（只用 libm），俾欣欣研究用。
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

## 路線圖
- 之後：同 libml 整合、更多 built-in models、ESS 對照 Stan

## 用法
    make test
